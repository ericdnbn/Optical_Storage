"""Monotonic adaptive optimizer for Rune Studio's differentiable surface refiner.

A trial is *only* committed after evaluating its deterministic rendering loss.
The routine has no dependency on optics, so step-size behavior and gradient
checks can be tested on analytic functions before running large ray batches.
"""
from __future__ import annotations

import math


def check_gradients(torch, parameters, objective_fn, probes=2, epsilon=1e-4):
    """Central finite differences for the largest active gradient components.

    Uses the full deterministic objective (no stochastic ray resampling). The
    finite difference is a diagnostic because bilinear splat boundaries can
    make derivatives piecewise smooth. It never modifies the saved surface.
    """
    if probes <= 0:
        return {"probes": [], "max_relative_error": None, "warning": None}
    with torch.enable_grad():
        value, _ = objective_fn()
        analytic = torch.autograd.grad(value, parameters)[0].detach().reshape(-1)
    count = min(probes, analytic.numel())
    indices = torch.topk(analytic.abs(), k=count).indices.tolist()
    original = parameters.detach().clone()
    records = []
    try:
        for idx in indices:
            flat = parameters.view(-1)
            with torch.no_grad():
                flat[idx] = original.view(-1)[idx] + epsilon
                positive = float(objective_fn()[0])
                flat[idx] = original.view(-1)[idx] - epsilon
                negative = float(objective_fn()[0])
                flat[idx] = original.view(-1)[idx]
            finite_diff = (positive - negative) / (2 * epsilon)
            automatic = float(analytic[idx])
            scale = max(abs(finite_diff), abs(automatic), 1e-10)
            relative_error = abs(finite_diff - automatic) / scale
            records.append({"parameter_index": idx, "autograd": automatic,
                            "finite_difference": finite_diff,
                            "relative_error": relative_error})
    finally:
        with torch.no_grad():
            parameters.copy_(original)
    worst = max((item["relative_error"] for item in records), default=0.0)
    warning = ("Finite-difference and automatic gradients differ significantly; "
               "inspect numerical ray deposition / pixel-boundary effects."
               if worst > .25 else None)
    return {"probes": records, "max_relative_error": worst, "warning": warning}


def minimize_adaptive(torch, parameters, objective_fn, *, max_iterations=160,
                      initial_step=.01, min_step=1e-7, backtracks=12,
                      patience=16, relative_tolerance=1e-7,
                      min_height_step_um=.001, gradient_tolerance=1e-9,
                      heights_fn=None, progress=None):
    """Monotonic Adam-preconditioned descent with backtracking and fallback.

    Each iteration computes a gradient at the *accepted* point. It forms an
    Adam-like direction, attempts decreasing trial step sizes, and only commits
    a point if the measured objective decreases. If momentum is not descent
    (or line search fails), a normalized steepest descent fallback is tried.
    Moments advance on accepted steps only. Successful tiny steps and repeated
    failures trigger patience-based convergence stopping; max_iterations is a
    budget, not a mandatory count. All scalar diagnostics are JSON serializable.
    """
    if not (0 < min_step <= initial_step <= .5 and backtracks >= 0 and patience >= 1
            and max_iterations >= 1 and 0 <= relative_tolerance < 1
            and min_height_step_um >= 0 and gradient_tolerance >= 0):
        raise ValueError('Invalid adaptive optimizer configuration')
    with torch.no_grad():
        initial_loss = float(objective_fn()[0])
    if not math.isfinite(initial_loss):
        raise RuntimeError('Initial refinement objective is nonfinite')
    initial_parameters = parameters.detach().clone()
    best_parameters = initial_parameters.clone()
    best_loss = current_loss = initial_loss
    moment = torch.zeros_like(parameters)
    variance = torch.zeros_like(parameters)
    adam_time = 0
    step_hint = initial_step
    accepted = 0
    declined = 0
    patience_count = 0
    history = []
    reason = 'iteration_budget_reached'
    beta1, beta2 = .9, .999

    for iteration in range(1, max_iterations+1):
        parameters.grad = None
        with torch.enable_grad():
            loss_tensor, stats = objective_fn()
            if not torch.isfinite(loss_tensor):
                raise RuntimeError(f'Nonfinite training objective at step {iteration}')
            loss_tensor.backward()
        if parameters.grad is None or not torch.isfinite(parameters.grad).all():
            raise RuntimeError(f'Invalid or missing gradient at step {iteration}')
        gradient = parameters.grad.detach().clone()
        raw_norm = float(torch.linalg.vector_norm(gradient))
        if not math.isfinite(raw_norm):
            raise RuntimeError(f'Invalid gradient norm at step {iteration}')
        if raw_norm <= gradient_tolerance:
            reason = 'gradient_norm_below_tolerance'
            break
        if raw_norm > 10.0:
            gradient *= 10.0 / raw_norm
        new_moment = beta1*moment + (1-beta1)*gradient
        new_variance = beta2*variance + (1-beta2)*gradient.square()
        m_hat = new_moment / (1-beta1**(adam_time+1))
        v_hat = new_variance / (1-beta2**(adam_time+1))
        adam_direction = -m_hat / (v_hat.sqrt()+1e-8)
        # A change in gradient sign can make momentum point uphill; never
        # attempt a direction that is not downhill at the current point.
        directions = []
        dot = float((gradient*adam_direction).sum())
        if math.isfinite(dot) and dot < 0 and torch.isfinite(adam_direction).all():
            directions.append(('adam', adam_direction))
        # Independent fallback, bounded so step size has predictable meaning.
        steepest = -gradient / gradient.abs().max().clamp_min(1e-20)
        directions.append(('steepest', steepest))
        original = parameters.detach().clone()
        with torch.no_grad():
            physical_before = heights_fn().detach().clone() if heights_fn is not None else None
        improvement_floor = max(1e-13, abs(current_loss)*1e-11)
        trial_count = 0
        chosen = None
        for direction_name, direction in directions:
            trial_step = step_hint
            for shrink in range(backtracks+1):
                if trial_step < min_step:
                    break
                trial_count += 1
                with torch.no_grad():
                    parameters.copy_(original + trial_step*direction)
                    candidate = float(objective_fn()[0])
                if math.isfinite(candidate) and candidate < current_loss - improvement_floor:
                    chosen = (direction_name, trial_step, candidate, shrink)
                    break
                trial_step *= .5
            if chosen:
                break
            with torch.no_grad():
                parameters.copy_(original)
        if chosen is None:
            with torch.no_grad():
                parameters.copy_(original)
            declined += 1
            patience_count += 1
            step_hint *= .25
            new_loss = current_loss
            method = 'none'
            selected_step = 0.0
            max_height_movement_um = 0.0
            relative_gain = 0.0
        else:
            method, selected_step, new_loss, shrink_count = chosen
            accepted += 1
            if method == 'adam':
                moment, variance = new_moment, new_variance
                adam_time += 1
            else:
                # Momentum may have pointed in a poor direction; reset after
                # the successful true-gradient fallback rather than carrying
                # misleading history into the next iteration.
                moment.zero_(); variance.zero_(); adam_time = 0
            previous_loss = current_loss
            current_loss = new_loss
            step_hint = min(initial_step, max(min_step, selected_step*1.25))
            relative_gain = (previous_loss-new_loss)/max(abs(previous_loss), 1e-12)
            if physical_before is not None:
                with torch.no_grad():
                    max_height_movement_um = float((heights_fn()-physical_before).abs().max())*1e6
            else:
                max_height_movement_um = float((parameters.detach()-original).abs().max())
            if new_loss < best_loss:
                best_loss = new_loss
                best_parameters = parameters.detach().clone()
            if (relative_gain < relative_tolerance or
                    max_height_movement_um < min_height_step_um):
                patience_count += 1
            else:
                patience_count = 0
        row = {"step": iteration, "training_loss": float(loss_tensor.detach()),
               "post_update_loss": current_loss, "best_loss": best_loss,
               "gradient_norm": raw_norm, "accepted": chosen is not None,
               "search_direction": method, "trial_evaluations": trial_count,
               "accepted_step_size": selected_step, "next_step_size": step_hint,
               "max_height_step_um": max_height_movement_um,
               "relative_step_improvement": relative_gain,
               "low_progress_streak": patience_count,
               **{key: float(val.detach()) for key, val in stats.items()}}
        history.append(row)
        if progress:
            progress(iteration, max_iterations, row)
        if patience_count >= patience:
            reason = ('minimum_step_size_reached' if step_hint < min_step else
                      'no_meaningful_progress_for_patience')
            break
        if step_hint < min_step:
            reason = 'minimum_step_size_reached'
            break
    with torch.no_grad():
        parameters.copy_(best_parameters)
    # Useful for diagnosing geometry which never moved, including aborted runs.
    return {"initial_loss": initial_loss, "best_loss": best_loss,
            "relative_improvement": (initial_loss-best_loss)/max(abs(initial_loss),1e-12),
            "attempted_iterations": len(history), "accepted_steps": accepted,
            "declined_steps": declined, "stopping_reason": reason,
            "final_step_size": step_hint,
            "min_accepted_height_step_um": min((row['max_height_step_um'] for row in history if row['accepted']),default=None),
            "history": history, "initial_parameters": initial_parameters}
