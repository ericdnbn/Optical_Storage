
"""
TEST 28 v2 — INVERSE DESIGN WITH MAXWELL VALIDATION

Run from repository root:

    python -m tests.test_28_inverse_design_maxwell --skip-maxwell

Full validation:

    python -m tests.test_28_inverse_design_maxwell

The first run optimizes and saves a refractive-index volume.
The second run optimizes and then validates with Meep.

This is a numerical feasibility experiment. The default
delta-n bound is NOT a validated femtosecond-laser
fabrication capability.

Maxwell validation reuses run_meep_converged() from
Test 26 v4, which must be available in:
    tests/test_26_maxwell_cross_validation.py

The Meep transverse boundaries are periodic, so Maxwell
validates a periodic array rather than an isolated sphere.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from optics.volume import Sphere
from optics.solvers.split_step import (
    SplitStepSolver,
    build_refractive_index_volume,
)
from optics.solvers.maxwell import MaxwellSolver


# ============================================================
# Illumination
# ============================================================

class OnePlaneWave:
    irradiance = 1.0

    def __init__(self, wavelength_m):
        self.wavelength_m = float(wavelength_m)

    def sample(self, num_samples, resample=True):
        if num_samples != 1:
            raise ValueError("Only one source is supported")

        wavelength = torch.tensor(
            [self.wavelength_m],
            dtype=torch.float64,
        )
        zero = torch.zeros_like(wavelength)
        weight = torch.ones_like(wavelength)

        return wavelength, zero, zero, weight

    def generate_fields(
        self,
        volume,
        wavelengths,
        theta_x,
        theta_y,
    ):
        return torch.ones(
            (
                len(wavelengths),
                volume.grid_shape[1],
                volume.grid_shape[2],
            ),
            dtype=torch.complex128,
            device=volume.device,
        )


# ============================================================
# Image utilities
# ============================================================

def normalize(image):
    return image / image.mean().clamp_min(1e-12)


def gaussian_target(
    shape,
    dx_um,
    offset_x_um,
    offset_y_um,
    sigma_um,
    device,
):
    ny, nx = shape

    x = (
        torch.arange(
            nx, dtype=torch.float64, device=device
        ) - (nx - 1) / 2
    ) * dx_um

    y = (
        torch.arange(
            ny, dtype=torch.float64, device=device
        ) - (ny - 1) / 2
    ) * dx_um

    Y, X = torch.meshgrid(
        y, x, indexing="ij"
    )

    target = torch.exp(
        -(
            (X - offset_x_um) ** 2
            + (Y - offset_y_um) ** 2
        ) / (2 * sigma_um**2)
    )

    return normalize(target)


def target_region_mask(
    shape,
    dx_um,
    offset_x_um,
    offset_y_um,
    radius_um,
    device,
):
    ny, nx = shape

    x = (
        torch.arange(
            nx, dtype=torch.float64, device=device
        ) - (nx - 1) / 2
    ) * dx_um

    y = (
        torch.arange(
            ny, dtype=torch.float64, device=device
        ) - (ny - 1) / 2
    ) * dx_um

    Y, X = torch.meshgrid(
        y, x, indexing="ij"
    )

    return (
        (X - offset_x_um) ** 2
        + (Y - offset_y_um) ** 2
        <= radius_um**2
    ).to(torch.float64)


def resize_image(image, shape):
    tensor = torch.as_tensor(
        np.asarray(image).copy(),
        dtype=torch.float64,
    )

    return F.interpolate(
        tensor[None, None],
        size=shape,
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()


def image_metrics(image, target, region):
    image = np.asarray(image, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    region = np.asarray(region, dtype=np.float64)

    if image.shape != target.shape:
        raise ValueError("Image/target shape mismatch")

    if image.shape != region.shape:
        raise ValueError("Image/region shape mismatch")

    if not np.isfinite(image).all():
        raise RuntimeError("Nonfinite image")

    if image.mean() <= 0:
        raise RuntimeError("Nonpositive mean intensity")

    image = image / image.mean()
    target = target / target.mean()

    mse = float(np.mean((image - target) ** 2))

    cosine = float(
        np.sum(image * target)
        / max(
            np.linalg.norm(image)
            * np.linalg.norm(target),
            1e-12,
        )
    )

    concentration = float(
        np.sum(image * region)
        / max(np.sum(image), 1e-12)
    )

    return {
        "mse": mse,
        "cosine_similarity": cosine,
        "target_region_power_fraction": concentration,
        "peak_normalized": float(image.max()),
    }


# ============================================================
# Fabrication-inspired parameterization
# ============================================================

def smooth3d(volume, passes):
    result = volume[None, None]

    for _ in range(passes):
        result = F.avg_pool3d(
            result,
            kernel_size=3,
            stride=1,
            padding=1,
            count_include_pad=False,
        )

    return result[0, 0]


def make_delta_n(
    raw,
    mask,
    delta_n_max,
    smoothing_passes,
):
    bounded = delta_n_max * torch.tanh(raw)

    smoothed = smooth3d(
        bounded,
        smoothing_passes,
    )

    return smoothed * mask


def total_variation(volume):
    dz = torch.mean(
        torch.abs(volume[1:] - volume[:-1])
    )
    dy = torch.mean(
        torch.abs(volume[:, 1:] - volume[:, :-1])
    )
    dx = torch.mean(
        torch.abs(volume[:, :, 1:] - volume[:, :, :-1])
    )

    return (dx + dy + dz) / 3


# ============================================================
# Split-step propagation
# ============================================================

def propagate(
    solver,
    delta_n,
    sphere,
    illumination,
    dx_m,
    distance_m,
):
    result = solver.forward(
        delta_n_raw=delta_n,
        voxel_size=dx_m,
        illumination=illumination,
        volume=sphere,
        distance_after_volume=distance_m,
        num_samples=1,
        batch_size=1,
        resample=False,
    )

    image = result["combined"]

    if not torch.isfinite(image).all():
        raise RuntimeError("Nonfinite split-step output")

    return image


# ============================================================
# Maxwell validation
# ============================================================

def maxwell_validation(
    args,
    baseline_n,
    optimized_n,
    dx_m,
    wavelength_m,
):
    try:
        from tests.test_26_maxwell_cross_validation import (
            run_meep_converged,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Maxwell validation requires the Test 26 v4 "
            "run_meep_converged function. Make sure the "
            "working v4 implementation is in "
            "tests/test_26_maxwell_cross_validation.py"
        ) from exc

    solver = MaxwellSolver(
        resolution_per_um=args.meep_resolution,
        pml_um=args.pml_um,
        air_padding_um=args.air_gap_um,
        source_bandwidth_fraction=0.25,
        run_after_sources=args.run_after,
        max_estimated_cells=args.max_cells,
        reference_cv_tolerance=0.05,
    )

    common = dict(
        solver=solver,
        dx_m=dx_m,
        wavelength_m=wavelength_m,
        run_after=args.run_after,
        checkpoint_interval=args.checkpoint_interval,
        max_checkpoints=args.max_checkpoints,
        complex_tolerance=args.dft_tolerance,
        intensity_tolerance=args.dft_tolerance,
        consecutive_passes=2,
    )

    print("\nMAXWELL 1/3 — AIR", flush=True)

    air = run_meep_converged(
        n_volume=baseline_n,
        include_object=False,
        **common,
    )

    if not air["converged"]:
        raise RuntimeError("Air reference did not converge")

    air_mean = float(np.mean(air["flux"]))
    air_cv = float(
        np.std(air["flux"])
        / max(abs(air_mean), 1e-12)
    )

    if air_mean <= 0 or air_cv > 0.05:
        raise RuntimeError(
            f"Invalid air reference: mean={air_mean}, "
            f"CV={air_cv}"
        )

    print("\nMAXWELL 2/3 — BASELINE", flush=True)

    baseline = run_meep_converged(
        n_volume=baseline_n,
        include_object=True,
        **common,
    )

    if not baseline["converged"]:
        raise RuntimeError("Baseline did not converge")

    print("\nMAXWELL 3/3 — OPTIMIZED", flush=True)

    optimized = run_meep_converged(
        n_volume=optimized_n,
        include_object=True,
        **common,
    )

    if not optimized["converged"]:
        raise RuntimeError("Optimized design did not converge")

    return {
        "air": air["flux"],
        "baseline": baseline["flux"] / air_mean,
        "optimized": optimized["flux"] / air_mean,
        "air_cv": air_cv,
    }


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    # Optical geometry
    parser.add_argument(
        "--diameter-um", type=float, default=10.0
    )
    parser.add_argument(
        "--dx-um", type=float, default=0.2
    )
    parser.add_argument(
        "--padding", type=float, default=0.5
    )
    parser.add_argument(
        "--wavelength-nm", type=float, default=550.0
    )
    parser.add_argument(
        "--air-gap-um", type=float, default=1.0
    )

    # Target
    parser.add_argument(
        "--target-x-um", type=float, default=1.0
    )
    parser.add_argument(
        "--target-y-um", type=float, default=0.0
    )
    parser.add_argument(
        "--target-sigma-um", type=float, default=0.7
    )
    parser.add_argument(
        "--target-radius-um", type=float, default=1.0
    )

    # Optimization
    parser.add_argument(
        "--epochs", type=int, default=250
    )
    parser.add_argument(
        "--lr", type=float, default=0.05
    )
    parser.add_argument(
        "--delta-n-max", type=float, default=0.01
    )
    parser.add_argument(
        "--smoothing-passes", type=int, default=2
    )
    parser.add_argument(
        "--concentration-weight",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--tv-weight", type=float, default=0.0001
    )
    parser.add_argument(
        "--log-every", type=int, default=10
    )
    parser.add_argument(
        "--device", default="cpu"
    )

    # Maxwell
    parser.add_argument(
        "--skip-maxwell", action="store_true"
    )
    parser.add_argument(
        "--meep-resolution", type=int, default=10
    )
    parser.add_argument(
        "--pml-um", type=float, default=0.6
    )
    parser.add_argument(
        "--run-after", type=float, default=20
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=float,
        default=10,
    )
    parser.add_argument(
        "--max-checkpoints", type=int, default=12
    )
    parser.add_argument(
        "--dft-tolerance", type=float, default=0.01
    )
    parser.add_argument(
        "--max-cells", type=int, default=5_000_000
    )
    parser.add_argument(
        "--min-split-improvement",
        type=float,
        default=0.05,
        help=(
            "Minimum relative split-step MSE improvement "
            "required before running Maxwell"
        ),
    )

    parser.add_argument(
        "--output-prefix",
        default="test_28_v2",
    )

    args = parser.parse_args()

    if (
        args.diameter_um <= 0
        or args.dx_um <= 0
        or args.wavelength_nm <= 0
        or args.delta_n_max <= 0
        or args.target_sigma_um <= 0
        or args.target_radius_um <= 0
        or args.epochs < 1
        or args.lr <= 0
        or args.log_every < 1
        or args.smoothing_passes < 0
        or args.tv_weight < 0
        or args.concentration_weight < 0
        or not 0 <= args.min_split_improvement <= 1
    ):
        parser.error("Invalid experiment parameters")

    torch.manual_seed(42)
    np.random.seed(42)

    t0 = time.perf_counter()

    device = torch.device(args.device)
    dtype = torch.float64

    dx_m = args.dx_um * 1e-6
    wavelength_m = args.wavelength_nm * 1e-9
    detector_distance_m = args.air_gap_um * 0.5e-6

    sphere = Sphere(
        diameter=args.diameter_um * 1e-6,
        voxel_size=dx_m,
        padding_fraction=args.padding,
        device=device,
        dtype=dtype,
    )

    mask = sphere.object_mask.to(
        device=device,
        dtype=dtype,
    )

    print("\nTEST 28 v2 — INVERSE DESIGN", flush=True)
    print(f"Grid: {sphere.grid_shape}", flush=True)
    print(f"Object: {sphere.object_shape}", flush=True)
    print(f"Base index: {sphere.base_index}", flush=True)

    phase_authority = (
        2 * np.pi
        * args.delta_n_max
        * args.diameter_um
        / (args.wavelength_nm / 1000)
    )

    print(
        f"Approximate maximum straight-path "
        f"phase shift: {phase_authority:.4f} rad",
        flush=True,
    )

    target = gaussian_target(
        shape=sphere.grid_shape[1:],
        dx_um=args.dx_um,
        offset_x_um=args.target_x_um,
        offset_y_um=args.target_y_um,
        sigma_um=args.target_sigma_um,
        device=device,
    )

    region = target_region_mask(
        shape=sphere.grid_shape[1:],
        dx_um=args.dx_um,
        offset_x_um=args.target_x_um,
        offset_y_um=args.target_y_um,
        radius_um=args.target_radius_um,
        device=device,
    )

    illumination = OnePlaneWave(wavelength_m)

    solver = SplitStepSolver(
        use_checkpoint=False,
        use_fresnel=False,
        splitting="symmetric",
    )

    zero_dn = torch.zeros(
        sphere.object_shape,
        dtype=dtype,
        device=device,
    )

    # --------------------------------------------------------
    # Baseline
    # --------------------------------------------------------

    with torch.no_grad():
        baseline_image = propagate(
            solver,
            zero_dn,
            sphere,
            illumination,
            dx_m,
            detector_distance_m,
        )

    target_np = target.detach().cpu().numpy()
    region_np = region.detach().cpu().numpy()
    baseline_np = baseline_image.detach().cpu().numpy()

    baseline_metrics = image_metrics(
        baseline_np,
        target_np,
        region_np,
    )

    print("\nBASELINE", flush=True)
    print(
        f"Target MSE: {baseline_metrics['mse']:.6f}",
        flush=True,
    )
    print(
        f"Target-region power fraction: "
        f"{baseline_metrics['target_region_power_fraction']:.4%}",
        flush=True,
    )

    # --------------------------------------------------------
    # Optimize
    # --------------------------------------------------------

    raw = torch.nn.Parameter(
        torch.zeros(
            sphere.object_shape,
            dtype=dtype,
            device=device,
        )
    )

    optimizer = torch.optim.Adam(
        [raw], lr=args.lr
    )

    best_loss = float("inf")
    best_dn = None
    history = []

    print("\nOPTIMIZATION", flush=True)

    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad(set_to_none=True)

        delta_n = make_delta_n(
            raw,
            mask,
            args.delta_n_max,
            args.smoothing_passes,
        )

        image = propagate(
            solver,
            delta_n,
            sphere,
            illumination,
            dx_m,
            detector_distance_m,
        )

        image_norm = normalize(image)

        shape_loss = torch.mean(
            (image_norm - target) ** 2
        )

        concentration = (
            (image * region).sum()
            / image.sum().clamp_min(1e-12)
        )

        concentration_loss = 1 - concentration

        tv_loss = total_variation(
            delta_n / args.delta_n_max
        )

        loss = (
            shape_loss
            + args.concentration_weight
            * concentration_loss
            + args.tv_weight * tv_loss
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Nonfinite loss at epoch {epoch}"
            )

        # Save the evaluated design, not a mismatched
        # post-update parameter state.
        value = float(loss.detach())

        if value < best_loss:
            best_loss = value
            best_dn = delta_n.detach().clone()

        loss.backward()

        if raw.grad is None:
            raise RuntimeError("Gradient is missing")

        if not torch.isfinite(raw.grad).all():
            raise RuntimeError("Nonfinite gradient")

        optimizer.step()

        history.append([
            epoch,
            value,
            float(shape_loss.detach()),
            float(concentration.detach()),
            float(tv_loss.detach()),
        ])

        if (
            epoch == 1
            or epoch % args.log_every == 0
            or epoch == args.epochs
        ):
            print(
                f"epoch={epoch:04d} | "
                f"loss={value:.6f} | "
                f"MSE={float(shape_loss.detach()):.6f} | "
                f"concentration="
                f"{float(concentration.detach()):.4%}",
                flush=True,
            )

    # --------------------------------------------------------
    # Evaluate optimized design
    # --------------------------------------------------------

    if best_dn is None:
        raise RuntimeError("No design produced")

    with torch.no_grad():
        optimized_image = propagate(
            solver,
            best_dn,
            sphere,
            illumination,
            dx_m,
            detector_distance_m,
        )

    optimized_np = optimized_image.detach().cpu().numpy()

    optimized_metrics = image_metrics(
        optimized_np,
        target_np,
        region_np,
    )

    baseline_mse = baseline_metrics["mse"]
    optimized_mse = optimized_metrics["mse"]

    improvement = (
        (baseline_mse - optimized_mse)
        / max(baseline_mse, 1e-12)
    )

    baseline_concentration = (
        baseline_metrics["target_region_power_fraction"]
    )

    optimized_concentration = (
        optimized_metrics["target_region_power_fraction"]
    )

    print("\nSPLIT-STEP RESULTS", flush=True)

    print(
        f"Baseline MSE: {baseline_mse:.6f}",
        flush=True,
    )
    print(
        f"Optimized MSE: {optimized_mse:.6f}",
        flush=True,
    )
    print(
        f"MSE improvement: {improvement:.2%}",
        flush=True,
    )
    print(
        f"Baseline concentration: "
        f"{baseline_concentration:.4%}",
        flush=True,
    )
    print(
        f"Optimized concentration: "
        f"{optimized_concentration:.4%}",
        flush=True,
    )

    # --------------------------------------------------------
    # Construct full index volumes
    # --------------------------------------------------------

    dn_np = best_dn.detach().cpu().numpy()

    optimized_n = (
        build_refractive_index_volume(
            sphere, best_dn
        )
        .detach()
        .cpu()
        .numpy()
    )

    baseline_n = (
        build_refractive_index_volume(
            sphere, zero_dn
        )
        .detach()
        .cpu()
        .numpy()
    )

    print(
        f"Delta-n range: "
        f"[{dn_np.min():.6f}, {dn_np.max():.6f}]",
        flush=True,
    )

    # --------------------------------------------------------
    # Save before Maxwell
    # --------------------------------------------------------

    prefix = args.output_prefix

    np.savez_compressed(
        prefix + "_design.npz",
        delta_n=dn_np,
        refractive_index=optimized_n,
        baseline_refractive_index=baseline_n,
        mask=mask.detach().cpu().numpy(),
        target=target_np,
        target_region=region_np,
        split_baseline=baseline_np,
        split_optimized=optimized_np,
        training_history=np.asarray(history),
        voxel_size_m=np.array(dx_m),
        wavelength_m=np.array(wavelength_m),
        detector_distance_m=np.array(
            detector_distance_m
        ),
    )

    summary = {
        "test": "28 v2",
        "configuration": vars(args),
        "grid_shape": list(sphere.grid_shape),
        "object_shape": list(sphere.object_shape),
        "phase_authority_rad": float(
            phase_authority
        ),
        "split_baseline": baseline_metrics,
        "split_optimized": optimized_metrics,
        "split_mse_improvement": float(improvement),
        "delta_n_min": float(dn_np.min()),
        "delta_n_max": float(dn_np.max()),
        "maxwell": None,
    }

    def write_summary():
        Path(prefix + ".json").write_text(
            json.dumps(summary, indent=2)
        )

    write_summary()

    print(
        f"\nDesign saved: {prefix}_design.npz",
        flush=True,
    )

    if args.skip_maxwell:
        print("\nMAXWELL SKIPPED", flush=True)
        print(
            f"Elapsed: {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        return

    # --------------------------------------------------------
    # Maxwell gate
    # --------------------------------------------------------

    if improvement < args.min_split_improvement:
        print(
            "\nMAXWELL NOT RUN: split-step improvement "
            f"{improvement:.2%} is below the "
            f"{args.min_split_improvement:.2%} gate.",
            flush=True,
        )
        print(
            "The design has been saved. This is an "
            "optimization result, not a Maxwell failure.",
            flush=True,
        )
        return

    nz, ny, nx = optimized_n.shape

    sx_um = nx * args.dx_um
    sy_um = ny * args.dx_um

    sz_um = (
        nz * args.dx_um
        + 2 * (args.air_gap_um + args.pml_um)
    )

    estimated_cells = int(
        sx_um * sy_um * sz_um
        * args.meep_resolution**3
    )

    print(
        f"\nEstimated Meep cells: "
        f"{estimated_cells:,}",
        flush=True,
    )

    if estimated_cells > args.max_cells:
        raise RuntimeError(
            "Estimated Meep cell budget exceeded. "
            "Design has already been saved."
        )

    # --------------------------------------------------------
    # Maxwell forward validation
    # --------------------------------------------------------

    results = maxwell_validation(
        args,
        baseline_n,
        optimized_n,
        dx_m,
        wavelength_m,
    )

    target_maxwell = resize_image(
        target_np,
        results["baseline"].shape,
    )

    region_maxwell = resize_image(
        region_np,
        results["baseline"].shape,
    )

    baseline_maxwell_metrics = image_metrics(
        results["baseline"],
        target_maxwell,
        region_maxwell,
    )

    optimized_maxwell_metrics = image_metrics(
        results["optimized"],
        target_maxwell,
        region_maxwell,
    )

    maxwell_improvement = (
        baseline_maxwell_metrics["mse"]
        - optimized_maxwell_metrics["mse"]
    ) / max(
        baseline_maxwell_metrics["mse"],
        1e-12,
    )

    print("\nMAXWELL RESULTS", flush=True)

    print(
        f"Baseline MSE: "
        f"{baseline_maxwell_metrics['mse']:.6f}",
        flush=True,
    )
    print(
        f"Optimized MSE: "
        f"{optimized_maxwell_metrics['mse']:.6f}",
        flush=True,
    )
    print(
        f"MSE improvement: "
        f"{maxwell_improvement:.2%}",
        flush=True,
    )
    print(
        "Baseline target concentration: "
        f"{baseline_maxwell_metrics['target_region_power_fraction']:.4%}",
        flush=True,
    )
    print(
        "Optimized target concentration: "
        f"{optimized_maxwell_metrics['target_region_power_fraction']:.4%}",
        flush=True,
    )

    np.savez_compressed(
        prefix + "_maxwell_comparison.npz",
        maxwell_air=results["air"],
        maxwell_baseline=results["baseline"],
        maxwell_optimized=results["optimized"],
        target_maxwell=target_maxwell,
        region_maxwell=region_maxwell,
        split_baseline=baseline_np,
        split_optimized=optimized_np,
        delta_n=dn_np,
    )

    summary["maxwell"] = {
        "air_cv": results["air_cv"],
        "baseline": baseline_maxwell_metrics,
        "optimized": optimized_maxwell_metrics,
        "mse_improvement": float(
            maxwell_improvement
        ),
    }

    summary["elapsed_seconds"] = (
        time.perf_counter() - t0
    )

    write_summary()

    print(
        f"\nTotal elapsed: "
        f"{summary['elapsed_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
