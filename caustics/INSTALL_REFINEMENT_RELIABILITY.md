# Rune Studio — Update 1 of 4: Refinement Optimizer Reliability

This is a **targeted experimental patch** for the existing high-detail rendering-guided refinement installation. It does not modify the OT solver, Ceres, the ray tracer, your baseline projection (10M rays, 0 px Gaussian blur), optical loss weights, or the independent acceptance-score formula.

## Why this update

The most recent `refinement.json` showed the initial and best training loss were identical at `0.10244709998`, 90,112 full correction parameters, a nonzero gradient norm, and only `0.000116 µm` of apparent height change. The old optimizer always took the same-scale Adam update, with no test for a smaller step if the loss rose. Thus it could retain an unchanged starting surface and skip validation. The change here addresses that **optimization reliability** issue, without claiming a proven optical-quality gain.

## Changed files

- **NEW** `adaptive_refinement_optimizer.py` — Adam-preconditioned descent with monotonic backtracking; fallback true-gradient direction; progress-based termination; finite-difference gradient spot checks.
- `render_guided_refinement.py` — integrates adaptive optimizer and extended `refinement.json` and training history. Defaults to double-precision refinement math for better small-correction accuracy. Removes the arbitrary **0.1% training-loss gate**, but skips an *unchanged* candidate to avoid pointless multi-million-ray comparisons.
- `apps/api/main.py` — accepts and forwards optimization settings and permits 5–500 maximum iterations.
- `apps/web/src/App.tsx` — shows the new Design controls, stopping reason, step counts and higher-precision loss values.
- **NEW** `tests/test_refinement_adaptive.py` — tests small adaptive-step convergence, monotonic improvements, gradient checks, and a small differentiable-ray-rendering smoke test.

Not modified: `forward_raytrace_image.py`, `GlassViewer.tsx`, `ProjectionViewer.tsx`, other UI, C++, OT grid, saved project data.

## Installation

Install on top of the **High-Detail Refinement** update. From the Rune Studio `caustics` root:

```bash
cd ~/Documents/Optical_Storage/caustics
mkdir -p .rune_refine_reliability_backup/apps/api .rune_refine_reliability_backup/apps/web/src
cp render_guided_refinement.py .rune_refine_reliability_backup/
cp apps/api/main.py .rune_refine_reliability_backup/apps/api/
cp apps/web/src/App.tsx .rune_refine_reliability_backup/apps/web/src/

unzip -o ~/Downloads/rune_studio_refinement_reliability_patch.zip -d .
```

Activate your existing `glass-meep` environment and retain `RUNE_REFINEMENT_PYTHON` if you installed PyTorch in a separate `rune-refine` environment on your Intel Mac:

```bash
conda activate glass-meep
python -m py_compile adaptive_refinement_optimizer.py render_guided_refinement.py apps/api/main.py
python -m unittest discover -s tests -p 'test_refinement*.py' -v
python -m uvicorn apps.api.main:app --reload --host 127.0.0.1 --port 8000
```

Vite should reload the UI automatically. If needed, `cd apps/web && npm run build`.

## Default optimization settings

| Field | New default | Notes |
|---|---:|---|
| Max iterations | **160** | Budget, not a forced count; max 500 |
| Initial learning rate | **0.01** | Down from fixed Adam rate 0.03; backtracking shrinks each proposed step |
| Backtracking | **12 halvings** | Automatically tries smaller steps before declining an update |
| Fallback direction | Enabled | If Adam momentum direction doesn't descend, tries normalized true gradient |
| Early-stop patience | **16** | Consecutive unsuccessful or negligible steps before stopping |
| Minimum useful height step | **0.001 µm** | Combined with patience; 1 nanometer |
| Relative loss improvement tolerance | **1e-7** | Small improvements considered progress; near-plateau steps count toward patience |
| Numerical precision | **float64** | About twice the storage for intermediate tensors vs float32; may be slower |
| Gradient spot checks | **2** | Central finite differences at the largest initial gradients; diagnostic, not a proof of full renderer correctness |

The existing 256² training detector, **0 px training Gaussian smoothing**, all-triangle evaluation, 9 sample points/triangle, maximum 10 µm correction, and edge weight 1.0 are unchanged. Full correction mode is still available.

### Stopping behavior

The solver stops when **any** of these happens:

1. It reaches the selected maximum-iteration budget.
2. Its gradient norm is below the configured numerical tolerance.
3. The attempted line-search step becomes smaller than the minimum learning rate.
4. It has reached the **patience** limit of negligible loss improvement, very small physical height changes, or unsuccessful step trials.

There is deliberately **no predetermined minimum number of iterations**: if it genuinely converges early, it stops. If loss continues improving, it may use the full selected budget.

To test more conservatively, try full correction with an **initial learning rate of 0.003**, patience 20, and a maximum of 160 iterations. If useful progress is still continuing at step 160, repeat with a budget of 300. Starting at 300 is expensive for all 179,010 faces × 9 samples per face. Each backtracking trial also recomputes an image, so runtime may be several times that of the previous fixed-step refiner. Cancel remains available in the UI.

## Independent optical validation

There are two distinct checks:

- The **surrogate training loss** must decrease on an *accepted* update. New trial steps are checked before changing the saved best parameters.
- If a measurable surface change results, it is independently ray-traced at the pre-existing 1M, 5M and two 10M-ray comparisons. **Those older optical acceptance conditions remain untouched in this priority-1 patch.** A lower training loss still does **not** guarantee a better projection.

If the optimizer makes no measurable change, independent validation is skipped and the report indicates why. The `training_history.json` now records `accepted`, `trial_evaluations`, `search_direction`, `accepted_step_size`, `max_height_step_um`, `relative_step_improvement`, and progress streak for each attempted iteration. `refinement.json` adds `stopping_reason`, accepted/declined step counts, attempted iteration count, final learning rate, and gradient-check diagnostics. Original OT/Ceres meshes remain unchanged in all cases.

**Known limitation:** until priority 3, rejected or unevaluated candidates are retained on disk but not yet selectable in Inspect. This update only improves optimizer reliability and outcome transparency; it does not silently bypass optical validation or make a candidate the new default.

## Testing performed while building this patch

- All existing and new refinement unit tests pass with PyTorch CPU, including full-face zero-Gaussian-gradient and mesh export tests.
- In an exported **256 × 352** Rune Studio plate smoke test using **2,000 training faces** (for a bounded test), full-vertex corrections, a synthetic density and six iterations, adaptive optimization accepted six steps: surrogate loss fell from about **36.25 to 25.01**. The independent **1,000/2,000-ray smoke validation found the candidate optically worse and did not accept it**. These low ray counts and synthetic target are a pipeline test, *not an optical-performance result*.
- The React TSX source parses with TypeScript; the API request model validates new fields. A full Vite build and a full-face 160-iteration run on your Mac have not been performed here.

## Next three planned updates (in order)

2. **Optical quality scoring:** edge-first composite score (provisional weights 45% edge, 30% overall, 15% high-pass, 10% capture), normalization/calibration, paired-seed uncertainty, clear comparison of metrics, and separation of measured gains from confidence. Train/evaluate priority alignment.
3. **Surface variants and unrestricted inspection:** retain every refinement as an accessible variant, show all candidates (including underperformers), support history and before/after images/meshes, make scores descriptive instead of a visibility gate.
4. **High-fidelity rendering and resolution:** flux-conserving target resampling, optional 512² fine-detail training, an improved deterministic irradiance estimator and eventually projected-facet flux integration. Rectangle-shaped target/OT/detector and configurable glass aperture remain on the longer-term roadmap.

This roadmap is included so we can execute those independent updates sequentially without mixing causes and effects.
