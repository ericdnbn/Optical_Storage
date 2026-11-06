# Rune Studio — High-Detail Rendering-Guided Refinement (experimental v2)

**Install on top of** the earlier Rendering-Guided Refinement patch, which itself requires the High-Resolution and Projection Quality updates. This patch does **not** replace the working OT/Ceres solver or change the normal 10-million-ray, zero-Gaussian-smoothing Inspect baseline.

## What changes

| Setting | Old refiner | This patch |
|---|---:|---:|
| Training detector | 128 × 128 | **256 × 256** default; 128/512 available via CLI/API |
| Gaussian filter in training loss | σ=1.2 pixels | **σ=0** default |
| Corrections | 32 × 44 | **Coarse**, **Fine** (half vertex grid), **Full** (every vertex) |
| Max correction parameter | 3 µm | **10 µm** default; adjustable 0.25–30 |
| Triangle evaluation | 24,000 sampled faces | **Every face** by default |
| Quadrature | 4 locations/triangle | **9 face-varying fixed locations/triangle** by default; 4/16 options |
| Edge-loss coefficient | 0.4 | **1.0** default; adjustable |
| Capture penalty | Boolean, no useful gradient | Differentiable outside-detector distance penalty |
| Acceptance | Single 1M-ray check | Paired 1M, 5M and 10M ray checks, **two seeds at 10M** |

The training renderer still uses *bilinear four-pixel splatting*: each deterministic ray sample contributes to its nearest detector pixels. This is an approximation of detector irradiance and gives useful gradients; it is **not** an additional Gaussian filter or model of solar angular/diffraction blur. A truly integrated projected-facet flux renderer is a separate future research effort. Increasing quadrature samples and evaluating all triangles reduces (but cannot eliminate) numerical integration error.

For a 256 × 352 surface with 179,010 triangles, 9 samples/triangle means **1,611,090 differentiable ray samples each forward training pass**. Checkpointing and batches of 4,096 faces trade time for reduced intermediate memory. This can be a heavy CPU calculation on an Intel Mac, especially in `Full` mode. The refiner intentionally limits the surface to 400,000 vertices and training quadrature to 3 million samples per pass; this is **not** a limit on the C++ solver or the separate ray tracer.

## Installation

From the root directory `~/Documents/Optical_Storage/caustics`:

```bash
mkdir -p .rune_refine_v2_backup/apps/api .rune_refine_v2_backup/apps/web/src .rune_refine_v2_backup/tests
cp render_guided_refinement.py forward_raytrace_image.py .rune_refine_v2_backup/
cp apps/api/main.py .rune_refine_v2_backup/apps/api/
cp apps/web/src/App.tsx .rune_refine_v2_backup/apps/web/src/
cp tests/test_refinement_export.py .rune_refine_v2_backup/tests/

unzip -o ~/Downloads/rune_studio_high_detail_refinement_patch.zip -d .
```

The installation changes `render_guided_refinement.py`, `forward_raytrace_image.py` (additional unsmoothed metrics), `apps/api/main.py`, `apps/web/src/App.tsx`, and adds `tests/test_refinement_v2.py`; `tests/test_refinement_export.py` is packaged unchanged to make this zip self-contained for regression checks. **It extends `forward_raytrace_image.py` with new unsmoothed quality metrics without changing the physical ray path, default baseline image, or rendering settings.** It does not change `ProjectionViewer.tsx`, `GlassViewer.tsx`, C++, or the original data.

The optional PyTorch subprocess environment from the previous patch is still supported. To check:

```bash
conda activate glass-meep
python -c 'import torch; print(torch.__version__)'
```

If Torch is not available in `glass-meep`, keep the isolated interpreter set from the previous update:

```bash
export RUNE_REFINEMENT_PYTHON="$(conda info --base)/envs/rune-refine/bin/python"
"$RUNE_REFINEMENT_PYTHON" -c 'import torch; import numpy; import PIL; print(torch.__version__)'
```

For an Intel macOS system, do not install a recent unsupported macOS x86-64 PyTorch release into `glass-meep`. Refer to the previous refinement patch's isolated environment steps. The API process remains in `glass-meep`, while only the refiner runs in its own Python interpreter.

Then restart FastAPI from the `caustics` root:

```bash
python -m uvicorn apps.api.main:app --reload --host 127.0.0.1 --port 8000
```

Vite refreshes automatically. No C++ rebuild or new web dependencies are required.

## In-app experiment

1. Open **Design** and select a completed OT/Ceres run, preferably your known **128 × 176** mesh for the first smoke test or **256 × 352** for the actual fidelity study.
2. Under **Rendering-Guided Refinement**, select a correction detail setting: Coarse, Fine (default), or Full (per-vertex).
3. Start with **Fine**, **9 samples per triangle**, **10 µm**, **edge weight 1.0**, and **40 iterations**. The detector uses 256² and training sigma=0.
4. Click **Refine Surface**. The original OBJ/STL and normal 10-million-ray baseline projection are never overwritten.
5. Read the independent convergence lines: 1M (seed 7), 5M (seed 7), 10M (seed 7), 10M (seed 19). Each line compares the original and candidate using **the same ray count, seed, detector size, and no Gaussian smoothing**.
6. If accepted, select the refined surface in Inspect. If rejected, the candidate is retained in the run's experiment files, but the original remains the selectable geometry.
7. To test a different correction setting on the **same original surface**, choose **Run New Refinement Experiment**. Previous experiments are archived in `apps/data/projects/<project>/runs/<run>/refinement_history/<prior-job-id>/`. The latest experiment is at `refinement/` and is the only one exposed in the current Inspect controls.

## Acceptance and convergence

This is a **conservative safeguard**, not a proof of statistical significance or improved physical sunlight performance.

- Training objective must fall by at least 0.1%. If it does not, expensive high-ray-count validation is skipped.
- With promising training loss, the refiner compares the two OBJ geometries using the unchanged independent `forward_raytrace_image.py`.
- Fine-detail score = average of new **unsmoothed edge** and **unsmoothed high-pass** correlations computed from the 256² independent ray histogram. Existing 0.5px-smoothed legacy metrics stay available for compatibility and coarse-quality checks.
- The detail improvement must be positive at 5M, positive in **both** independent 10M seeds, average at least 0.002 at 10M, with no >0.003 coarse-correlation drop or >1.5-percentage-point loss of detector capture at the 10M level.
- If accepted, separately publish a 10-million-ray, **0px-smoothed** Inspect projection.

Thus, passing the checks suggests—but does not establish—that the candidate's improvement survives reduced Monte Carlo noise. For research-grade evidence, additional seeds and uncertainty estimates would still be needed.

## File outputs

```
apps/data/projects/<project>/runs/<run>/
  optimized_surface.obj              # UNCHANGED OT/Ceres surface
  optimized_plate.obj                # UNCHANGED
  projection.png                     # UNCHANGED 10M/0px baseline
  refinement/
    job.json                         # status and progress
    refinement.json                  # settings, convergence, independent score deltas
    training_history.json            # every training step, individual loss components
    refined_surface.obj              # candidate, even if rejected
    refined_plate.obj
    refined_plate.stl
    validation/
      1000000_seed7/{original,candidate}/
      5000000_seed7/{original,candidate}/
      10000000_seed7/{original,candidate}/
      10000000_seed19/{original,candidate}/
    final_render/                    # generated only if candidate accepted
  refinement_history/                # archived earlier attempts, if any
```

## Tests

```bash
python -m py_compile render_guided_refinement.py apps/api/main.py
python -m unittest discover -s tests -p 'test_refinement*.py' -v
cd apps/web && npm run build
```

The Python suite verifies original/candidate plate export, coarse/fine/full correction grids, that training with σ=0 backpropagates, that the outside-screen loss carries gradients, and that a candidate failing at a second 10M seed is rejected.

**Validation in the patch-building environment:** Passed all Python unit tests, syntax-checked the modified TSX, and ran the new refiner end-to-end on a 16 × 20 synthetic plate with the actual independent ray tracer (using deliberately *small* ray counts for speed). Also ran the training and export loop against a real 128 × 176 Rune Studio OBJ/plate. The candidate was rejected, as expected under those low-count smoke tests. **Not yet validated:** Full 40-iteration 256 × 352 refinement on the user's Intel Mac; actual 1M/5M/10M/10M independent-ray ladder; full local Vite build. Run those locally before assessing whether the method improves optical detail.

## Limits / scientific caveats

- The 10 µm bound applies to trainable *local height corrections before a global height re-zeroing* that maintains the plate's minimum backing thickness. The final absolute vertex height difference can differ slightly; its actual maximum is recorded in `refinement.json`.
- Full per-vertex correction can overfit the differentiable approximation, produce steep local slopes, or be less manufacturable. Surface regularization and validation help but do not eliminate these risks.
- `training_sigma=0` disables **Gaussian training filtering**, but the bilinear splat's two-pixel footprint is a reconstruction kernel. There are still numerical sampling artifacts and bias.
- Edge and high-pass scores are not direct measurements of letter legibility or optical modulation transfer function (MTF). Their agreement across ray counts is a useful but imperfect proxy.
- This is an experimental geometric-optics differentiable renderer, not a wave-optics/diffraction/solar-source simulator, not a reproduction of a published research codebase, and not guaranteed to improve a given target.

## Rollback

Restore the four changed files from `.rune_refine_v2_backup/`. Generated experiment directories remain on disk. The baseline geometry and original projection were never touched.
