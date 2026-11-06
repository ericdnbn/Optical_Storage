# Rune Studio — Optional rendering-guided refinement + unsmoothed 10M-ray baseline

This patch is based on the **High-Resolution Update** (after Updates A, B, C and the Quality Lab).
It changes no C++ source files and does not alter `prepare_target.py`.

## Files changed

- `apps/api/main.py` — opt-in refinement job routes, progress, validation and safe assets; **baseline projection now uses at least 10,000,000 rays and `--smooth-px 0`**. Older runs can be rerendered with the new baseline.
- `apps/web/src/App.tsx` — a **Refine Surface (Experimental)** button in Design after optimization, plus an accepted candidate/initial surface selector in Inspect. Design's minimum baseline render is 10M rays, with the existing 1B upper limit.
- `apps/web/src/ProjectionViewer.tsx` — baseline descriptions come from actual saved metrics, with a legacy-render warning and regeneration button; diagnostics keep all prior controls and resolutions.
- `forward_raytrace_image.py` — command-line default to 10M rays and zero Gaussian smoothing. No changes to Snell's law, ray intersections, or sampling algorithm.
- **NEW** `render_guided_refinement.py` — a PyTorch CPU differentiable geometric-optics triangle-splat renderer; small control-grid corrections bounded in micrometers; pixel, gradient and smoothness losses; independent Monte Carlo validation; new self-contained OBJ/STL export.
- `tests/test_refinement_export.py` — geometry and baseline-preservation regression test.

## Installation

From `~/Documents/Optical_Storage/caustics`:

```bash
mkdir -p .rune_refinement_backup/apps/api .rune_refinement_backup/apps/web/src
cp apps/api/main.py .rune_refinement_backup/apps/api/main.py
cp apps/web/src/App.tsx apps/web/src/ProjectionViewer.tsx .rune_refinement_backup/apps/web/src/
cp forward_raytrace_image.py .rune_refinement_backup/forward_raytrace_image.py
unzip -o ~/Downloads/rune_studio_refinement_patch.zip -d .
```

First check whether your API's Python already has PyTorch:

```bash
conda activate glass-meep
python -c 'import torch; print(torch.__version__)'
```

If that succeeds, no additional package setup is necessary. **For Intel macOS**, PyTorch **2.2.2 was the last release with official x86_64 wheels**; do not blindly install a current PyTorch version. To isolate the experimental optimizer from your working optical environment:

```bash
mamba create -n rune-refine -c conda-forge python=3.11 'numpy<2' pillow matplotlib -y
conda run -n rune-refine python -m pip install 'torch==2.2.2'
conda run -n rune-refine python -c 'import torch; import numpy; import matplotlib; print(torch.__version__)'
```

Start **FastAPI** from the caustics root with the refiner's interpreter selected (only when using the separate environment):

```bash
conda activate glass-meep
export RUNE_REFINEMENT_PYTHON="$(conda info --base)/envs/rune-refine/bin/python"
python -m uvicorn apps.api.main:app --reload --host 127.0.0.1 --port 8000
```

The API server still uses `glass-meep`, preserving all original optical dependencies. Only the new refinement subprocess runs under `rune-refine`. The ray tracer invoked for its validation also needs Pillow, NumPy and Matplotlib in that separate environment (included above).

With Vite running, navigate to Design, select a **completed** optimization and choose **REFINE SURFACE (EXPERIMENTAL)**. The original Ceres mesh stays untouched. The experimental stage currently supports at most **400,000 vertices**; this limit does not affect the original C++ optimizer, which still permits 1024 x 1024.

While testing, leave the same FastAPI process running. Restarting the server interrupts an active optional refinement job rather than attempting to resume its Python optimizer from an unknown intermediate state. If you want a second candidate for the same surface, create a separate optimization run for now; this v1 stores one refinement per run.

## What to expect

1. The original mesh is used as the starting point; Torch varies small, bounded Z corrections on a coarse control grid.
2. Training uses a deterministic **differentiable geometric-optics renderer**. Gaussian smoothing here stabilizes the *training objective only*; it is not applied to the normal Rune Studio baseline image.
3. The original and candidate meshes are independently ray-traced using the same seed and **1,000,000 validation rays each**, and detail and coarse-quality metrics are compared. This is a noisy but independently generated acceptance gate, not guaranteed scientific proof of improvement.
4. If validation fails, Rune Studio **rejects the candidate**, leaves the baseline untouched, and explains the outcome. Do not be surprised by rejections: the point is to learn whether this stage improves real ray-traced detail.
5. If the candidate passes, Rune Studio performs an **additional 10,000,000-ray unsmoothed render** for the refined variant. Inspect then offers original/refined mesh modes, projection comparisons, and downloads. Validation comparisons are based on 1M rays, while the displayed accepted projections use 10M.

The baseline image for **new** runs now uses **10M rays and 0 px smoothing** by default (or the larger ray count explicitly requested in Design). Existing run images are *not* silently rewritten. Open Inspect → Inspect Projected Image → **Render New Baseline** if a legacy baseline has fewer rays or nonzero smoothing. The Quality Lab remains available for all diagnostic ray counts and smoothing options.

**Not a reproduction of a published method:** This is a conservative, experimental implementation inspired by the general approach of rendering-guided refinement. It uses CPU PyTorch automatic differentiation, coarse height controls, triangle sampling, bilinear detector splatting, an edge loss and independent validation. It does not implement full wave optics, sunlight blur, a production-grade differentiable flux solver, or a guarantee of better detail.

## Tests

```bash
python -m py_compile render_guided_refinement.py forward_raytrace_image.py apps/api/main.py
python -m unittest discover -s tests -p test_refinement_export.py -v
cd apps/web && npm run build
```

Start with a completed **128 x 176** or **256 x 352** mesh. Confirm (a) a status appears in Design, (b) the original mesh and projection remain unchanged, (c) rejected candidates do not become exportable, and (d) accepted candidates can be compared from Inspect. Run the next refinement only once those checks pass.

## Paths

```
apps/data/projects/<project>/runs/<run>/
  optimized_surface.obj                  # original untouched
  optimized_plate.obj                    # original untouched
  optimized_plate.stl                    # original untouched
  projection.png                         # baseline, 10M+ rays, 0px smoothing after rerender
  metrics.json
  refinement/
    job.json                             # job status
    refinement.json                      # independent acceptance details
    refined_surface.obj                  # separate candidate
    refined_plate.obj
    refined_plate.stl
    validation_original/                 # 1M-ray independent check
    validation_candidate/
    final_render/                        # only if accepted: 10M-ray raw projection
```

## Roll back

Copy the 4 original files from `.rune_refinement_backup` to their former paths. Leave existing saved assets intact. Nothing in this patch overwrites baseline surface geometry, so rolling back application code is straightforward.
