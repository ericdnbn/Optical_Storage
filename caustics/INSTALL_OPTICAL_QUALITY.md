# Rune Studio — Update 2 of 4: Optical Quality Evaluation

This patch applies **on top of the Refinement Optimizer Reliability** update. It is an optical-quality/evaluation change, not a new surface solver.

## What's included

1. New `refinement_quality.py`: edge-first, range-normalized *comparison index* (45% edge correlation, 30% raw image correlation, 15% high-pass correlation, 10% captured ray fraction).
2. Independent paired-ray evaluation at 1M and 5M, plus **five** independent 10M seeds for each candidate and its original reference. All calculations use the same unblurred 256x256 validation detector. Each original/candidate pair uses identical incident-ray samples.
3. Mean index difference, per-component contributions, standard error and exploratory 95% Student-t interval of paired improvements. An index increase of any magnitude can count as a tentative improvement; no artificial +0.002 correlation cutoff. A *confirmed* improvement needs five independent highest-ray seed pairs and an approximate 95% interval strictly above zero. Training loss never directly determines this classification.
4. Existing `refinement.json` files with fewer seeds receive an **informational new quality score** when loaded through FastAPI; no files are changed or rerun. A historically accepted candidate remains accepted and inspectable, with the new confidence label noting the limited seed count.
5. A clear current-surface indicator on Inspect, separate buttons on Design to inspect original versus validated refined geometry, and a quality-score breakdown on Design.

**Deliberately not in this update:** a new training objective, new renderer, new OT grids, a 512x512 training detector, or the full refinement-history/variant-browser. Those remain separate changes to preserve experimental comparability.

## Install

1. Download `rune_studio_optical_quality_update2.zip` to your Mac's Downloads folder.
2. In Terminal, from the caustics repo root, back up the current working files:

```bash
cd ~/Documents/Optical_Storage/caustics
mkdir -p .rune_quality_v2_backup/apps/api .rune_quality_v2_backup/apps/web/src
cp render_guided_refinement.py .rune_quality_v2_backup/
cp apps/api/main.py .rune_quality_v2_backup/apps/api/
cp apps/web/src/App.tsx .rune_quality_v2_backup/apps/web/src/
```

3. Extract the zip at the repo root:

```bash
unzip -o ~/Downloads/rune_studio_optical_quality_update2.zip -d .
```

4. Validate Python in your current development environment. The scoring module uses **only the Python standard library**; no additional package is needed.

```bash
python -m py_compile refinement_quality.py render_guided_refinement.py apps/api/main.py
python -m unittest discover -s tests -p 'test_refinement*.py' -v
```

5. Restart the FastAPI process using your usual `glass-meep` environment and `RUNE_REFINEMENT_PYTHON` path if you use a separate PyTorch refinement environment.

```bash
conda activate glass-meep
python -m uvicorn apps.api.main:app --reload --host 127.0.0.1 --port 8000
```

Vite should hot reload. Optional frontend verification:

```bash
cd apps/web
npm run build
```

There are **no C++ changes or npm dependencies**.

## See the score for your already completed refinement

Open the project and existing completed run in Design. The API adds a quality summary on read from your persisted independent-validation results. No 10-million-ray rerun is necessary.

For your Nov 6 result, it should show approximately:

| Component | Original | Candidate | Delta |
|---|---:|---:|---:|
| Edge correlation | 0.485 | 0.721 | +0.236 |
| High-pass correlation | 0.534 | 0.750 | +0.216 |
| Raw correlation | 0.940 | 0.969 | +0.030 |
| Capture | 100% | 99.9977% | -0.0023 pp |

The normalized, weighted comparison index is **84.029 → 91.408** (+7.378 points). Because the previous run contains just two independent 10M seeds, it will be **tentative under the new five-seed confidence rule**, even though it **remains accepted and available** under its earlier validation. This is a reporting qualification, not a reversal of your established result.

## Viewing the refined surface

On Design, a completed *accepted* refinement displays **INSPECT REFINED RESULT →** alongside the **INSPECT ORIGINAL RESULT →** button. They select which geometry opens in Inspect. On Inspect, an unmistakable banner shows **VIEWING: ORIGINAL OT/CERES SURFACE** or **VIEWING: RENDERING-GUIDED REFINED SURFACE**. Switching changes both the mesh and exports, and the corresponding projection comparison. It never overwrites original geometry.

*Full candidate inspection regardless of statistical score, archived history selection and rejected/unevaluated candidate projection rendering remain planned for Update 3.*

## Metric and confidence limitations

The composite index is an explicitly **provisional research score**, not a calibrated perceptual or manufacturing-readiness measure. Each correlation is linearly range-normalized from [-1,1] to [0,1]; capture is a [0,1] fraction. Score is 100 times the 45/30/15/10 weighted sum. This puts all contributions on bounded ranges, but does **not** make equal unit changes equally perceptually meaningful. Record all component deltas and calibrate weights against a benchmark suite later.

The t interval is calculated over **paired seed-level delta scores at 10M rays only**. The comparisons at 1M and 5M are convergence diagnostics, **not independent replicas** added to statistical sample size. A 95% t interval with five seed pairs remains an approximate Monte Carlo uncertainty estimate, not uncertainty about material properties, manufacturing tolerances or sun spread. For confirmation, a positive interval excluding zero is required. Large capture regressions are flagged as warnings instead of silently hiding a candidate.

A newly confirmed candidate is published to the established refinement asset route. The other classes still produce a refinement report and preserve candidate geometry, but full browsing/preview is postponed to Update 3. The original baseline continues to use 10,000,000 rays at 0px Gaussian smoothing.

## Compute cost

The new default validation traces **112 million rays in total across original and candidate surfaces**: two 1M passes, two 5M passes and ten 10M passes, plus a 10M candidate publication render if confirmed. The renderer's bounded-memory batching remains unchanged. Expect longer validation, especially on a CPU-only Mac. In this patch, the five seeds are fixed in FastAPI to keep the research comparison consistent. If a validation pass fails, the original surface remains untouched.

## Objective alignment

Training still minimizes differentiable pixel/edge MSE plus geometry/capture regularizers. Evaluation now reports edge, raw, high-pass and capture correlations via independent ray tracing. The new report stores whether *the two objectives moved in the same direction*. **We intentionally do not modify the already successful training loss in Update 2**: changing the optimizer objective at the same time as judging it with a new score would erase a useful controlled comparison. Targeted alignment work (e.g., differentiable high-pass loss/flux-conserving resampling) is proposed for Update 4, after we validate the evaluation criteria.

## Sequence remaining

- **Update 2 (this patch):** edge-first optical-quality score, repeatable seed evaluation, basic outcome and selection clarity.
- **Update 3:** full surface variant inspection and refinement history, including poorly-scored and non-evaluated candidates; explicit preferred-surface selection.
- **Update 4:** high-fidelity differentiable optical renderer, flux-conserving target resizing, optional 512x512 training and detector diagnostics.

The longer-term geometry roadmap still includes rectangular target/OT/detector grids, variable glass dimensions, physical solar illumination and manufacturability modeling.
