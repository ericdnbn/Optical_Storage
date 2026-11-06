# Rune Studio — Projection Quality Diagnostics + Screen Distance

This patch builds on the **working Update C frontend** and **does not modify** `GlassViewer.tsx`, `prepare_target.py`, the OT/Ceres libraries, or existing user project data. All UI/API copy continues to use **Rune Studio**.

## Files changed

- `apps/web/src/App.tsx`: screen distance input on Design; sends distance with each new optimization; displays the distance in run history.
- `apps/web/src/ProjectionViewer.tsx`: explicit *Render Diagnostic* controls, saved diagnostic variants, three-up target/baseline/diagnostic comparison, multiscale/edge/high-pass metrics.
- `apps/web/src/App.css`: styling for quality diagnostics. Preserves the existing arcade-style UI and high-definition image rendering.
- `apps/api/main.py`: persist screen distance per run; pass it to the optimizer and ray tracer; new asynchronous diagnostic endpoints with separate saved output folders and SHA-256 provenance checks.
- `forward_raytrace_image.py`: add multiscale correlation and high-frequency/edge correlation metrics; allow display exposure to remain identical across diagnostic smoothing levels.
- `examples/optimize_image.cpp`: add optional **sixth command-line positional argument** `distance_m` (for new runs). If omitted, the old behavior is exactly 1.5 m.

This patch **does require rebuilding** the C++ `optimize_image` executable. We use the same engine to design the surface for the chosen distance; changing only ray tracing distance would not be physically correct.

## Installation

Back up these six files on your Mac **before** extracting the patch. From the caustics root:

```bash
cd ~/Documents/Optical_Storage/caustics
mkdir -p .rune_quality_backup/apps/web/src .rune_quality_backup/apps/api .rune_quality_backup/examples
cp apps/web/src/App.tsx apps/web/src/ProjectionViewer.tsx apps/web/src/App.css .rune_quality_backup/apps/web/src/
cp apps/api/main.py .rune_quality_backup/apps/api/
cp forward_raytrace_image.py .rune_quality_backup/
cp examples/optimize_image.cpp .rune_quality_backup/examples/

unzip -o ~/Downloads/rune_studio_quality_diagnostics_patch.zip -d .
```

**Source-compatibility note:** The included `examples/optimize_image.cpp` is based on the latest optimizer source shared during our development (512 OT, 10 Ceres passes, fixed 63.5 × 88.9 mm aperture, 3 mm backing). If you've subsequently modified that C++ file locally, review the diff first rather than overwriting valuable changes. The substantive changes to the C++ file are only: accept an optional sixth CLI arg, parse/validate `distance_m`, and replace the constant `L=1.5` with the parsed value. The new endpoint always passes this argument.

Rebuild the optimizer using your working `glass-meep` environment (keep the environment active):

```bash
conda activate glass-meep
cd ~/Documents/Optical_Storage/caustics
cmake --build build --target optimize_image -j2
```

Restart the API (using your normal Terminal 1 setup):

```bash
python -m uvicorn apps.api.main:app --reload --host 127.0.0.1 --port 8000
```

Vite should hot-reload the frontend. For an extra check:

```bash
cd apps/web
npm run build
npm run dev
```

No new npm or Python packages are required beyond Update C.

## Test 1 — Sharpness diagnostics on your existing optimized plate

1. Open **Inspect** on the existing completed Voltaic pile run; click **Inspect Projected Image**.
2. Under **Rendering Diagnostics**, select **1,000,000 rays** and **0 px (raw)**, then **Render Diagnostic**.
3. Once ready, select that variant from **View Result**. Inspect will show **saved target / original baseline / diagnostic** side by side. Observe whether fine details reappear versus merely showing noise.
4. Repeat with **0.5 px smoothing** at the same ray count. Changing smoothing changes **display/postprocessing only**, not geometry or incident light.
5. Then hold smoothing at **0.5 px** and increase to **2,000,000 or 5,000,000 rays**. Higher ray counts reduce sampling noise. All variants are persisted with each optimization run.
6. Compare **RAW (0.0), σ 0.5, σ 1.5, σ 3.0** multiscale correlations plus **HIGH-PASS DETAIL** and **EDGE CORRELATION**. These numbers are computed at the same 256 × 256 metric resolution, so they are comparable across saved variants. Compare like-for-like ray counts to isolate smoothing.

- Diagnostics save to `apps/data/projects/<project-id>/runs/<run-id>/diagnostics/<diagnostic-id>/`.
- The original baseline projection, target PNG, optimized OBJ/STL files, density, and original metrics are **never overwritten** by a diagnostic rerender.
- New renders use the same *screen distance saved with the original run*, **defaulting to 1.5 m for legacy runs**.
- Display exposure is held to the same 1.5 px reference even when you request 0 px smoothing. High contrast is not invented by per-render autoscaling.
- Results use a fixed PRNG seed 7 for reproducibility. Changing ray count does not guarantee that the smaller point sample is a strict subset of the larger one.

**How to interpret results:** Higher global correlation does **not** guarantee legible text. High-pass and edge correlation are diagnostic heuristics, sensitive to Monte Carlo noise and the 256px analysis grid—not a measured optical modulation transfer function. If 0 px remains blurry rather than merely noisy, the bottleneck is more likely in the reconstructed surface, faceted ray model, or input feature encoding than in Gaussian display smoothing.

## Test 2 — New screen distance on Design

1. In **Design**, select a saved prepared target.
2. Set surface dimensions and ray count as before; a new **Screen distance (m)** input defaults to **1.5** and accepts **0.25 to 10.0 m**. It can be temporarily empty while editing.
3. Test with **1.5 m** initially to confirm previous behavior, then try a **new run** at **2.0 m**.
4. The run history includes the distance. This distance is passed to **both** the C++ surface optimizer (to determine the surface) and the Python ray tracer (to simulate the surface), and saved in `run.json`.
5. **Do not assume an old surface is valid at a new distance.** A new distance needs a **new optimization**; diagnostic rerenders intentionally preserve the original run's distance.

Distance is measured along +Z from the **flat glass entrance face** to the screen plane. The physical aperture is still 63.5 × 88.9 mm. We have **not** yet made screen dimensions or glass dimensions independently configurable in the solver, even though image preprocessing has its own dimensions.

## Tests run in the preparation environment

- Python syntax checks for API and ray tracer: passed.
- TypeScript/TSX transpilation syntax diagnostics for both UI files: passed.
- Real ray tracing against a previously generated OBJ: 50,000 rays, 0 px and 1.5 px smoothing; independent outputs, identical reference exposure, and new multiscale metrics: passed.
- API diagnostic endpoint: created job, polled to ready, fetched PNGs/metrics, validated file SHA-256 and unchanged mesh: passed.
- Screen distance API: accepted 2.25 m, persisted it, and rejected invalid distance values: passed (the full Ceres optimization wasn't run here).
- Different ray-tracer screen distances generate different projection images: passed.
- Full Vite compilation and full C++ rebuilding **must still be verified on your Mac**; the numerical C++ dependency tree isn't fully available in the test environment.

## Next steps

Once we've established the sharpness/noise tradeoff, investigate the *actual source* of fine-detail loss, then return to high-fidelity 3D glass rendering and a better-positioned Inspect/Projection mode switch. Continue making narrow changes, with regression tests after each.
