# Rune Studio — Update C (projection images + small validation)

This patch is based on **the working Update B application**. It preserves the 3D GlassViewer, all Prepare functionality, Design/Inspect navigation, saved projects, and OBJ/STL exports.

## What changes

1. `apps/web/src/App.tsx` — replaces the old plot with a clean projection viewer; fixes numeric fields that inserted a leading zero after clearing; references the **target belonging to the selected run**.
2. `apps/web/src/App.css` — crisp clean-image cards, metrics, small input-validation style.
3. `apps/web/src/ProjectionViewer.tsx` — **new**. Saved target on the left; projection, floor-adjusted expected light, or error map on the right; metrics and SHA-256 input provenance.
4. `apps/api/main.py` — adds clean asset endpoints and a **render-projection** endpoint for completed runs without reoptimizing their meshes. New runs automatically generate these assets.
5. `forward_raytrace_image.py` — an additive `--raw-output-dir` option that saves `projection.png`, `target_irradiance.png`, `difference.png`, `metrics.json`. The existing `comparison.png` and metrics calculations remain unchanged.

No edits to C++, `prepare_target.py`, `GlassViewer.tsx`, or the optimizer are needed. Existing old runs remain intact.

## Install

Download `rune_studio_update_C_patch.zip` to `~/Downloads`. From the `caustics/` root:

```bash
cd ~/Documents/Optical_Storage/caustics
mkdir -p .rune_update_c_backup/apps/web/src .rune_update_c_backup/apps/api
cp apps/web/src/App.tsx .rune_update_c_backup/apps/web/src/
cp apps/web/src/App.css .rune_update_c_backup/apps/web/src/
cp apps/api/main.py .rune_update_c_backup/apps/api/
cp forward_raytrace_image.py .rune_update_c_backup/
unzip -o ~/Downloads/rune_studio_update_C_patch.zip -d .
```

**Do not commit `.rune_update_c_backup/`**. You can remove it after the update is verified. The patch does not alter your existing repository `README.md`.

FastAPI `--reload` will usually restart automatically when `main.py` changes. To be certain, stop the server with Ctrl+C and start it again:

```bash
conda activate glass-meep
cd ~/Documents/Optical_Storage/caustics
python -m uvicorn apps.api.main:app --reload --host 127.0.0.1 --port 8000
```

If Vite isn't running:

```bash
cd ~/Documents/Optical_Storage/caustics/apps/web
npm run dev
```

No npm installs or C++ rebuilds required. `forward_raytrace_image.py` still requires the Python packages already used by your working ray tracer (NumPy, Pillow, Matplotlib).

## Test against the glass you already generated

1. Open **Design**. Clear the columns/rows/rays field, type a new number: there should be no leading zero. Blank/invalid values disable Generate Surface.
2. In **Inspect**, the 3D GlassViewer should behave exactly as before.
3. Click **Inspect Projected Image**.
4. Existing runs created before this patch will show **Generate Projection Images**. Click once. The API reruns **only the ray tracer** using that run's saved mesh and density; the optimizer and existing geometry are untouched.
5. The clean preview will show your **actual saved target PNG**, a standalone projection raster (without Matplotlib axes), and metrics. Try **Expected Light** and **Error Map** modes, and click either image to see its native-size PNG.
6. Generate a new surface when ready. New runs automatically get the clean image assets on completion.

Generated artifacts in the run directory:

```
apps/data/projects/<project-id>/runs/<run-id>/
  optimized_surface.obj
  optimized_plate.obj
  optimized_plate.stl
  comparison.png            # retained original scientific plot
  projection.png            # clean grayscale raster, 512x512
  target_irradiance.png     # density including nonzero floor
  difference.png            # visual error map
  metrics.json              # correlations + hashes of density/mesh
  run.json                  # status & linked target_id
```

The left-side image in Inspect is **not** `target_irradiance.png`: it is served directly from the corresponding saved target's `target_preview.png`. This is intentional. The normalized density includes a nonzero floor and therefore can look different from the saved prepared image; *Expected Light* reveals the physical comparison target.

The 512px projection uses the same underlying ray hit positions as the original comparison; it does not increase light-ray count or create additional optical detail. The ray histogram is smoothed for display at a corresponding physical bandwidth, and the projection/reference share an exposure scale. Error map uses independent normalization to show subtle errors. Scientific metrics retain their previous 256px smoothing defaults.

`metrics.json` stores SHA-256 of the density file and optimized mesh used by the ray tracer. The API compares these to the actual saved files after generation. This validates **file pairing**, not optical-model fidelity.

## Smoke testing performed for this patch

- Python syntax checks for backend and raytracer.
- FastAPI local smoke test: target/run asset routing, clean PNG + JSON responses, forbidden-asset rejection.
- Re-render of a legacy completed run using existing OBJ meshes and saved density without running optimization.
- Clean projection/expected-light/error PNGs were produced at 512x512.
- Original `comparison.png` was byte-for-byte identical with and without the new clean-export option for identical ray inputs.
- React TSX files parsed and transpiled successfully; stylesheet parsed. Full Vite/Three.js build and live browser rendering weren't run here because node dependencies aren't installed in this execution environment. Verify with `npm run build` on your Mac.

## Out of scope for Update C

No 3D material/lighting refinements, no optical algorithm tuning, no raw wave optics, no new text editor, and no project-navigation redesign. Next: assess the actual glass/projection visual quality; if discrepancies remain, Update D compares a saved run end-to-end. After that: improve the glass appearance and additional Inspect visualization modes.
