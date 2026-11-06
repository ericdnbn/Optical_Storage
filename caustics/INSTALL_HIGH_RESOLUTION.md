# Rune Studio — 1024-mesh / one-billion-ray limit update

**Patch files (five existing source files):**

- `apps/web/src/App.tsx`: Design allows up to 1024 columns/rows and 1,000,000,000 ray samples; warns for expensive configurations.
- `apps/web/src/ProjectionViewer.tsx`: free-entry ray count up to 1,000,000,000 for saved-surface rerenders, plus progress indicator and Cancel Render button.
- `apps/web/src/App.css`: matching numeric-input styling.
- `apps/api/main.py`: matching server-side validation, large-render timeout handling, diagnostic progress and cancellation.
- `forward_raytrace_image.py`: bounded-memory ray sampling, histogram accumulation and progress messages. CLI also accepts optional `--ray-batch-size` (default 200000, max 1000000).

**New file:** `docs/RUNE_STUDIO_ROADMAP.md`, tracking the requested future rectangular target/OT/detector and arbitrary plate geometry work.

**Not changed:** C++ optimizer, OT/Ceres libraries, `prepare_target.py`, `GlassViewer.tsx`, existing project data, current 512×512 target/OT grid, plate size (63.5×88.9mm), ray-trace smoothing defaults or projection physics.

## Install

From the `caustics` root on the Mac:

```bash
cd ~/Documents/Optical_Storage/caustics
mkdir -p .rune_limits_backup/apps/web/src .rune_limits_backup/apps/api
cp apps/web/src/App.tsx apps/web/src/ProjectionViewer.tsx apps/web/src/App.css .rune_limits_backup/apps/web/src/
cp apps/api/main.py .rune_limits_backup/apps/api/
cp forward_raytrace_image.py .rune_limits_backup/
unzip -o ~/Downloads/rune_studio_high_resolution_patch.zip -d .
```

Restart the FastAPI server from the `caustics` root with the `glass-meep` environment active:

```bash
conda activate glass-meep
python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000 --reload
```

Vite should hot-reload; for a frontend build check:

```bash
cd apps/web
npm run build
```

There are no new Python/npm dependencies and **no C++ rebuild is necessary** for this patch, because your current `optimize_image.cpp` already accepts up to 1024 per surface dimension.

## Test safely

1. Open **Design** and verify columns and rows allow `1024`, and Ray Samples allows `1000000000`. Test with a small mesh such as `128×176` and 1–5 million rays first.
2. Check that `1025` columns and `1000000001` rays are rejected.
3. Open a completed run, **Inspect Projected Image**, and rerender its projection with a custom ray count. The progress indicator should update and **CANCEL RENDER** should work while running.
4. Rerender with 5 million rays and 0 px smoothing and compare against the previous result. The surface geometry and target SHA-256 should stay unchanged.
5. Increase rays in controlled increments only after verifying your Mac has the necessary resources. A very dense 1024×1024 surface can still use large amounts of memory independent of the ray-batch size.

## Important limits of this release

- Raising a ray count **does not generate a more detailed glass surface**; it samples the *existing* optimized geometry more thoroughly. Mesh density controls geometric freedom.
- The 200,000-ray batching prevents arrays proportional to 1 billion rays; it **does not** eliminate large mesh-memory costs or CPU time. A billion-ray request is accepted but has **not been benchmarked end-to-end**.
- Initial runs can take significantly longer at 1024×1024 vertices. The C++ optimizer may need several GB of memory; whether this is feasible depends on your Mac.
- The default ray count is still 1 million, and default display smoothing is unchanged. We intentionally did not alter optical-model behavior in a limit-only update.
- For exceptionally long renders, avoid editing backend Python files while Uvicorn `--reload` is active, because a reload can interrupt a running job.
- **Do not** enable 1024-surface and billion-ray rendering simultaneously as a first test. Validate each independently.

## Validation performed

- Python syntax checks on the API and ray tracer.
- React TSX parser syntax checks on both modified components; no full browser build in this environment.
- Pydantic accepts 1024×1024 and 1 billion rays, and rejects values beyond both limits.
- Real tracing against an existing OBJ plate at 200k and 1 million rays, using bounded batches. A 1-million-ray sample ran with ~241 MB peak RSS in this environment; that number is *not* a prediction for a larger mesh or your Mac.
- API diagnostic request -> real ray tracing -> PNGs + metrics + hash verification: passed.
- API accepted a 1-billion-ray diagnostic, and its cancellation endpoint successfully stopped the subprocess without modifying geometry. **The full 1-billion-ray completion was not tested.**

Keep the known-good backup until the Design and Inspect workflows have been tested on your Mac.
