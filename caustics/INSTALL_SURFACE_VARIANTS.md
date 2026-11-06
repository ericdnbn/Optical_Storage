# Rune Studio — Update 3: Surface variants and refinement history

This is the **revised Update-3 patch**, superseding the earlier `rune_studio_surface_variants_update3.zip`. Install only this revised ZIP on top of Update 2. This is a *narrow* Update-3 patch against the installed Update-2 code. It does **not** change the OT/Ceres solver, the refinement optimizer, the quality score, ray-tracing physics, or the standard 10-million-ray / 0-px baseline.

## Install

From `~/Documents/Optical_Storage/caustics`:

```bash
mkdir -p .rune_update3_backup/apps/api .rune_update3_backup/apps/web/src
cp apps/api/main.py .rune_update3_backup/apps/api/
cp apps/web/src/App.tsx apps/web/src/App.css .rune_update3_backup/apps/web/src/
unzip -o ~/Downloads/rune_studio_surface_variants_update3_revised.zip -d .
python -m py_compile apps/api/main.py
python -m unittest discover -s tests -p 'test_surface_variants.py' -v
```

Restart FastAPI with the same shell/environment setup you already use. If `npm run dev` is active, Vite should reload the React UI. For a production build check, run `cd apps/web && npm run build`.

## What to verify

1. Open a **completed** optimization, go to **Inspect** and locate **SURFACE VARIANTS** above the 3D viewer.
2. Open the **Viewing surface** dropdown. It lists the original plus **every archived refinement with a complete mesh**, using stable `Refinement #001`, `#002`, etc. numbers, the date/time, and optical evaluation; newest first. Select different variants and verify the 3D viewer and STL/OBJ links follow the selection.
3. Verify a historically *unaccepted* candidate with saved mesh files is listed and selectable. Its score is descriptive, not a gate. Incomplete attempts are numbered and reported underneath the selector but cannot appear in the 3D viewer until they have a complete mesh.
4. Select a candidate and click **INSPECT PROJECTED IMAGE**. If an old validation projection exists, it appears. Otherwise use **GENERATE CANDIDATE PROJECTION · 10M RAYS** to create one. This only reruns ray tracing, not Ceres or the refinement optimizer.
5. Compare the saved target, original projection and selected candidate. The optional **LARGE CANDIDATE VIEW** isolates the candidate.
6. Click **SET AS PREFERRED**, change selection, then **VIEW PREFERRED**. Original source geometry is never overwritten.
7. Run a new refinement and verify that previous experiments remain in the archived list. A previously preferred latest experiment remains preferred *after* archival.

## API additions

- `GET /api/projects/{pid}/runs/{rid}/variants` — list current/archived variants and preferred selection.
- `GET /api/projects/{pid}/runs/{rid}/variants/{vid}/assets/{filename}` — read whitelisted candidate geometry and images without acceptance gating.
- `POST /api/projects/{pid}/runs/{rid}/preferred-variant` — select preferred variant, including `original`.
- `POST /api/projects/{pid}/runs/{rid}/variants/{vid}/render` — generate a fresh 10-million-ray, 0-px projection from saved candidate geometry.
- `GET /api/projects/{pid}/runs/{rid}/variants/{vid}/render` — read render status.

Variant IDs are `latest` or immutable archived folder IDs; filenames are strictly allowlisted. The API also assigns a chronological `refinement_number` for display. These numbers count every attempt within **one original optimization run**, including attempts that never exported geometry; they remain the same when the latest attempt is archived. Each variant uses its own timestamp from `job.json`. Archived folder names are validated to prevent path traversal. A selected variant changes **only** what is viewed and which files are exported; it never replaces the original mesh.

## Project / target / optimization / refinement hierarchy

Rune Studio already stores data under a **project** created by uploading an original image. Each project has `original.png` and metadata, many saved prepared target versions under `targets/<target-id>/`, and many independent baseline surface optimization runs under `runs/<run-id>/`. Each optimization run records the exact target version it used, keeps its original OT/Ceres geometry, has one most recent refinement in `refinement/`, and archives prior refinements in `refinement_history/<job-id>/`. Its independent ray-traced projections and validation files live with the corresponding run/refinement. The UI's Inspect dropdown lists refinements **for the currently selected baseline optimization run**, not a mixture of refinements made from different baseline geometries.

No explicit per-run cap on the number of archived refinements is imposed by this patch. Storage usage will grow, particularly if every experiment saves high-resolution meshes and multiple 10M-ray renders. The drop-down remains usable for multiple refinements, but project browser/search, custom variant naming, storage management, and optional archiving/export can be added later. Numbers and timestamps already distinguish every attempt now.

## Important behavior and limitations

- Previously rejected/stalled refinements still have a mesh if the refinement process reached the export step. Experiments terminated before export remain recorded, but cannot be rendered as 3D geometry.
- Older experiments may have a 10-million-ray *validation* projection even without a published `final_render`. The API can display that. A new 10M render uses 0 Gaussian smoothing and is stored separately under the candidate's `inspect_render/` directory.
- Projection images made by different jobs may have different random samples, exposures and render settings. Side-by-side **visual** comparison is qualitative. For quantitative claims, use paired independent ray-trace quality metrics.
- Preferred variant is a saved selection, **not** an automatic input to another optimization. Future continuation/refinement-from-a-candidate is deliberately not included in this update.
- This patch does not implement a 3D overlay panel or synchronized 3D split view. Those can be evaluated after the higher-fidelity work.
- UI uses an experimental *optical fidelity* score, not a verified human-perception metric. This remains a key Update-4 item.

## Rollback

```bash
cp .rune_update3_backup/apps/api/main.py apps/api/main.py
cp .rune_update3_backup/apps/web/src/App.tsx apps/web/src/App.tsx
cp .rune_update3_backup/apps/web/src/App.css apps/web/src/App.css
```

Stored refinement and preference files remain on disk; rollback does not delete them.
