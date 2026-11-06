# Rune Studio — Update B / Interactive 3D mesh viewer

This is a **frontend-only** increment on top of Update A. No modifications to the
FastAPI backend, optical solver, optimizer settings, ray tracer, or saved targets.

## Included files

- `apps/web/src/GlassViewer.tsx` — NEW. Three.js / OBJLoader optical mesh viewer.
- `apps/web/src/App.tsx` — changed only in the Inspect section, adds the viewer and a projection toggle.
- `apps/web/src/App.css` — additional viewer styling; existing styles are retained.

## Installation

From `~/Documents/Optical_Storage/caustics`:

```bash
cp apps/web/src/App.tsx apps/web/src/App.tsx.bak
cp apps/web/src/App.css apps/web/src/App.css.bak
unzip -o ~/Downloads/rune_studio_update_B_patch.zip -d .
cd apps/web
npm install three@0.187.0
npm install -D @types/three@0.187.0
npm run dev
```

If Vite is already running, it should hot-reload. The dependencies must be installed
only once, and `npm install` updates `package.json` and `package-lock.json` on your machine.

**No new API endpoints:** the existing `/api/projects/{pid}/runs/{rid}/assets/optimized_plate.obj`
and `optimized_surface.obj` endpoints serve the meshes via the current Vite `/api` proxy.

## Inspect workflow

1. Go to **Inspect** for any completed optimization run.
2. **Complete Plate** loads the saved watertight plate OBJ; **Optical Surface** loads the
   exposed freeform surface OBJ.
3. Left mouse: orbit. Mouse wheel: zoom. Right mouse: pan.
4. **Reset View** restores the framed oblique camera; **Front View** faces the XY surface.
5. **Shaded** and **Wireframe** switch rendering without rewriting or reloading meshes.
6. **Relief Exaggeration** appears in the *Optical Surface* mode only (1–30×), affecting
   WebGL visualization only, not the exported geometry or ray-traced image.
7. **Inspect Projected Image** reveals the existing Matplotlib comparison on demand;
   hide it again with the same button. The redesigned projection viewer is Update C.
8. Export OBJ/STL from Inspect as before.

### Notes

- The optimizer exports OBJ in **millimeters** with the optical surface in XY and
  relief along Z. The camera frames the true geometry, with an optional surface-only
  exaggerated Z display.
- Fine wireframe at 256×352 can look visually dense: that is the mesh topology,
  not an error. Use Shaded for inspection of the overall geometry.
- Three.js uses your browser's hardware-accelerated WebGL. If the viewport is blank,
  open developer tools and look for a WebGL/context error.
- Large OBJ files can take several seconds to parse on older Macs. A loading indicator
  will appear; no optical recomputation is performed.
- The 3D model is only loaded while Inspect is open, and resources are released when
  leaving Inspect, switching run or switching mesh.

## Smoke test

- **Prepare:** reopen saved project; sliders, reset, and save still work.
- **Design:** generate surface from a saved target; verify no change to job handling.
- **Inspect:** toggle Plate/Surface and Shaded/Wireframe; orbit/zoom/pan; reset.
- Check surface relief slider changes only the visualization and downloads remain original.
- Click **Inspect Projected Image** to reveal/hide the existing comparison image.
- Select a different completed run under Design, then Inspect: verify a *different*
  mesh is loaded, not a stale cached one.

## Next steps

- **Update C:** high-definition, on-demand projection viewer without Matplotlib framing.
- **Update D:** optional pipeline fidelity checks if future discrepancies persist;
  previous poor output was traced to choosing insufficient surface resolution.
