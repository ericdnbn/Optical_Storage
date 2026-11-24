# Rune Studio — Welcome-to-Card Transition Fix

Install on top of the currently installed Phase 0.2 interface and the previous welcome-footer fix. This patch contains **only three frontend source files**. It does not touch FastAPI, saved projects, optical surfaces, or the solver.

## Changes

- Removes the standalone `Blank fused-silica card` status caption below the blank-object viewport. The viewer toolbar still identifies the object and dimensions.
- Keeps the same `WorkspaceObjectViewer` component mounted when switching from the Rune welcome emblem to a blank card, instead of mounting a new renderer and blanking the canvas.
- Creates both Three.js objects inside one scene and smoothly crossfades them in place when the selected object changes, retaining camera position and zoom.
- Displays a small `Loading object…` indicator inside the 3D viewer while switching models, and an inline loading indicator while the project API is working.
- Preserves the centered `Choose object template to begin.` instruction in the welcome viewport footer, and removes it as soon as a project is opened.

## Install

From your `caustics` directory:

```bash
cd ~/Documents/Optical_Storage/caustics
mkdir -p .rune_viewer_transition_backup
cp apps/web/src/App.tsx apps/web/src/App.css apps/web/src/WorkspaceObjectViewer.tsx \
  .rune_viewer_transition_backup/
unzip -o ~/Downloads/rune_studio_viewer_transition_fix.zip -d .
```

Check the frontend:

```bash
cd apps/web
npm run build
```

If `npm run dev` is already running, Vite normally reloads the UI automatically. You don't need to restart FastAPI.

## Check

1. Open Rune Studio with no active project. The emblem and welcome hint should be visible.
2. Choose Object Templates, create a card, and watch the existing canvas transition to the card without going blank or resetting the camera.
3. Verify the old `Blank fused-silica card` status sentence is gone below the viewer.
4. Reopen an older complete run and verify GlassViewer still loads its saved optical geometry, surface variants, and projections. The optimized-mesh viewer is unchanged by this patch.

Note: Moving between the blank-card Three.js viewer and the separate existing optimized-mesh GlassViewer still initializes a different renderer. Unifying those two viewers is a larger, later inspection/visualization task.
