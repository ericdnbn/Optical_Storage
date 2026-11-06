# Rune Studio — Remaining optical development roadmap

## Update 3 — Surface Variants (this patch)
- Show original and ALL archived/latest refinement meshes in a dropdown, numbered chronologically with timestamps, regardless of numerical acceptance.
- Explicitly show which glass variant is visible; preserve and expose past experiments.
- Direct original-vs-candidate image comparisons; on-demand 10M / 0px candidate projection.
- Set and persist preferred surface without overwriting source geometry.

## Update 4 — Higher-Fidelity Rendering, Optical Evaluation and Resolution
1. **Feature-aware optical quality:** Desired-edge matching, false/spurious edge penalties, edge thickness/continuity, line/text legibility proxies, user-selected importance regions. Calibrate against visible results, not just globally improved edge correlation.
2. **Training and evaluation alignment:** Report image-space train-vs-held-out discrepancies and improve physically meaningful losses. Do not confuse a repeated numerical score improvement with human readability.
3. **Flux-conserving resampling:** Keep a high-resolution master optical target; integrate target energy onto chosen training and detector pixel grids, with physically correct dimensions.
4. **Higher training detector resolutions:** Optional 512x512 rendering-guided optimization with benchmarked ray/face integration and resource management; preserve the 256x256 tested path.
5. **Projected-face integration:** Investigate deterministic differentiable triangle/flux integration instead of arbitrary sparse point splats, with independent ray-trace validation.
6. **Physically meaningful projection options:** Solar angular extent, spectrum, silica dispersion and eventual diffraction/source finite-size modeling, explicitly distinct from postprocessing Gaussian smoothing.
7. **Rectangular OT and detector grids, variable physical glass and screen size:** New project configuration separate from this release. Test sampling coordinate/aspect alignment and optimize for fine detail.
8. **Refinement continuation and checkpoints:** Allow refinement starting from a chosen archived candidate with its own provenance, rather than always the original OT/Ceres surface. Enable iteration-limit extension where gradients still improve.

## Later product / project management improvements
- Named refinement experiments; project browser; searchable runs and variants; configurable storage retention; export/backup of complete project folders.
- Keep original image, saved target revisions, every optimized geometry and each derived refinement/projection linked by stable IDs and provenance.

## After Update 4
Review a measured benchmark suite covering fine block lettering, line drawings, dense engraving and photos; prioritize remaining improvements based on confirmed sharpness, physical constraints, compute/memory, and human inspection.
