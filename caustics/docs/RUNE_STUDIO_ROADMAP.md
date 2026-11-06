# Rune Studio — working technical roadmap

Current priority: controlled improvements to rendering and optical resolution without changing the known-good refractive caustics pipeline all at once.

## Completed in the high-resolution / high-ray-count patch

- Design permits **16–1,024** columns and rows (independently); the C++ optimizer already accepted 3–1,024 per axis.
- Design and Inspect diagnostic rendering permit **10,000–1,000,000,000** rays.
- The forward ray tracer streams rays in **200,000-ray batches** by default, accumulating the same two detector histograms rather than storing all rays at once.
- Diagnostics expose progress and cancellation. Ray-render timeouts scale with requested count, up to a safety cutoff of 24 hours.
- No changes to the 512×512 prepared target/OT grid, physical plate dimensions, screen size, Snell model, or smoothing defaults.

## Planned: coordinate target, transport, surface and detector resolutions

- Give the prepared target **independent pixel width and height**, mapped to the physical projection aspect ratio (currently the 63.5×88.9 mm baseball-card format).
- Support **rectangular OT grids**. Current target-density format is one N followed by N×N values; the OT solver and map coordinate handling currently assume square logical grids, so a non-square density file is **not** a UI-only change.
- Allow detector pixel width and height and the physical detector dimensions to be specified separately. Compare detail in millimeters or line-pairs/mm rather than only generic pixels.
- Expose OT grid resolution (presently 512×512) independently from the prepared target and surface mesh resolution. Run controlled experiments to determine which stage limits image sharpness.
- Keep source composition/cropping and target-coordinate orientation reproducible across all grid sizes.

## Planned: arbitrary physical object and detector geometry

- Extend from the current **63.5×88.9 mm fused-silica plate** to squares and rectangular plates of user-specified dimensions.
- Propagate aperture dimensions consistently through `prepare_target.py`, the C++ geometry builder, surface export, and forward ray tracer. They are currently constants in `examples/optimize_image.cpp`.
- Provide separate physical screen size/aspect ratio, distance and positioning controls.
- Add validation for thickness, slope, geometry self-intersection, manufacturability and available computation resources.

## Planned: physical and numerical fidelity

- Default rendered projection to **zero display Gaussian smoothing**, with any optional denoising clearly labeled as numerical visualization (separate targeted update).
- Evaluate stratified / quasi-Monte Carlo ray sampling against random sampling, and pixel-energy accumulation methods. Do not assume more rays automatically improve geometric resolution.
- Benchmark ray tracing and solver scaling at increased mesh and OT resolution, and calibrate the physically achievable feature size.
- Eventually account for non-parallel sunlight, spectral dispersion, diffraction and realistic source blur, and consider optimizing surfaces against those effects.
- Explore rendering-guided refinement of surface vertices to improve edge and fine-detail fidelity after OT-based reconstruction.

## UI backlog

- Refine Inspect with more realistic glass materials, lighting, surface height/normal coloration and display modes; preserve accurate, nonexaggerated export geometry.
- Improve the placement of the Inspect Projected Image action and offer an optional overlay / split-screen presentation with the 3D viewer.
- Provide navigable projects, persistent accounts and cloud storage when the local MVP is stable.
- Keep OCR/text editor functionality available in code but hidden from the normal Prepare workflow.

All these are **future improvements**, not implemented by this patch. Keep them in separate, individually tested updates.
