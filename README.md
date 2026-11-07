# Optical Storage

**Exploring long-lived information storage through engineered optical structures in glass.**

Optical Storage is an ongoing research and software project investigating whether information can be encoded into transparent materials—especially fused silica—and reconstructed using light. Instead of relying only on electronic readers or conventional printed markings, the project explores optical structures that transform incident illumination into recognizable projected images.

The repository includes earlier work on **volumetric wave-optics simulation** and its current focus: **Rune Studio**, an interactive application for designing and evaluating refractive freeform surfaces.

> **Current development focus:** [Rune Studio](caustics/) — image-to-surface optical design, simulated projection, and interactive inspection.

---

## Rune Studio

**Rune Studio** is a browser-based optical design workspace built around a C++ geometric-optics engine. It is intended to make the full design process accessible in one place: prepare an image, compute a refractive surface, inspect the geometry, and evaluate the projected result.

The application currently centers on a transparent plate with a designed freeform exit surface. Under idealized incident illumination, the surface redirects light toward a target image on a projection plane.

### Current workflow

| Workspace | What it does |
| --- | --- |
| **Prepare** | Upload an image, adjust optional preprocessing settings with a live preview, and save the prepared target. |
| **Design** | Configure optical and numerical parameters, then generate a freeform refractive surface using the C++ engine. |
| **Inspect** | Rotate and zoom the 3D surface or complete plate, inspect wireframes and exaggerated relief, and compare simulated projections with the target. |
| **Refinement and variants** | Experiment with projection-guided surface refinements, retain the original, inspect archived candidates, and choose a preferred variant. |
| **Export** | Download generated geometry as OBJ or STL for further inspection and downstream fabrication workflows. |

The design and inspection workflow also includes ray-tracing diagnostics, optional display smoothing, and comparison views. **Projection-guided refinement is experimental**: a better numerical score does not automatically imply clearer lettering or more faithful visual detail.

### Optical design pipeline

1. **Prepare the target.** Convert the input image into a density distribution suitable for optical transport.
2. **Compute the transport map.** Use a grid-based optimal-transport method to assign incoming illumination to target positions.
3. **Derive surface normals.** Apply inverse Snell's law to determine the local refractive directions.
4. **Reconstruct and optimize geometry.** Integrate the normal field with a Ceres-based mesh optimization and iterative geometry updates.
5. **Simulate the projection.** Trace refracted rays from the resulting surface and compare their detector-plane distribution with the target.
6. **Inspect, refine, and export.** Evaluate the geometry and image quality, optionally test refinement candidates, and export the selected surface.

This approach is informed by the *Fast Caustic Design* method and the *Instant Transport Maps on 2D Grids* approach. Rune Studio's implementation is organized as its own codebase and continues to be developed and evaluated independently.

### Application architecture

```text
Rune Studio (React + TypeScript + Vite)
                  |
                  | HTTP API
                  v
         Application backend
                  |
                  v
       Optical optimization engine
          (C++ / Eigen / Ceres)
                  |
                  v
       Surface mesh + ray tracing
                  |
                  v
       3D inspection and export
```

The browser interface and API are **not separate end-user applications**. The UI presents controls and visualizations; the API coordinates the numerical work; the C++ engine performs the core surface calculations.

### Run the frontend locally

From the repository root:

```bash
cd caustics/apps/web
npm install
npm run dev
```

Vite will print a local development URL. This starts the **frontend**; generating and rendering surfaces also requires the corresponding backend and native dependencies to be configured and running. See the [Rune Studio implementation directory](caustics/) for the engine, API, CMake configuration, and tests.

---

## Research scope and limitations

Rune Studio is a **research and development prototype**, not a validated manufacturing system.

The current geometric-optics simulations are primarily based on idealized illumination and numerical ray tracing. Real-world performance will also depend on effects and constraints that are not yet fully represented in the baseline model, including:

- Sunlight's finite angular extent and changing angle of incidence
- Wavelength dependence, diffraction, and other wave-optical effects
- Fresnel reflection and transmission losses
- Surface roughness, polishing quality, fabrication tolerances, and material properties
- Detector geometry, finite sampling, and image-quality metrics that correspond to legibility

A recognizable simulated projection is an important milestone, but **does not by itself demonstrate that a fabricated object will reproduce the same image**.

The current image/transport preparation uses a 512 × 512 grid, while surface-mesh and diagnostic ray-tracing settings are separately configurable. Support for more general target geometries and more physically comprehensive rendering remains ongoing work.

---

## Earlier research: volumetric wave optics

The broader **Optical Storage** project began with experiments in designing three-dimensional optical volumes rather than only freeform surfaces.

That work explores:

- Voxelized optical geometry, including configurable spherical volumes
- Scalar wave propagation using the angular spectrum method
- Phase and refractive-index-based optical parameterization
- Differentiable simulation and gradient-based optimization with PyTorch
- Target-image losses, projection diagnostics, and experiment visualization

These experiments remain part of the repository. They address different physical regimes from Rune Studio's geometric-optics surface design and may become useful for studying diffraction, spectral behavior, and finer optical structures in future work.

The long-term goal is not limited to one type of optical geometry or one fabrication technique. Both surface relief and engineered internal refractive-index structures remain relevant research directions.

---

## Repository organization

```text
Optical_Storage/
├── caustics/              # Rune Studio: current development focus
│   ├── include/           # C++ optical-engine interfaces
│   ├── src/               # Transport, refraction, optimization, rendering support
│   ├── tests/             # Numerical and integration regression tests
│   ├── apps/
│   │   ├── web/           # React / TypeScript frontend
│   │   └── api/           # Backend API
│   └── CMakeLists.txt     # Native build configuration
├── optics/                # Earlier volumetric / wave-optics research
└── README.md              # This document
```

The `caustics/` directory retains its technical name for now; **Rune Studio** is the application name presented to users.

## Technology stack

**Rune Studio:** C++, Eigen, Ceres Solver, Python, React, TypeScript, Vite, and browser-based 3D visualization.

**Earlier optical research:** Python, PyTorch, NumPy, Matplotlib, and Fourier / angular-spectrum propagation tools.

## Development priorities

- Improve projection fidelity, especially crisp writing, distinct edges, and suppression of unwanted light artifacts.
- Make refinement objectives better reflect visual quality, rather than just improving a scalar loss.
- Improve 3D material rendering and tools for examining surface geometry.
- Expand project navigation, saved variants, and reproducible comparisons.
- Increase physical fidelity of the optical simulation and assess fabrication constraints.
- Explore the relationship between geometric-optics surface designs and earlier wave-optics research.

---

## Long-term vision

The project's ultimate aim is to investigate **passive optical information preservation**: encoding patterns in durable transparent materials so that illumination can reconstruct meaningful information without depending on conventional digital storage electronics.

Fused silica is a compelling material to investigate because of its optical properties and environmental stability. The practical durability, readability, and manufacturability of any specific design must still be established experimentally.

**Status:** Active research and development. Rune Studio is the current focus; the earlier Optical Storage experiments are preserved as complementary research.
