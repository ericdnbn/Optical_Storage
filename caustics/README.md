# Step 10 — Mesh export + first integrated optimization

## Install in your existing `caustics/` root

This ZIP contains `include/`, `src/`, `tests/`, `examples/`, `cmake/`, and
`install_and_test.sh`. It does not replace any of the working OT/normal/Ceres
source files. Make a Git commit of your current branch before applying.

```bash
unzip -o ~/Downloads/caustics_step10_patch.zip -d .
bash install_and_test.sh
```

`install_and_test.sh` adds one *idempotent* line to the end of the root
`CMakeLists.txt`: `include(cmake/mesh_export_targets.cmake)`, configures the
Release build, and builds/runs Test 46.

Equivalent manual installation:

```cmake
# At the end of your existing caustics/CMakeLists.txt
include(cmake/mesh_export_targets.cmake)
```

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target test_46_mesh_export optimize_vertical_line -j2
./build/test_46_mesh_export build/test_46_output
```

Run the first 20x28-vertex vertical-line image-to-surface pipeline:

```bash
./build/optimize_vertical_line build/vertical_line
```

The driver uses a 32x32 OT density grid, a 63.5 x 88.9 mm reference-style
(inset) optical mesh, a 1.5 m projection plane, fused silica index n=1.4585,
air index 1, and ten Ceres outer passes. It always writes
`optimized_surface.obj` plus `optimized_plate.obj` and `optimized_plate.stl`.
The exported solid thickness is derived automatically from the optimized
surface relief plus a configurable 0.5 mm backing allowance (a geometric
starting assumption, not a manufacturing/strength certification). There is
no enforced 3 mm maximum and no optical geometry squeezing.

## Files/API

- `include/mesh_export.hpp` — exported types, inspection and writer API
- `src/mesh_export.cpp` — implementation
- `tests/test_46_mesh_export.cpp` — test cases and serialization roundtrip checks
- `examples/optimize_vertical_line.cpp` — first integrated design run
- `cmake/mesh_export_targets.cmake` — main-target extension

`make_surface_export(surface)` preserves existing optimized coordinates and Z
gauge. `make_solid_export(surface, options)` shifts Z by one constant so the
highest exit-face point equals the automatically selected solid thickness, makes a flat
entrance face at z=0, and adds outward-wound sidewalls. **Relative surface
relief is unchanged**; it does not shrink, clip, or reoptimize the surface.

### Full card dimensions with inset optical mesh

`make_reference_surface_mesh()` deliberately insets the optical vertex mesh
from the nominal full aperture. In `MeshExportOptions`, set both
`nominal_width_m=0.0635` and `nominal_height_m=0.0889` to add an *unoptimized*
perimeter collar to the complete nominal footprint. The collar is mechanical
only; it does not increase the verified optical area. Geometrically folded
collars are rejected.

### Units

- In-memory `Vec3`, `MeshDiagnostics`: **meters**.
- OBJ and binary STL default to **millimeters**, appropriate for many CAD
  and 3D-printing workflows. Their headers label the convention.
- STL has **no standardized unit metadata**; the receiving tool must be told
  to interpret dimensions as millimeters. Use `ExportUnit::Meters` if needed.

### Automatically sized solid, not a thickness-constrained optimization

The Ceres optimizer determines the refractive-surface **shape/relief**; it does
not solve for the slab's overall uniform backing thickness. The exporter
chooses sufficient backing and translates the optical exit surface in Z
without changing its relief or shape. Set:

```cpp
MeshExportOptions plate;
plate.total_thickness_m = 0.0;         // automatic sizing
plate.minimum_remaining_thickness_m = 0.0005; // illustrative backing
plate.nominal_width_m = 0.0635;
plate.nominal_height_m = 0.0889;
```

Actual plate thickness is `max(preferred thickness, relief + backing)`. A
positive `total_thickness_m` is a **preference/minimum**, not a hard maximum.
The example always writes `optimized_plate.obj` and `optimized_plate.stl` if
the geometry is valid. It prints a notice if thickness exceeds ~1 inch
(25.4 mm), but does not fail or rescale the optical surface for that reason.

Invalid numerical geometry (nonfinite vertices, bad winding, impossible
collar) is still rejected to avoid producing malformed CAD files.

Note: thickness may affect true optical propagation through a solid; adding
uniform backing is only a geometry export operation. Neither physical
image formation nor mechanical manufacturability is yet verified.

## Validation performed here

The standalone implementation and Test 46 were compiled with g++ -std=c++17
-O2 -Wall -Wextra -Wpedantic, using the saved `ReconstructedSurface` header and
minimal stubs for unrelated optical dependencies. Five checks passed:

- Flat plate volume, dimensions, watertightness and edge winding
- Actual OBJ and binary STL file structure, counts and mm-scale extents
- Relief-preserving inset mesh plus nominal-sized perimeter collar
- Automatic solid expansion when relief exceeds a 3 mm preferred thickness
- Rejection of inverted triangles

The integrated example was syntax-checked against the saved public headers,
not linked or run here with your exact Ceres installation. The Mac project's
full native build is still the final integration check.

## Parity note

The uploaded Step 9 report is NOT a proof of final surface-geometry parity.
First-pass inverse-Snell normals match, and flat surfaces match exactly, but
high-contrast optimized surfaces have nonzero shape differences even after
removing constant Z translation. Export functionality can be validated
independently without changing the OT solver or pretending optical parity.
