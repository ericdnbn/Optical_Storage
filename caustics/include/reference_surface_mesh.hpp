#pragma once

#include "geometry.hpp"
#include "ot_map.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace caustics {

// The surface mesh is independent of the optimal-transport grid.
// Resolution means VERTICES per axis, consistent with -res in the reference.
struct ReferenceSurfaceMesh {
    std::size_t vertex_columns = 0;
    std::size_t vertex_rows = 0;
    double aperture_width_m = 0.0;
    double aperture_height_m = 0.0;
    std::vector<Vec3> vertices; // row major, +Z convention, flat at z=0
    std::vector<std::array<std::size_t, 3>> triangles;
};

// Generates the reference-style inset grid and triangle winding.
// Exact reference geometry when width == height and columns == rows:
// start with vertices covering [0,width]^2, then inset each side by
// width / columns. Rectangular apertures use a proportional inset per axis
// and are explicitly a physical-design extension, not a reference fixture.
ReferenceSurfaceMesh make_reference_surface_mesh(
    std::size_t vertex_columns,
    std::size_t vertex_rows,
    double aperture_width_m,
    double aperture_height_m
);

// Evaluate the reference's mapping at the SEPARATE reconstruction vertices.
// All GridMap2D coordinates live in [0,1]^2. Both maps have the direction
// density->uniform; the optional source map supports nonuniform illumination.
// Each fixed target has z=projection_distance_m in our +Z coordinates.
// Note: invert_map() currently searches every quad; a BVH is still needed
// before a practical 512-resolution production run.
std::vector<Vec3> sample_reference_target_points(
    const ReferenceSurfaceMesh& mesh,
    const GridMap2D& target_to_uniform,
    double projection_distance_m,
    const GridMap2D* source_to_uniform = nullptr
);

} // namespace caustics
