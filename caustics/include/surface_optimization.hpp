#pragma once

#include "surface_reconstruction.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace caustics {

// All coordinates are physical meters, including target_points.
// Our optical convention is +Z (the reference uses -Z).
struct SurfaceOptimizationOptions {
    std::size_t outer_iterations = 10;
    double n_glass = 1.4585;
    double n_air = 1.0;
    Vec3 incident_direction = {0.0, 0.0, 1.0};
    SurfaceReconstructionOptions reconstruction = {};
};

struct SurfaceOptimizationPass {
    std::size_t pass_number = 0; // 1-based
    double removed_max_z_m = 0.0;
    double normal_rmse = 0.0;
    std::size_t ceres_iterations = 0;
    bool ceres_converged = false;
    std::string ceres_report;
};

struct SurfaceOptimizationResult {
    ReconstructedSurface surface;
    std::vector<SurfaceOptimizationPass> passes;
};

// Reconstruct the refracting surface with the reference's outer loop.
//
// original_vertices: the ORIGINAL flat, regular XYZ surface mesh,
//                    including any desired perimeter inset.
// target_points: fixed 3D destination for every vertex, same order
//                and coordinate system as original_vertices.
//                For +Z propagation and a screen at distance L,
//                set target_points[i] = {mapped_x_m, mapped_y_m, L}.
//                Do not update these targets during the iterations.
//
// Algorithm per pass:
//   (a) translate current mesh by -max(current z)
//   (b) compute normals from rays (target - current)
//   (c) warm-start the Ceres normal-integration solve
//
// A single SurfaceReconstructionSolver owns immutable original XY
// anchors, triangulation and cotangent weights for all passes.
// No final max-Z translation is performed after the last solve.
SurfaceOptimizationResult optimize_surface(
    std::size_t vertex_columns,
    std::size_t vertex_rows,
    const std::vector<Vec3>& original_vertices,
    const std::vector<Vec3>& target_points,
    const SurfaceOptimizationOptions& options = {}
);

} // namespace caustics
