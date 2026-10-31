#pragma once

#include "surface_normals.hpp"
#include "transport.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace caustics {

// These are residual coefficients, not squared-energy coefficients.
// Defaults match Fast Caustic Design's normal integration.
struct SurfaceReconstructionOptions {
    std::size_t max_iterations = 200;
    double normal_weight = 0.01;
    double regularization_weight = 1.0;
    double directional_weight = 5.0;
    double boundary_direction_multiplier = 10000.0;
    // Physical meters per one unit of reference geometry. For exact
    // reference scaling, set this to the NOMINAL aperture width (before
    // the reference mesh's perimeter inset). Zero infers the sampled span.
    double coordinate_unit_m = 0.0;
    int num_threads = 16;
    bool verbose = false;
};

struct ReconstructedSurface {
    // Cell counts, so vertices.size() == (width + 1) * (height + 1).
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<Vec3> vertices;  // XYZ, physical meters; Z is NOT recentered.
    std::vector<std::array<std::size_t, 3>> triangles;
    double normal_rmse = 0.0;
    std::size_t iterations = 0;
    bool converged = false;
    std::string solver_report;
};

// Build once from the ORIGINAL flat surface mesh. Reuse across all
// outer geometry-refinement passes, passing updated current XYZ vertices
// and newly calculated target normals to solve().
//
// vertex_columns and vertex_rows are VERTEX counts (not cell counts).
// This allows the reference's 512 x 512 vertex reconstruction mesh to
// be used independently of the OT grid's resolution.
class SurfaceReconstructionSolver {
public:
    SurfaceReconstructionSolver(
        std::size_t vertex_columns,
        std::size_t vertex_rows,
        const std::vector<Vec3>& original_vertices,
        const SurfaceReconstructionOptions& options = {}
    );

    ~SurfaceReconstructionSolver();
    SurfaceReconstructionSolver(SurfaceReconstructionSolver&&) noexcept;
    SurfaceReconstructionSolver& operator=(SurfaceReconstructionSolver&&) noexcept;
    SurfaceReconstructionSolver(const SurfaceReconstructionSolver&) = delete;
    SurfaceReconstructionSolver& operator=(const SurfaceReconstructionSolver&) = delete;

    ReconstructedSurface solve(
        const std::vector<Vec3>& current_vertices,
        const std::vector<Vec3>& desired_normals
    ) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Compatibility entry point used by Test 41: a single normal-integration
// solve starting from the original flat transport-source mesh. It does NOT
// perform the reference's ten outer geometry-refinement passes.
ReconstructedSurface reconstruct_surface(
    const TransportMap& transport,
    const SurfaceNormalField& desired_normals,
    const SurfaceReconstructionOptions& options = {}
);

} // namespace caustics
