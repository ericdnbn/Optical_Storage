#include "surface_optimization.hpp"

#include "surface_normals.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace caustics {
namespace {

bool finite_vec(const Vec3& v) {
    return std::isfinite(v.x) &&
           std::isfinite(v.y) &&
           std::isfinite(v.z);
}

// Same inverse-Snell calculation as the standalone normals module,
// but with an outgoing ray recalculated from the CURRENT XYZ mesh.
std::vector<Vec3> desired_normals_for_current_mesh(
    const std::vector<Vec3>& current,
    const std::vector<Vec3>& targets,
    const Vec3& incident,
    double n_glass,
    double n_air
) {
    std::vector<Vec3> desired;
    desired.reserve(current.size());

    for (std::size_t i = 0; i < current.size(); ++i) {
        // This is the key geometry feedback missing from the
        // earlier single-pass implementation.
        const Vec3 outgoing = normalized(targets[i] - current[i]);
        if (!(outgoing.z > 0.0)) {
            throw std::invalid_argument(
                "Target must be in front of the current +Z surface"
            );
        }

        const Vec3 normal = inverse_refract_normal(
            incident, outgoing, n_glass, n_air
        );
        if (!finite_vec(normal) || !(normal.z > 0.0)) {
            throw std::runtime_error(
                "Invalid inverse-Snell normal in surface optimization"
            );
        }
        desired.push_back(normal);
    }
    return desired;
}

} // namespace

SurfaceOptimizationResult optimize_surface(
    std::size_t vertex_columns,
    std::size_t vertex_rows,
    const std::vector<Vec3>& original_vertices,
    const std::vector<Vec3>& target_points,
    const SurfaceOptimizationOptions& options
) {
    if (options.outer_iterations == 0 ||
        !std::isfinite(options.n_glass) ||
        !std::isfinite(options.n_air) ||
        !(options.n_glass > 0.0) ||
        !(options.n_air > 0.0) ||
        options.n_glass == options.n_air) {
        throw std::invalid_argument("Invalid surface optimization options");
    }

    if (vertex_columns < 2 || vertex_rows < 2 ||
        vertex_columns > std::numeric_limits<std::size_t>::max() / vertex_rows) {
        throw std::invalid_argument("Invalid surface vertex dimensions");
    }
    const std::size_t vertex_count = vertex_columns * vertex_rows;
    if (original_vertices.size() != vertex_count ||
        target_points.size() != vertex_count) {
        throw std::invalid_argument(
            "Original mesh and fixed target points must have equal vertex counts"
        );
    }

    for (std::size_t i = 0; i < vertex_count; ++i) {
        if (!finite_vec(original_vertices[i]) || !finite_vec(target_points[i])) {
            throw std::invalid_argument("Nonfinite original vertex or target point");
        }
    }

    const Vec3 incident = normalized(options.incident_direction);
    if (!(incident.z > 0.0)) {
        throw std::invalid_argument("Incident ray must propagate toward +Z");
    }

    // Build once, not once per outer pass: this freezes reference
    // cotangent weights, adjacency and directional XY anchors.
    SurfaceReconstructionSolver integration(
        vertex_columns,
        vertex_rows,
        original_vertices,
        options.reconstruction
    );

    std::vector<Vec3> current = original_vertices;

    SurfaceOptimizationResult result;
    result.passes.reserve(options.outer_iterations);

    for (std::size_t pass = 0; pass < options.outer_iterations; ++pass) {
        // The reference shifts Z *before* recomputing desired normals.
        double max_z = -std::numeric_limits<double>::infinity();
        for (const Vec3& p : current) {
            max_z = std::max(max_z, p.z);
        }
        for (Vec3& p : current) {
            p.z -= max_z;
        }

        const std::vector<Vec3> desired_normals =
            desired_normals_for_current_mesh(
                current,
                target_points,
                incident,
                options.n_glass,
                options.n_air
            );

        // A new Ceres problem is constructed internally, but it
        // starts from current XYZ rather than a fresh flat mesh.
        ReconstructedSurface surface = integration.solve(
            current,
            desired_normals
        );

        result.passes.push_back({
            pass + 1,
            max_z,
            surface.normal_rmse,
            surface.iterations,
            surface.converged,
            surface.solver_report
        });

        current = surface.vertices;
        result.surface = std::move(surface);
    }

    // Deliberately no max-Z subtraction here. The reference exports
    // the final state directly after the tenth Ceres solve.
    return result;
}

} // namespace caustics
