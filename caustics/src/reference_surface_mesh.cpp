#include "reference_surface_mesh.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace caustics {
namespace {

bool positive_finite(double value) {
    return std::isfinite(value) && value > 0.0;
}

} // namespace

ReferenceSurfaceMesh make_reference_surface_mesh(
    std::size_t columns,
    std::size_t rows,
    double width_m,
    double height_m
) {
    if (columns < 3 || rows < 3 ||
        !positive_finite(width_m) || !positive_finite(height_m) ||
        columns > std::numeric_limits<std::size_t>::max() / rows) {
        throw std::invalid_argument("Invalid surface mesh resolution or dimensions");
    }

    ReferenceSurfaceMesh mesh;
    mesh.vertex_columns = columns;
    mesh.vertex_rows = rows;
    mesh.aperture_width_m = width_m;
    mesh.aperture_height_m = height_m;
    mesh.vertices.reserve(columns * rows);
    mesh.triangles.reserve(2 * (columns - 1) * (rows - 1));

    // For a square N x N mesh this reproduces the reference's
    // [0,W] sampling followed by scale-and-translate with margin W/N.
    const double margin_x = width_m / static_cast<double>(columns);
    const double margin_y = height_m / static_cast<double>(rows);
    const double inner_width = width_m - 2.0 * margin_x;
    const double inner_height = height_m - 2.0 * margin_y;

    for (std::size_t y = 0; y < rows; ++y) {
        const double fy = static_cast<double>(y) / static_cast<double>(rows - 1);
        for (std::size_t x = 0; x < columns; ++x) {
            const double fx = static_cast<double>(x) / static_cast<double>(columns - 1);
            mesh.vertices.push_back({
                margin_x + fx * inner_width,
                margin_y + fy * inner_height,
                0.0
            });
        }
    }

    for (std::size_t y = 0; y + 1 < rows; ++y) {
        for (std::size_t x = 0; x + 1 < columns; ++x) {
            const std::size_t a = y * columns + x;
            const std::size_t b = a + 1;
            const std::size_t c = a + columns;
            const std::size_t d = c + 1;
            mesh.triangles.push_back({a, b, c});
            mesh.triangles.push_back({c, b, d});
        }
    }
    return mesh;
}

std::vector<Vec3> sample_reference_target_points(
    const ReferenceSurfaceMesh& mesh,
    const GridMap2D& target_to_uniform,
    double projection_distance_m,
    const GridMap2D* source_to_uniform
) {
    if (!positive_finite(mesh.aperture_width_m) ||
        !positive_finite(mesh.aperture_height_m) ||
        !positive_finite(projection_distance_m) ||
        mesh.vertices.size() != mesh.vertex_columns * mesh.vertex_rows ||
        mesh.vertex_columns < 3 || mesh.vertex_rows < 3) {
        throw std::invalid_argument("Invalid surface mesh or projection distance");
    }

    // Construct the mapped-quad BVH exactly once for this sampling batch.
    InverseMapIndex target_inverse(target_to_uniform);

    std::vector<Vec3> destinations;
    destinations.reserve(mesh.vertices.size());

    for (const Vec3& p : mesh.vertices) {
        Point2D uv{
            p.x / mesh.aperture_width_m,
            p.y / mesh.aperture_height_m
        };

        // Source density -> uniform -> target density.
        // Uniform source skips the first transport entirely.
        if (source_to_uniform != nullptr) {
            uv = evaluate_map(*source_to_uniform, uv);
        }
        Point2D mapped_uv=uv;
        // Reference apply_inverse_map() leaves an unmapped point unchanged.
        // A locally folded cell elsewhere in the mesh does not abort the job.
        (void)target_inverse.try_invert(uv,mapped_uv,true);
        destinations.push_back({
            mapped_uv.x_m * mesh.aperture_width_m,
            mapped_uv.y_m * mesh.aperture_height_m,
            projection_distance_m
        });
    }
    return destinations;
}

} // namespace caustics
