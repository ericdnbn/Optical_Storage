
#include "transport.hpp"

#include "ot_grid_solver.hpp"
#include "ot_map.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace caustics {
namespace {

std::vector<double> normalized_density(const IrradianceGrid& grid) {
    // Pixel areas cancel because pixels are uniform within each grid.
    // The returned density has mean 1 on the normalized unit square.
    const double max_value = *std::max_element(
        grid.values.begin(), grid.values.end()
    );
    if (!(max_value > 0.0)) {
        throw std::invalid_argument("Irradiance grid has zero total power");
    }

    const std::size_t count = grid.values.size();
    std::vector<double> density(count);
    double scaled_sum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        density[i] = grid.values[i] / max_value;
        scaled_sum += density[i];
    }

    // Keep the density unchanged except for normalization. The OT solver
    // itself applies density_floor_fraction exactly once, when requested.
    const double total = scaled_sum;

    if (!(total > 0.0) || !std::isfinite(total)) {
        throw std::invalid_argument("Invalid normalized irradiance density");
    }

    const double scale = static_cast<double>(count) / total;
    for (double& value : density) {
        value *= scale;
    }
    return density;
}

bool is_uniform(const std::vector<double>& density) {
    for (double value : density) {
        if (std::abs(value - 1.0) > 1e-12) {
            return false;
        }
    }
    return true;
}

Point2D physical_point(
    double u,
    double v,
    const IrradianceGrid& grid
) {
    return {
        (u - 0.5) * grid.physical_width_m,
        (v - 0.5) * grid.physical_height_m
    };
}

Point2D composed_destination(
    Point2D source_uv,
    const std::optional<GridOTResult>& source_map,
    const InverseMapIndex* target_inverse
) {
    // Source -> uniform -> target, all on the unit square.
    const Point2D uniform_uv = source_map
        ? evaluate_map(source_map->map_to_uniform, source_uv)
        : source_uv;
    if (!target_inverse) return uniform_uv;
    // Reference apply_inverse_map() keeps the input point when no inverse
    // solution is found. It also clamps inverse queries to [0,1]^2.
    Point2D mapped_uv;
    return target_inverse->try_invert(uniform_uv,mapped_uv,true)
        ? mapped_uv : uniform_uv;
}

}  // namespace

void IrradianceGrid::validate() const {
    if (width == 0 || height == 0 ||
        width > std::numeric_limits<std::size_t>::max() / height ||
        values.size() != width * height) {
        throw std::invalid_argument("Invalid irradiance grid dimensions");
    }
    if (!(physical_width_m > 0.0) || !(physical_height_m > 0.0) ||
        !std::isfinite(physical_width_m) ||
        !std::isfinite(physical_height_m)) {
        throw std::invalid_argument(
            "Physical dimensions must be positive and finite"
        );
    }
    for (double value : values) {
        if (!std::isfinite(value) || value < 0.0) {
            throw std::invalid_argument(
                "Irradiance samples must be finite and nonnegative"
            );
        }
    }
}

TransportMap compute_transport(
    const IrradianceGrid& source,
    const IrradianceGrid& target,
    const TransportOptions& options
) {
    source.validate();
    target.validate();

    if (options.max_iterations == 0 ||
        !(options.residual_threshold > 0.0) ||
        !std::isfinite(options.residual_threshold) ||
        !(options.max_density_ratio > 1.0) ||
        !std::isfinite(options.max_density_ratio) ||
        options.density_floor_fraction < 0.0 ||
        !std::isfinite(options.density_floor_fraction)) {
        throw std::invalid_argument("Invalid transport options");
    }
    if (source.width != source.height ||
        target.width != target.height ||
        source.width != target.width || source.width < 2) {
        throw std::invalid_argument(
            "Initial OTMap adapter requires same-resolution square grids (N >= 2)"
        );
    }

    const std::size_t n = source.width;
    const auto source_density = normalized_density(source);
    const auto target_density = normalized_density(target);

    std::optional<GridOTResult> source_result;
    std::optional<GridOTResult> target_result;

    if (!is_uniform(source_density)) {
        source_result = solve_to_uniform(source_density, n, options);
        if (!source_result->converged) {
            throw std::runtime_error("Source OTMap solve did not converge");
        }
    }
    if (!is_uniform(target_density)) {
        target_result = solve_to_uniform(target_density, n, options);
        if (!target_result->converged) {
            throw std::runtime_error("Target OTMap solve did not converge");
        }
    }

    // One BVH for the entire composition, rather than an O(N^2)-sized
    // spatial index rebuilt for each of the (N+1)^2 output vertices.
    std::optional<InverseMapIndex> target_inverse;
    if (target_result) {
        target_inverse.emplace(target_result->map_to_uniform,
                               MapValidationMode::ReferenceCompatible,
                               &target_density);
    }

    TransportMap result;
    result.source_width = source.width;
    result.source_height = source.height;
    if (source_result) {
        result.source_solver = {
            source_result->iterations,
            source_result->residual,
            source_result->converged
        };
    } else {
        result.source_solver = {0, 0.0, true};
    }
    if (target_result) {
        result.target_solver = {
            target_result->iterations,
            target_result->residual,
            target_result->converged
        };
    } else {
        result.target_solver = {0, 0.0, true};
    }

    const std::size_t vertex_width = n + 1;
    const std::size_t vertex_count = vertex_width * vertex_width;
    result.source_vertices.reserve(vertex_count);
    result.mapped_vertices.reserve(vertex_count);

    for (std::size_t y = 0; y <= n; ++y) {
        for (std::size_t x = 0; x <= n; ++x) {
            const Point2D uv{
                static_cast<double>(x) / static_cast<double>(n),
                static_cast<double>(y) / static_cast<double>(n)
            };
            const Point2D mapped_uv = composed_destination(
                uv, source_result,
                target_inverse ? &*target_inverse : nullptr
            );
            result.source_vertices.push_back(
                physical_point(uv.x_m, uv.y_m, source)
            );
            result.mapped_vertices.push_back(
                physical_point(mapped_uv.x_m, mapped_uv.y_m, target)
            );
        }
    }

    // Bilinear map at the center of each quad: average its four vertices.
    // This matches the piecewise-bilinear representation returned above.
    result.destinations.resize(n * n);
    for (std::size_t y = 0; y < n; ++y) {
        for (std::size_t x = 0; x < n; ++x) {
            const std::size_t k = y * vertex_width + x;
            const auto& a = result.mapped_vertices[k];
            const auto& b = result.mapped_vertices[k + 1];
            const auto& c = result.mapped_vertices[k + vertex_width];
            const auto& d = result.mapped_vertices[k + vertex_width + 1];
            result.destinations[y * n + x] = {
                0.25 * (a.x_m + b.x_m + c.x_m + d.x_m),
                0.25 * (a.y_m + b.y_m + c.y_m + d.y_m)
            };
        }
    }

    result.converged = result.source_solver.converged &&
                       result.target_solver.converged;
    return result;
}

}  // namespace caustics
