
#include "surface_normals.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace caustics {
namespace {

void check_indices(double n1, double n2) {
    if (!(n1 > 0.0) || !(n2 > 0.0) ||
        !std::isfinite(n1) || !std::isfinite(n2)) {
        throw std::invalid_argument(
            "Refractive indices must be positive and finite"
        );
    }
}

} // namespace

Vec3 inverse_refract_normal(
    const Vec3& incident,
    const Vec3& outgoing,
    double n_incident,
    double n_transmitted
) {
    check_indices(n_incident, n_transmitted);

    const Vec3 i = normalized(incident);
    const Vec3 t = normalized(outgoing);

    // Continuity of the tangential component of the wave vector:
    // n_incident * i_parallel = n_transmitted * t_parallel.
    Vec3 difference = i * n_incident - t * n_transmitted;

    if (!(norm(difference) > 1e-12)) {
        throw std::domain_error(
            "Inverse Snell normal is undetermined for these rays"
        );
    }

    Vec3 n = normalized(difference);

    if (dot(i, n) < 0.0) {
        n = n * -1.0;
    }

    // The required rays must lie on their respective sides of the
    // refracting surface, and actual Snell refraction must recover t.
    if (!(dot(i, n) > 0.0) || dot(t, n) < -1e-12) {
        throw std::domain_error(
            "Desired outgoing ray cannot be produced by forward refraction"
        );
    }

    Vec3 predicted{};

    if (!refract(
            i,
            n,
            n_incident,
            n_transmitted,
            predicted
        )) {
        throw std::domain_error(
            "Desired outgoing ray would require total internal reflection"
        );
    }

    if (norm(predicted - t) > 1e-9) {
        throw std::domain_error(
            "Inverse Snell solution does not reproduce the desired ray"
        );
    }

    return n;
}

SurfaceNormalField compute_surface_normals(
    const TransportMap& transport,
    const SurfaceNormalOptions& options
) {
    if (!(options.projection_distance_m > 0.0) ||
        !std::isfinite(options.projection_distance_m)) {
        throw std::invalid_argument(
            "Projection distance must be positive and finite"
        );
    }

    check_indices(options.n_glass, options.n_air);

    if (!(options.n_glass > options.n_air)) {
        throw std::invalid_argument(
            "Expected glass-to-air refraction (n_glass > n_air)"
        );
    }

    const Vec3 incident = normalized(
        options.incident_direction
    );

    if (!(incident.z > 0.0)) {
        throw std::invalid_argument(
            "Incident rays must travel toward the +z exit surface"
        );
    }

    const auto w = transport.source_width;
    const auto h = transport.source_height;

    const auto limit =
        std::numeric_limits<std::size_t>::max();

    if (w == 0 || h == 0 ||
        w == limit || h == limit ||
        (w + 1) > limit / (h + 1)) {
        throw std::invalid_argument(
            "Invalid transport mesh dimensions"
        );
    }

    const std::size_t count = (w + 1) * (h + 1);

    if (transport.source_vertices.size() != count ||
        transport.mapped_vertices.size() != count) {
        throw std::invalid_argument(
            "Transport vertex arrays have wrong sizes"
        );
    }

    SurfaceNormalField result;

    result.width = w;
    result.height = h;

    result.normals.reserve(count);
    result.outgoing_directions.reserve(count);

    for (std::size_t k = 0; k < count; ++k) {
        const auto& src = transport.source_vertices[k];
        const auto& dst = transport.mapped_vertices[k];

        if (!std::isfinite(src.x_m) ||
            !std::isfinite(src.y_m) ||
            !std::isfinite(dst.x_m) ||
            !std::isfinite(dst.y_m)) {
            throw std::invalid_argument(
                "Transport contains non-finite vertices"
            );
        }

        // Surface vertex:
        // (src.x_m, src.y_m, 0)
        //
        // Screen target:
        // (dst.x_m, dst.y_m, projection_distance_m)

        const Vec3 desired = normalized({
            dst.x_m - src.x_m,
            dst.y_m - src.y_m,
            options.projection_distance_m
        });

        try {
            result.normals.push_back(
                inverse_refract_normal(
                    incident,
                    desired,
                    options.n_glass,
                    options.n_air
                )
            );
        } catch (const std::domain_error& e) {
            throw std::domain_error(
                "Invalid refraction at transport vertex " +
                std::to_string(k) + ": " + e.what()
            );
        }

        result.outgoing_directions.push_back(desired);
    }

    return result;
}

} // namespace caustics
