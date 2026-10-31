
#include "geometry.hpp"
#include "transport.hpp"
#include "surface_normals.hpp"
#include "surface_reconstruction.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace caustics;

namespace {

constexpr std::size_t N = 64;
constexpr double WIDTH = 0.088;
constexpr double HEIGHT = 0.063;
constexpr double DISTANCE = 1.5;
constexpr double N_GLASS = 1.4585;
constexpr double N_AIR = 1.0;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::size_t index(std::size_t x, std::size_t y) {
    return y * (N + 1) + x;
}

// Build an analytical transport map.
//
// Every source point is displaced by the same amount,
// corresponding to a uniform outgoing ray direction.
TransportMap make_transport(
    double shift_x,
    double shift_y
) {
    TransportMap map;

    map.source_width = N;
    map.source_height = N;

    for (std::size_t y = 0; y <= N; ++y) {
        for (std::size_t x = 0; x <= N; ++x) {
            double px =
                (static_cast<double>(x) / N - 0.5)
                * WIDTH;

            double py =
                (static_cast<double>(y) / N - 0.5)
                * HEIGHT;

            map.source_vertices.push_back({px, py});

            map.mapped_vertices.push_back({
                px + shift_x,
                py + shift_y
            });
        }
    }

    return map;
}

// Test a known planar surface z = slope_x * x.
//
// The incident direction is vertical inside the glass.
// Snell's law gives the outgoing direction.
//
// That outgoing direction defines the exact transport
// displacement needed to recover the same surface normal.
void test_plane(double expected_slope) {

    const Vec3 incident{0.0, 0.0, 1.0};

    const Vec3 expected_normal = normalized({
        -expected_slope,
        0.0,
        1.0
    });

    Vec3 outgoing;

    require(
        refract(
            incident,
            expected_normal,
            N_GLASS,
            N_AIR,
            outgoing
        ),
        "Known plane cannot refract incident ray"
    );

    require(
        outgoing.z > 0.0,
        "Outgoing direction must face screen"
    );

    // Screen displacement for this outgoing ray.
    const double shift_x =
        DISTANCE * outgoing.x / outgoing.z;

    const double shift_y =
        DISTANCE * outgoing.y / outgoing.z;

    TransportMap transport = make_transport(
        shift_x, shift_y
    );

    SurfaceNormalOptions normal_options;

    normal_options.projection_distance_m = DISTANCE;
    normal_options.n_glass = N_GLASS;
    normal_options.n_air = N_AIR;

    SurfaceNormalField desired = compute_surface_normals(
        transport,
        normal_options
    );

    // Verify inverse Snell first.
    for (const Vec3& n : desired.normals) {
        require(
            norm(n - expected_normal) < 1e-9,
            "Inverse Snell returned incorrect normal"
        );
    }

    SurfaceReconstructionOptions reconstruction_options;

    reconstruction_options.max_iterations = 200;

    ReconstructedSurface surface = reconstruct_surface(
        transport,
        desired,
        reconstruction_options
    );

    require(
        surface.vertices.size() == (N + 1)*(N + 1),
        "Incorrect vertex count"
    );

    require(
        surface.triangles.size() == 2*N*N,
        "Incorrect triangle count"
    );

    // Measure slope along the middle row.
    const Vec3& left =
        surface.vertices[index(0, N/2)];

    const Vec3& right =
        surface.vertices[index(N, N/2)];

    const double dx = right.x - left.x;

    require(dx > 0.0, "Invalid reconstructed width");

    const double measured_slope =
        (right.z - left.z) / dx;

    std::cout
        << "Expected slope: " << expected_slope << '\n'
        << "Measured slope: " << measured_slope << '\n'
        << "Normal RMSE: " << surface.normal_rmse << '\n'
        << "Iterations: " << surface.iterations << '\n'
        << "Ceres report: " << surface.solver_report
        << "\n\n";

    require(
        std::isfinite(surface.normal_rmse),
        "Nonfinite reconstruction error"
    );

    if (expected_slope == 0.0) {
        require(
            std::abs(measured_slope) < 1e-5,
            "Flat surface reconstructed with slope"
        );

        require(
            surface.normal_rmse < 1e-5,
            "Flat surface normals incorrect"
        );
    } else {
        // Initial integration acceptance criterion:
        // recover the known slope to within 20%.
        //
        // This is deliberately a meaningful check,
        // not a claim about manufacturing tolerances.
        require(
            std::abs(measured_slope - expected_slope)
                < 0.20 * std::abs(expected_slope),
            "Tilted surface slope was not recovered"
        );
    }
}

} // namespace

int main() {
    int passed = 0;

    try {
        test_plane(0.0);
        std::cout << "PASS 41.1 flat surface\n";
        ++passed;
    } catch (const std::exception& e) {
        std::cerr << "FAIL 41.1: " << e.what() << '\n';
    }

    try {
        test_plane(0.02);
        std::cout << "PASS 41.2 tilted surface\n";
        ++passed;
    } catch (const std::exception& e) {
        std::cerr << "FAIL 41.2: " << e.what() << '\n';
    }

    std::cout << passed << "/2 tests passed\n";

    return passed == 2 ? 0 : 1;
}
