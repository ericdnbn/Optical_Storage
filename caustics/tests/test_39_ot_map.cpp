#include "ot_map.hpp"
#include "ot_grid_solver.hpp"
#include "transport.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace caustics;

namespace {

constexpr double pi = 3.14159265358979323846;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void near(double actual, double expected, double tolerance,
          const std::string& message) {
    if (!std::isfinite(actual) ||
        std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message + ": actual=" +
            std::to_string(actual) +
            ", expected=" + std::to_string(expected));
    }
}

GridMap2D identity_map(std::size_t nx, std::size_t ny) {
    GridMap2D map;
    map.cells_x = nx;
    map.cells_y = ny;
    for (std::size_t y = 0; y <= ny; ++y) {
        for (std::size_t x = 0; x <= nx; ++x) {
            const Point2D p{
                static_cast<double>(x) / nx,
                static_cast<double>(y) / ny
            };
            map.source_vertices.push_back(p);
            map.mapped_vertices.push_back(p);
        }
    }
    return map;
}

void test_identity() {
    auto map = identity_map(3, 5);
    validate_map(map);
    for (const auto p : {
        Point2D{0.0, 0.0}, Point2D{1.0, 1.0},
        Point2D{0.37, 0.63}, Point2D{0.0, 1.0}
    }) {
        const auto q = evaluate_map(map, p);
        const auto r = invert_map(map, q);
        near(q.x_m, p.x_m, 1e-12, "Identity x");
        near(q.y_m, p.y_m, 1e-12, "Identity y");
        near(r.x_m, p.x_m, 1e-12, "Inverse x");
        near(r.y_m, p.y_m, 1e-12, "Inverse y");
    }
}

void test_affine() {
    auto map = identity_map(4, 3);
    for (auto& p : map.mapped_vertices) {
        p.x_m = 0.12 + 0.7 * p.x_m;
        p.y_m = 0.07 + 0.8 * p.y_m;
    }
    validate_map(map);
    for (int i = 0; i <= 10; ++i) {
        const Point2D p{
            static_cast<double>(i) / 10.0,
            0.91 - static_cast<double>(i) / 12.0
        };
        const auto q = evaluate_map(map, p);
        const auto r = invert_map(map, q);
        near(r.x_m, p.x_m, 1e-10, "Affine inverse x");
        near(r.y_m, p.y_m, 1e-10, "Affine inverse y");
    }
}

void test_warped_quad() {
    auto map = identity_map(1, 1);
    map.mapped_vertices[3] = {1.12, 1.07};
    validate_map(map);
    for (int i = 0; i <= 20; ++i) {
        for (int j = 0; j <= 20; ++j) {
            const Point2D p{
                static_cast<double>(i) / 20.0,
                static_cast<double>(j) / 20.0
            };
            const auto q = evaluate_map(map, p);
            const auto r = invert_map(map, q);
            near(r.x_m, p.x_m, 1e-9, "Warped inverse x");
            near(r.y_m, p.y_m, 1e-9, "Warped inverse y");
        }
    }
}

void test_rejections() {
    auto map = identity_map(2, 2);
    bool rejected = false;
    try { (void)invert_map(map, {1.4, 0.5}); }
    catch (const std::out_of_range&) { rejected = true; }
    require(rejected, "Inverse extrapolation was not rejected");

    rejected = false;
    try { (void)evaluate_map(map, {-1.0, 0.5}); }
    catch (const std::out_of_range&) { rejected = true; }
    require(rejected, "Forward extrapolation was not rejected");

    // Deliberately turn multiple cells inside out.
    map.mapped_vertices[4] = {2.0, 2.0};
    rejected = false;
    try { validate_map(map); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Folded mapping was not rejected");
}

void test_solver_roundtrip() {
    constexpr std::size_t n = 12;
    std::vector<double> rho(n * n);
    for (std::size_t y = 0; y < n; ++y) {
        for (std::size_t x = 0; x < n; ++x) {
            const double u = (x + 0.5) / n;
            const double v = (y + 0.5) / n;
            rho[y * n + x] = 1.0 +
                0.35 * std::cos(2.0 * pi * u) *
                       std::cos(2.0 * pi * v);
        }
    }
    TransportOptions opt;
    auto result = solve_to_uniform(rho, n, opt);
    require(result.converged, "OT grid solver did not converge");
    validate_map(result.map_to_uniform);

    for (int i = 1; i < 10; ++i) {
        const Point2D p{0.03 + 0.09 * i, 0.08 + 0.075 * i};
        const auto q = evaluate_map(result.map_to_uniform, p);
        const auto r = invert_map(result.map_to_uniform, q);
        near(r.x_m, p.x_m, 2e-6, "Solver inverse x");
        near(r.y_m, p.y_m, 2e-6, "Solver inverse y");
    }
}

void test_physical_coordinates() {
    constexpr std::size_t n = 8;
    IrradianceGrid source{n, n, 0.09, 0.06,
                          std::vector<double>(n * n, 1.0)};
    IrradianceGrid target{n, n, 0.30, 0.20,
                          std::vector<double>(n * n, 1.0)};

    const auto map = compute_transport(source, target);
    require(map.converged, "Uniform transport did not converge");
    near(map.destinations.front().x_m,
         -0.15 + 0.30 / (2 * n), 1e-12, "Target x (meters)");
    near(map.destinations.front().y_m,
         -0.10 + 0.20 / (2 * n), 1e-12, "Target y (meters)");
}

void test_nonuniform_composition() {
    constexpr std::size_t n = 16;
    IrradianceGrid source{n, n, 0.088, 0.063,
                          std::vector<double>(n * n)};
    IrradianceGrid target{n, n, 0.25, 0.20,
                          std::vector<double>(n * n)};

    for (std::size_t y = 0; y < n; ++y) {
        for (std::size_t x = 0; x < n; ++x) {
            const double u = (x + 0.5) / n - 0.5;
            const double v = (y + 0.5) / n - 0.5;
            source.values[y * n + x] =
                1.0 + 0.4 * std::sin(6.0 * u) * std::cos(6.0 * v);
            target.values[y * n + x] =
                0.1 + std::exp(-((u - 0.15) * (u - 0.15) +
                                  (v + 0.10) * (v + 0.10)) / 0.03);
        }
    }

    const auto map = compute_transport(source, target);
    require(map.converged, "Nonuniform transport did not converge");
    require(map.destinations.size() == n * n,
            "Incorrect destination count");
    require(map.source_solver.converged && map.target_solver.converged,
            "One of the two density solvers failed");
    for (const auto& p : map.destinations) {
        require(std::isfinite(p.x_m) && std::isfinite(p.y_m),
                "Nonfinite physical destination");
        require(std::abs(p.x_m) <= target.physical_width_m / 2.0 + 1e-9,
                "Destination outside target x bounds");
        require(std::abs(p.y_m) <= target.physical_height_m / 2.0 + 1e-9,
                "Destination outside target y bounds");
    }
}

} // namespace

int main() {
    int passed = 0;
    struct Test { const char* name; void (*run)(); };
    const Test tests[] = {
        {"39.1 identity and boundaries", test_identity},
        {"39.2 affine scaling", test_affine},
        {"39.3 nonlinear bilinear inversion", test_warped_quad},
        {"39.4 invalid maps and outside queries", test_rejections},
        {"39.5 OT grid solver integration", test_solver_roundtrip},
        {"39.6 physical coordinate conversion", test_physical_coordinates},
        {"39.7 nonuniform source/target composition", test_nonuniform_composition}
    };

    for (const auto& test : tests) {
        try {
            test.run();
            ++passed;
            std::cout << "PASS " << test.name << '\n';
        } catch (const std::exception& e) {
            std::cerr << "FAIL " << test.name << ": " << e.what() << '\n';
        }
    }
    std::cout << passed << "/7 tests passed\n";
    return passed == 7 ? 0 : 1;
}
