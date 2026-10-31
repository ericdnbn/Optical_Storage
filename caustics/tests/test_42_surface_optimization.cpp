#include "geometry.hpp"
#include "surface_optimization.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace caustics;

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

std::vector<Vec3> grid(std::size_t n, double width) {
    std::vector<Vec3> vertices;
    for (std::size_t y = 0; y < n; ++y) {
        for (std::size_t x = 0; x < n; ++x) {
            vertices.push_back({
                width * static_cast<double>(x) / static_cast<double>(n-1),
                width * static_cast<double>(y) / static_cast<double>(n-1), 0.0
            });
        }
    }
    return vertices;
}

void flat_ten_passes() {
    const std::size_t n = 6;
    const auto vertices = grid(n, 0.088);
    std::vector<Vec3> targets;
    for (const Vec3& p : vertices) targets.push_back({p.x,p.y,1.5});

    SurfaceOptimizationOptions options;
    options.reconstruction.coordinate_unit_m = 0.088;
    options.reconstruction.num_threads = 4;
    const auto result = optimize_surface(n,n,vertices,targets,options);

    require(result.passes.size() == 10, "Ten-pass iteration count is incorrect");
    require(result.surface.vertices.size() == n*n, "Incorrect optimized vertex count");
    for (const Vec3& p : result.surface.vertices) {
        require(std::abs(p.z) < 1e-10, "Flat screen generated a nonflat surface");
    }
    for (const auto& pass : result.passes) {
        require(pass.ceres_converged, "Flat pass did not converge");
        require(std::abs(pass.removed_max_z_m) < 1e-10, "Flat pass altered the height origin");
    }
    std::cout << "PASS 42.1 flat geometry through all 10 outer passes\n";
}

void feedback_uses_current_mesh() {
    constexpr std::size_t n = 20;
    const auto vertices = grid(n, 0.088);
    // A physically realizable small constant deflection, calculated from
    // the Snell-normal of a tilted plane. No transport solver is needed.
    const Vec3 expected_normal = normalized({-0.025,0.0,1.0});
    Vec3 outgoing;
    require(refract({0,0,1}, expected_normal, 1.4585, 1.0, outgoing),
            "Test refraction failed");
    const double shift_x = 1.5 * outgoing.x / outgoing.z;

    std::vector<Vec3> targets;
    for (const Vec3& p : vertices) targets.push_back({p.x+shift_x,p.y,1.5});

    SurfaceOptimizationOptions options;
    options.reconstruction.coordinate_unit_m = 0.088;
    options.reconstruction.num_threads = 4;
    options.outer_iterations = 1;
    const auto once = optimize_surface(n,n,vertices,targets,options);

    options.outer_iterations = 10;
    const auto ten = optimize_surface(n,n,vertices,targets,options);
    require(ten.passes.size() == 10, "Expected ten outer passes");
    for (std::size_t i = 0; i < ten.passes.size(); ++i) {
        const auto& p = ten.passes[i];
        require(p.pass_number == i+1, "Pass numbering incorrect");
        require(std::isfinite(p.normal_rmse), "Nonfinite residual diagnostic");
    }

    double max_difference = 0;
    double height_range = 0;
    double min_z = ten.surface.vertices.front().z;
    double max_z = min_z;
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        const Vec3& a = once.surface.vertices[i];
        const Vec3& b = ten.surface.vertices[i];
        max_difference = std::max(max_difference, norm(b-a));
        min_z = std::min(min_z,b.z);
        max_z = std::max(max_z,b.z);
    }
    height_range = max_z-min_z;
    std::cout << "10-pass surface height range (m): " << height_range << '\n';
    std::cout << "Max vertex difference, 1 vs 10 passes (m): " << max_difference << '\n';
    std::cout << "Second-pass max-Z translation (m): "
              << ten.passes.at(1).removed_max_z_m << '\n';

    require(height_range > 1e-9, "Surface did not develop relief");
    require(std::abs(ten.passes[1].removed_max_z_m) > 1e-12,
            "Second pass did not see updated height geometry");
    require(max_difference > 1e-12,
            "Ten-pass output is identical to one-pass output");
    std::cout << "PASS 42.2 nonflat geometry feeds into later passes\n";
}

} // namespace

int main() {
    int passed = 0;
    try { flat_ten_passes(); ++passed; }
    catch (const std::exception& e) { std::cerr << "FAIL 42.1: " << e.what() << '\n'; }
    try { feedback_uses_current_mesh(); ++passed; }
    catch (const std::exception& e) { std::cerr << "FAIL 42.2: " << e.what() << '\n'; }
    std::cout << passed << "/2 tests passed\n";
    return passed == 2 ? 0 : 1;
}
