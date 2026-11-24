#include "mesh_export.hpp"
#include "ot_grid_solver.hpp"
#include "reference_surface_mesh.hpp"
#include "surface_optimization.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace caustics;
namespace fs = std::filesystem;

int main(int argc, char** argv) {
    try {
        if (argc != 3 && argc != 5 && argc != 6 && argc != 8) {
            throw std::invalid_argument(
                "Usage: optimize_image density.txt output_directory [columns rows [distance_m [width_mm height_mm]]]");
        }
        const fs::path input = argv[1], out = argv[2];
        const std::size_t columns = argc >= 5 ? std::stoul(argv[3]) : 128;
        const std::size_t rows = argc >= 5 ? std::stoul(argv[4]) : 176;
        if (columns < 3 || rows < 3 || columns > 1024 || rows > 1024)
            throw std::invalid_argument("Surface vertex dimensions must be 3..1024");

        std::ifstream file(input);
        std::size_t n = 0;
        if (!(file >> n) || n < 16 || n > 4096)
            throw std::runtime_error("Bad density file: expected grid dimension first");
        std::vector<double> density(n*n);
        for (double& value : density) {
            if (!(file >> value) || !std::isfinite(value) || value <= 0.0)
                throw std::runtime_error("Bad density file: expected N*N positive values");
        }
        double extra;
        if (file >> extra) throw std::runtime_error("Density file contains extra samples");

        double W = 0.0635;  // legacy aperture when dimensions are omitted
        double H = 0.0889;
        // Distance from the flat entrance face (Z=0) to the screen.
        // Old command lines keep the historical default of 1.5 meters.
        double L = 1.5;
        if (argc >= 6) {
            std::size_t consumed = 0;
            L = std::stod(argv[5], &consumed);
            if (consumed != std::string(argv[5]).size() || !std::isfinite(L) ||
                L < 0.20 || L > 10.0)
                throw std::invalid_argument("distance_m must be a finite value from 0.20 to 10 meters");
        }
        if (argc == 8) {
            auto parse_size = [](const char* raw, const char* label) {
                std::size_t consumed = 0;
                const std::string arg(raw);
                const double mm = std::stod(arg, &consumed);
                if (consumed != arg.size() || !std::isfinite(mm) || mm <= 0.0 || mm > 500.0)
                    throw std::invalid_argument(std::string(label) + " must be finite in (0, 500] mm");
                return mm * 0.001;
            };
            W = parse_size(argv[6], "width_mm");
            H = parse_size(argv[7], "height_mm");
        }
        std::cout << "Projection screen distance (m): " << L << '\n';
        std::cout << "Aperture width/height (mm): " << W*1000 << " x " << H*1000 << '\n';
        constexpr double N_GLASS = 1.4585;
        fs::create_directories(out);

        TransportOptions ot;
        ot.max_iterations = 1500;
        ot.residual_threshold = 1e-7;
        ot.density_floor_fraction = 0.0; // floor already applied by Python
        const auto target = solve_to_uniform(density, n, ot);
        std::cout << "OT: " << n << 'x' << n
                  << ", residual=" << target.residual
                  << ", iterations=" << target.iterations
                  << ", converged=" << (target.converged ? "yes" : "no") << '\n';
        if (!target.converged)
            throw std::runtime_error("Target OT solve did not converge; try a smoother/brighter target");

        const auto mesh = make_reference_surface_mesh(columns, rows, W, H);
        const auto destinations = sample_reference_target_points(mesh, target.map_to_uniform, L);
        SurfaceOptimizationOptions opt;
        opt.outer_iterations = 10;
        opt.n_glass = N_GLASS;
        opt.n_air = 1.0;
        opt.reconstruction.coordinate_unit_m = W;
        opt.reconstruction.num_threads = 4;
        opt.reconstruction.max_iterations = 200;
        const auto result = optimize_surface(columns, rows, mesh.vertices, destinations, opt);
        if (result.surface.vertices.empty()) throw std::runtime_error("Empty optimized surface");
        for (const auto& pass : result.passes) {
            std::cout << "Surface pass " << pass.pass_number
                      << '/' << result.passes.size()
                      << " RMSE=" << pass.normal_rmse
                      << " Ceres iterations=" << pass.ceres_iterations
                      << " converged=" << (pass.ceres_converged ? "yes" : "no") << '\n';
        }
        const auto surface = make_surface_export(result.surface);
        const auto info = inspect_mesh(surface);
        write_obj((out / "optimized_surface.obj").string(), surface);

        MeshExportOptions plate;
        plate.total_thickness_m = 0.0;        // relief determines needed thickness
        plate.minimum_remaining_thickness_m = 0.003;  // 3 mm backing
        plate.nominal_width_m = W;
        plate.nominal_height_m = H;
        const auto solid = make_solid_export(result.surface, plate);
        write_obj((out / "optimized_plate.obj").string(), solid);
        write_binary_stl((out / "optimized_plate.stl").string(), solid);
        const auto stats = inspect_mesh(solid);
        std::cout << "Surface relief (mm): "
                  << 1000.0 * (info.max_m.z - info.min_m.z) << '\n';
        std::cout << "Solid thickness (mm): "
                  << 1000.0 * (stats.max_m.z - stats.min_m.z) << '\n';
        std::cout << "Min glass thickness (mm): "
                  << 1000.0 * stats.minimum_thickness_m << '\n';
        std::cout << "Saved OBJ and STL to " << out << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "optimize_image error: " << e.what() << '\n';
        return 1;
    }
}
