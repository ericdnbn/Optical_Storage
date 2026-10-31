#include "mesh_export.hpp"
#include "ot_grid_solver.hpp"
#include "reference_surface_mesh.hpp"
#include "surface_optimization.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace caustics;

// First integrated image-to-surface experiment: a smooth bright vertical
// line against a low-intensity, nonzero background. It exercises the actual
// OT -> inverse lookup -> inverse Snell -> 10-pass Ceres -> CAD workflow.
// This is NOT forward optical verification of the projected line.
int main(int argc,char**argv) {
    try {
        if(argc>2) throw std::invalid_argument("Usage: optimize_vertical_line [output_directory]");
        const std::filesystem::path out=argc==2?argv[1]:"build/vertical_line";
        std::filesystem::create_directories(out);
        constexpr std::size_t ot_n = 512;
        constexpr std::size_t columns = 256, rows = 176;
        constexpr double W=0.0635,H=0.0889, L=1.5;
        std::vector<double> density(ot_n*ot_n);
        for(std::size_t y=0;y<ot_n;++y) for(std::size_t x=0;x<ot_n;++x) {
            const double u=(double(x)+0.5)/ot_n;
            const double delta=(u-0.5)/0.045;
            density[y*ot_n+x]=0.06+std::exp(-0.5*delta*delta);
        }
        TransportOptions ot;
        ot.max_iterations=1500;
        ot.residual_threshold=1e-7;
        ot.density_floor_fraction=0.0;
        const auto target=solve_to_uniform(density,ot_n,ot);
        if(!target.converged) throw std::runtime_error("Target OT solve did not converge");
        auto mesh=make_reference_surface_mesh(columns,rows,W,H);
        auto destinations=sample_reference_target_points(mesh,target.map_to_uniform,L);
        SurfaceOptimizationOptions opt;
        opt.outer_iterations=10;
        opt.n_glass=1.4585;
        opt.n_air=1.0;
        opt.reconstruction.coordinate_unit_m=W;
        opt.reconstruction.num_threads=4;
        opt.reconstruction.max_iterations=200;
        const auto optimized=optimize_surface(columns,rows,mesh.vertices,destinations,opt);
        for (const auto& pass : optimized.passes) {
            std::cout << "Surface pass " << pass.pass_number
                    << "/" << optimized.passes.size()
                    << ": normal RMSE=" << pass.normal_rmse
                    << ", Ceres iterations=" << pass.ceres_iterations
                    << ", converged="
                    << (pass.ceres_converged ? "yes" : "no")
                    << '\n';
        }
        if(optimized.surface.vertices.empty()) throw std::runtime_error("Empty optimized surface");
        const auto surface=make_surface_export(optimized.surface);
        write_obj((out/"optimized_surface.obj").string(),surface);
        const auto surface_info=inspect_mesh(surface);
        std::cout<<"OT residual="<<target.residual
                 <<" iterations="<<target.iterations<<'\n';
        std::cout<<"Surface Z range / required relief = "
                 <<(surface_info.max_m.z-surface_info.min_m.z)*1000<<" mm\n";
        std::cout<<"Saved optimized_surface.obj\n";
        MeshExportOptions plate;
        // The optimized relief determines the necessary plate thickness.
        // A 0 m preference means 'choose automatically'; it is not a cap.
        plate.total_thickness_m=0.0;
        plate.minimum_remaining_thickness_m = .003;
        plate.nominal_width_m=W;plate.nominal_height_m=H;
        const auto solid=make_solid_export(optimized.surface,plate);
        write_obj((out/"optimized_plate.obj").string(),solid);
        write_binary_stl((out/"optimized_plate.stl").string(),solid);
        const auto stats=inspect_mesh(solid);
        const double thickness_m=stats.max_m.z-stats.min_m.z;
        std::cout<<"Automatically selected plate thickness = "
                 <<thickness_m*1000<<" mm ("<<thickness_m/0.0254<<" inches)\n";
        std::cout<<"Minimum glass thickness = "
                 <<stats.minimum_thickness_m*1000<<" mm\n";
        if (thickness_m>0.0254) {
            std::cout<<"NOTE: The required plate is thicker than the preferred ~1 inch, "
                     <<"but geometry was exported without rescaling or rejecting the result.\n";
        }
        std::cout<<"Exported optimized_plate.obj and optimized_plate.stl\n";
        std::cout<<"A forward ray-tracing image comparison is still required.\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"Optimization/export error: "<<e.what()<<'\n';
        return 1;
    }
}
