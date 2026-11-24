#include "ot_grid_solver.hpp"
#include "reference_surface_mesh.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Regenerate the original OT desired screen destinations, *without* Ceres.
// Independent diagnostic input: never writes to the saved project/run.
// CLI: export_ot_destinations density.txt destinations.csv columns rows distance_m width_mm height_mm
int main(int argc, char** argv) {
    try {
        if (argc != 8) throw std::invalid_argument(
            "Usage: export_ot_destinations density.txt output.csv columns rows distance_m width_mm height_mm");
        const auto columns=static_cast<std::size_t>(std::stoul(argv[3]));
        const auto rows=static_cast<std::size_t>(std::stoul(argv[4]));
        const double L=std::stod(argv[5]);
        const double W=std::stod(argv[6])*0.001;
        const double H=std::stod(argv[7])*0.001;
        if (columns<3||rows<3||columns>1024||rows>1024||
            !std::isfinite(L)||L<0.20||L>10||
            !std::isfinite(W)||!std::isfinite(H)||W<=0||H<=0)
            throw std::invalid_argument("Invalid mesh resolution/distance/aperture");
        std::ifstream input(argv[1]);
        std::size_t n=0;
        if (!(input>>n)||n<16||n>4096) throw std::runtime_error("Invalid density grid size");
        std::vector<double> density(n*n);
        for (auto& v:density) {
            if (!(input>>v)||!std::isfinite(v)||v<=0)
                throw std::runtime_error("Invalid density contents");
        }
        double extra;
        if (input>>extra) throw std::runtime_error("Density contains extra entries");
        caustics::TransportOptions options;
        options.max_iterations=1500;
        options.residual_threshold=1e-7;
        options.density_floor_fraction=0.0;
        const auto target=caustics::solve_to_uniform(density,n,options);
        if (!target.converged) throw std::runtime_error("Original target OT solution did not converge");
        const auto reference=caustics::make_reference_surface_mesh(columns,rows,W,H);
        const auto mapped=caustics::sample_reference_target_points(reference,target.map_to_uniform,L);
        if (mapped.size()!=reference.vertices.size()) throw std::runtime_error("OT destination count mismatch");
        std::ofstream output(argv[2]);
        if (!output) throw std::runtime_error("Cannot open output CSV");
        output<<std::setprecision(17);
        output<<"vertex_id,source_x_m,source_y_m,target_x_m,target_y_m,target_z_m\n";
        for (std::size_t i=0;i<mapped.size();++i) {
            const auto& p=reference.vertices[i];const auto& q=mapped[i];
            output<<i<<','<<p.x<<','<<p.y<<','<<q.x<<','<<q.y<<','<<q.z<<'\n';
        }
        std::cout<<"OT desired destinations regenerated: "<<mapped.size()
                 <<" vertices; target solver iterations "<<target.iterations
                 <<", residual "<<target.residual<<'\n';
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"export_ot_destinations failed: "<<e.what()<<'\n';
        return 1;
    }
}
