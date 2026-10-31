#include "surface_case.hpp"
#include "normal_integration/normal_integration.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace surface_parity;
using Clock=std::chrono::steady_clock;

static std::vector<P> convert_mesh(const Mesh& mesh) {
    std::vector<P> out;out.reserve(mesh.source_points.size());
    for(const auto& v:mesh.source_points) out.push_back({v[0],v[1],-v[2]});
    return out;
}
static std::vector<double> normalized3(std::vector<double> v) {
    const double r=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
    if(!(r>0.0)||!std::isfinite(r)) throw std::runtime_error("Degenerate ref ray");
    for(auto& t:v)t/=r;
    return v;
}
int main(int argc,char** argv) {
 try {
    if(argc!=3) throw std::invalid_argument("Usage: parity_reference_surface fixture.dat output_dir");
    const Case c=load_case(argv[1]); const std::string dir=slash(argv[2]);
    // The native reference mesh defines triangle connectivity, border membership,
    // and vertex indexing. The saved fixture supplies matching XY/Z positions.
    Mesh mesh(c.aperture_width_m,c.aperture_height_m,static_cast<int>(c.n),static_cast<int>(c.n));
    if(mesh.source_points.size()!=c.original.size()) throw std::runtime_error("Reference vertex count mismatch");
    for(std::size_t i=0;i<c.original.size();++i) {
        mesh.source_points[i]={c.original[i].x,c.original[i].y,-c.original[i].z};
    }
    normal_integration integration;
    integration.initialize_data(mesh); // before any optimization, as upstream app
    mesh.calculate_vertex_laplacians();
    write_points(dir+"original.csv",convert_mesh(mesh));
    write_points(dir+"targets.csv",c.target);
    std::ofstream log(dir+"times.csv");
    log<<"pass,solve_ms,total_ms,normal_rmse,ceres_iterations,converged\n";
    for(unsigned pass=1;pass<=10;++pass) {
        const auto start=Clock::now();
        double maxz=-std::numeric_limits<double>::infinity();
        for(const auto& p:mesh.source_points) maxz=std::max(maxz,p[2]);
        for(auto& p:mesh.source_points) p[2]-=maxz;
        std::vector<std::vector<double>> normals;
        std::vector<P> normals_for_comparison;
        normals.reserve(c.n*c.n);normals_for_comparison.reserve(c.n*c.n);
        for(std::size_t i=0;i<mesh.source_points.size();++i) {
            const auto& p=mesh.source_points[i]; const auto& t=c.target[i];
            // Match reference fresnelMapping(): reference light travels -Z.
            const auto outgoing=normalized3({t.x-p[0],t.y-p[1],-t.z-p[2]});
            auto normal=normalized3({c.refractive_index*0.0-outgoing[0],
                  c.refractive_index*0.0-outgoing[1],
                  c.refractive_index*(-1.0)-outgoing[2]});
            // Above is n*incident - outgoing (the source code convention).
            normals.push_back(normal);
            normals_for_comparison.push_back({normal[0],normal[1],-normal[2]});
        }
        write_points(dir+stage_name(pass,"normals"),normals_for_comparison);
        const auto before=Clock::now();
        integration.perform_normal_integration(mesh,normals); // original reference Ceres implementation
        const auto after=Clock::now();
        write_points(dir+stage_name(pass,"vertices"),convert_mesh(mesh));
        const auto solve_ms=std::chrono::duration<double,std::milli>(after-before).count();
        const auto total_ms=std::chrono::duration<double,std::milli>(after-start).count();
        log<<pass<<','<<solve_ms<<','<<total_ms<<",nan,-1,unknown\n";
        std::cout<<"reference pass "<<pass<<" solve_ms="<<solve_ms<<'\n';
    }
    return 0;
 }catch(const std::exception& e) {std::cerr<<"reference error: "<<e.what()<<'\n';return 1;}
}
