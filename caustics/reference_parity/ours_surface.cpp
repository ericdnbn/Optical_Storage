#include "surface_case.hpp"
#include "surface_reconstruction.hpp"
#include "surface_optimization.hpp"
#include "surface_normals.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace caustics;
using namespace surface_parity;
using Clock=std::chrono::steady_clock;

static P unpack(Vec3 v){return {v.x,v.y,v.z};}
static std::vector<P> unpack_all(const std::vector<Vec3>& src) {
    std::vector<P> out;out.reserve(src.size());
    for(auto v:src) out.push_back(unpack(v));
    return out;
}
int main(int argc,char**argv) {
 try {
    if(argc!=3) throw std::invalid_argument("Usage: parity_our_surface fixture.dat output_dir");
    const Case c=load_case(argv[1]); const std::string dir=slash(argv[2]);
    std::vector<Vec3> original, target;
    for(std::size_t i=0;i<c.original.size();++i) {
        const auto& v=c.original[i];const auto& t=c.target[i];
        original.push_back({v.x,v.y,v.z});target.push_back({t.x,t.y,t.z});
    }
    SurfaceReconstructionOptions opt;
    opt.coordinate_unit_m=c.aperture_width_m;
    opt.num_threads=4;
    opt.max_iterations=200;
    SurfaceReconstructionSolver reconstruction(c.n,c.n,original,opt);
    std::vector<Vec3> current=original;
    std::ofstream log(dir+"times.csv");
    log<<"pass,solve_ms,total_ms,normal_rmse,ceres_iterations,converged\n";
    write_points(dir+"original.csv",unpack_all(original));
    write_points(dir+"targets.csv",unpack_all(target));
    for(unsigned pass=1;pass<=10;++pass) {
        const auto start=Clock::now();
        double maxz=-std::numeric_limits<double>::infinity();
        for(const auto& p:current) maxz=std::max(maxz,p.z);
        for(auto& p:current) p.z-=maxz;
        std::vector<Vec3> normals;normals.reserve(current.size());
        for(std::size_t i=0;i<current.size();++i) {
            const Vec3 ray=normalized(target[i]-current[i]);
            normals.push_back(inverse_refract_normal({0,0,1},ray,c.refractive_index,1.0));
        }
        write_points(dir+stage_name(pass,"normals"),unpack_all(normals));
        const auto before=Clock::now();
        auto solution=reconstruction.solve(current,normals);
        const auto after=Clock::now();
        current=std::move(solution.vertices);
        write_points(dir+stage_name(pass,"vertices"),unpack_all(current));
        const double solve_ms=std::chrono::duration<double,std::milli>(after-before).count();
        const double total_ms=std::chrono::duration<double,std::milli>(after-start).count();
        log<<pass<<','<<solve_ms<<','<<total_ms<<','<<solution.normal_rmse<<','
           <<solution.iterations<<','<<solution.converged<<'\n';
        std::cout<<"our pass "<<pass<<" solve_ms="<<solve_ms
                 <<" normal_rmse="<<solution.normal_rmse<<'\n';
    }
    // Independent check against the public ten-pass entry point, not merely
    // our diagnostic manual loop. We expect identical results up to roundoff.
    SurfaceOptimizationOptions full;
    full.outer_iterations=10;
    full.n_glass=c.refractive_index;
    full.n_air=1.0;
    full.reconstruction=opt;
    auto official=optimize_surface(c.n,c.n,original,target,full);
    write_points(dir+"public_api_final.csv",unpack_all(official.surface.vertices));
    if(official.surface.vertices.size()!=current.size())
        throw std::runtime_error("Final public API vertex count mismatch");
    double maxerr=0.0;
    for(std::size_t i=0;i<current.size();++i) {
        const auto a=current[i],b=official.surface.vertices[i];
        maxerr=std::max({maxerr,std::abs(a.x-b.x),std::abs(a.y-b.y),std::abs(a.z-b.z)});
    }
    std::cout<<"Public optimize_surface() vs diagnostic ten-pass max difference: "<<maxerr<<'\n';
    if(maxerr>1e-9) throw std::runtime_error("Diagnostic loop disagrees with optimize_surface API");
    return 0;
 }catch(const std::exception& e) {std::cerr<<"ours error: "<<e.what()<<'\n';return 1;}
}
