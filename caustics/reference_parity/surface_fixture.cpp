#include "surface_case.hpp"
#include "reference_surface_mesh.hpp"
#include "ot_grid_solver.hpp"
#include "ot_map.hpp"
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace caustics;
using namespace surface_parity;

int main(int argc,char** argv) {
 try {
    if(argc!=4) throw std::invalid_argument("Usage: surface_fixture N flat|smooth|high_contrast path.dat");
    const auto n=static_cast<std::size_t>(std::stoul(argv[1]));
    const std::string kind=argv[2];
    if(n<4||n>64||(kind!="flat"&&kind!="smooth"&&kind!="high_contrast"))
        throw std::invalid_argument("Unsupported N or case");
    const auto mesh=make_reference_surface_mesh(n,n,1.0,1.0);
    Case c; c.n=n;c.focal_m=1.5;c.refractive_index=1.55;
    c.aperture_width_m=1.0;c.aperture_height_m=1.0;
    c.original.reserve(n*n);c.target.reserve(n*n);
    std::vector<double> rho;
    // InverseMapIndex stores a pointer to map_to_uniform. The owning
    // GridOTResult MUST outlive every inverse query.
    GridOTResult ot_result;
    std::unique_ptr<InverseMapIndex> index;
    if(kind=="high_contrast") {
        constexpr std::size_t ot_n=32;
        rho.resize(ot_n*ot_n);
        for(std::size_t y=0;y<ot_n;++y) for(std::size_t x=0;x<ot_n;++x) {
            const double u=(x+0.5)/ot_n,v=(y+0.5)/ot_n;
            const double ex=(u-0.34)/0.13,ey=(v-0.67)/0.07;
            rho[y*ot_n+x]=0.03+(ex*ex+ey*ey<1.0?3.5:0.0)
                +6.0*std::exp(-((u-0.77)*(u-0.77)/0.0028+(v-0.27)*(v-0.27)/0.006));
        }
        TransportOptions op;op.max_iterations=1500;op.residual_threshold=1e-7;
        op.density_floor_fraction=0.0;
        ot_result=solve_to_uniform(rho,ot_n,op);
        if(!ot_result.converged) throw std::runtime_error("Fixture OT solve did not converge");
        index=std::make_unique<InverseMapIndex>(ot_result.map_to_uniform,
                   MapValidationMode::ReferenceCompatible,&rho);
    }
    std::size_t misses=0,ambiguities=0;
    for(const auto& v:mesh.vertices) {
        c.original.push_back({v.x,v.y,v.z});
        double tx=v.x,ty=v.y;
        if(kind=="smooth") {
            const double u=v.x,vv=v.y;
            tx=u+0.13*u*(1-u)*std::sin(6.283185307179586*vv);
            ty=vv+0.09*vv*(1-vv)*std::cos(6.283185307179586*u);
        } else if(kind=="high_contrast") {
            Point2D query{v.x,v.y},out=query;
            std::size_t hits=0;
            if(!index->try_invert(query,out,true,&hits)) ++misses;
            if(hits>1) ++ambiguities;
            tx=out.x_m;ty=out.y_m;
        }
        c.target.push_back({tx,ty,c.focal_m});
    }
    write_case(argv[3],c);
    std::cout<<"fixture="<<kind<<" N="<<n<<" inverse_misses="<<misses
             <<" ambiguous_queries="<<ambiguities<<'\n';
    return 0;
 }catch(const std::exception& e) {std::cerr<<"fixture error: "<<e.what()<<'\n';return 1;}
}
