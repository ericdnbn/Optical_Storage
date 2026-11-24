#include "mesh_export.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs=std::filesystem;
using namespace caustics;

void demand(bool yes,const std::string& msg) {
    if(!yes) throw std::runtime_error("TEST 46: "+msg);
}
void close_to(double a,double b,double tol,const std::string& msg) {
    demand(std::isfinite(a) && std::abs(a-b)<=tol,msg+": got "+std::to_string(a));
}
ReconstructedSurface flat_grid(std::size_t c,std::size_t r,
                               double width,double height,
                               double inset_x=0.0,double inset_y=0.0) {
    ReconstructedSurface s;
    s.width=c-1;s.height=r-1;
    for(std::size_t y=0;y<r;++y) for(std::size_t x=0;x<c;++x) {
        const double px=inset_x+(width-2*inset_x)*double(x)/double(c-1);
        const double py=inset_y+(height-2*inset_y)*double(y)/double(r-1);
        s.vertices.push_back({px,py,0.0});
    }
    for(std::size_t y=0;y<r-1;++y) for(std::size_t x=0;x<c-1;++x) {
        const auto a=y*c+x,b=a+1,d=a+c,e=d+1;
        s.triangles.push_back({a,b,d});
        s.triangles.push_back({d,b,e});
    }
    return s;
}
std::uint32_t le32(std::istream& in) {
    unsigned char b[4]{};
    in.read(reinterpret_cast<char*>(b),4);
    if(!in) throw std::runtime_error("Short binary STL file");
    return std::uint32_t(b[0])|(std::uint32_t(b[1])<<8)|
        (std::uint32_t(b[2])<<16)|(std::uint32_t(b[3])<<24);
}
float f32_le(std::istream& in) {
    const auto bits=le32(in);
    float value=0;
    static_assert(sizeof(bits)==sizeof(value),"STL float size mismatch");
    std::memcpy(&value,&bits,4);
    return value;
}
void test_flat(const fs::path& out) {
    constexpr double W=.0635,H=.0889,T=.003;
    auto s=flat_grid(5,7,W,H);
    const auto surface=make_surface_export(s);
    const auto open=inspect_mesh(surface);
    demand(!open.watertight && open.boundary_edges==2*(5+7)-4,
           "Surface-only output should be open with correct boundary");
    MeshExportOptions fixed;
    fixed.total_thickness_m=T; // Requested thickness honored when sufficient.
    auto solid=make_solid_export(s,fixed);
    auto d=inspect_mesh(solid);
    demand(d.watertight,"Flat plate is not watertight");
    demand(d.inconsistent_winding_edges==0 && d.nonmanifold_edges==0,
           "Flat plate is not an oriented two-manifold");
    close_to(d.max_m.x-d.min_m.x,W,1e-12,"Flat width");
    close_to(d.max_m.y-d.min_m.y,H,1e-12,"Flat height");
    close_to(d.max_m.z-d.min_m.z,T,1e-12,"Flat thickness");
    close_to(d.minimum_thickness_m,T,1e-12,"Flat minimum thickness");
    close_to(d.signed_volume_m3,W*H*T,1e-12,"Flat volume");
    write_obj((out/"flat.obj").string(),solid);
    write_binary_stl((out/"flat.stl").string(),solid);
    std::cout<<"PASS 46.1 flat plate geometry, volume, watertight and winding\n";
    // Verify the actual serialization, not merely its in-memory representation.
    std::ifstream obj(out/"flat.obj");
    std::string line;
    demand(bool(std::getline(obj,line)) && line.find("units: mm")!=std::string::npos,
           "OBJ lacks unit marker");
    std::size_t vertex_lines=0,face_lines=0;
    double minx=1e30,maxx=-1e30;
    while(std::getline(obj,line)) {
        if(line.rfind("v ",0)==0) {
            ++vertex_lines;
            const double x=std::stod(line.substr(2));
            minx=std::min(minx,x);maxx=std::max(maxx,x);
        }
        if(line.rfind("f ",0)==0) ++face_lines;
    }
    demand(vertex_lines==solid.vertices_m.size() && face_lines==solid.triangles.size(),
           "OBJ counts do not match mesh");
    close_to(maxx-minx,63.5,1e-8,"OBJ mm-scale dimensions");
    std::ifstream stl(out/"flat.stl",std::ios::binary);
    char header[80]{};stl.read(header,80);
    demand(stl && std::string(header,80).find("UNITS: mm")!=std::string::npos,
           "STL lacks unit marker");
    const auto facets=le32(stl);
    demand(facets==solid.triangles.size(),"Binary STL facet count wrong");
    demand(fs::file_size(out/"flat.stl")==84+50*facets,
           "Binary STL file size wrong");
    std::array<double,3> lo{{1e30,1e30,1e30}},hi{{-1e30,-1e30,-1e30}};
    for(std::size_t t=0;t<facets;++t) {
        for(int k=0;k<3;++k) (void)f32_le(stl); // outward normal
        for(int v=0;v<3;++v) for(int k=0;k<3;++k) {
            const double x=f32_le(stl);
            lo[k]=std::min(lo[k],x);hi[k]=std::max(hi[k],x);
        }
        char attributes[2];stl.read(attributes,2);
    }
    close_to(hi[0]-lo[0],63.5,1e-4,"STL mm width");
    close_to(hi[1]-lo[1],88.9,1e-4,"STL mm height");
    close_to(hi[2]-lo[2],3.0,1e-4,"STL mm thickness");
    std::cout<<"PASS 46.2 OBJ and binary STL serialization and dimensions\n";
}
void test_relief_and_inset(const fs::path& out) {
    constexpr double W=.0635,H=.0889,T=.003;
    // This resembles a reference-style inset optical mesh, without assuming
    // that its usable optical aperture spans the full external plate.
    auto s=flat_grid(7,9,W,H,W/7.0,H/9.0);
    for(auto& p:s.vertices) {
        const double u=p.x/W,v=p.y/H;
        p.z=0.0010*std::sin(3.141592653589793*u)*
              std::sin(3.141592653589793*v);
    }
    MeshExportOptions opt;
    opt.nominal_width_m=W;opt.nominal_height_m=H;
    opt.total_thickness_m=T;opt.minimum_remaining_thickness_m=.0005;
    auto solid=make_solid_export(s,opt);
    auto d=inspect_mesh(solid);
    demand(d.watertight && d.signed_volume_m3>0,"Inset solid with collar not watertight");
    close_to(d.max_m.x-d.min_m.x,W,1e-12,"Nominal footprint width");
    close_to(d.max_m.y-d.min_m.y,H,1e-12,"Nominal footprint height");
    close_to(d.max_m.z,T,1e-12,"Plate maximum thickness");
    const auto mm=std::minmax_element(s.vertices.begin(),s.vertices.end(),
          [](const Vec3& a,const Vec3& b){return a.z<b.z;});
    close_to(d.minimum_thickness_m,T-(mm.second->z-mm.first->z),1e-12,
             "Minimum remaining material");
    // Inner optical vertices remain in the exported solid; the surrounding
    // top collar must be at the LOWEST optical Z so the relief is exposed.
    const std::size_t nc=s.vertices.size();
    const std::size_t border=2*(s.width+1)+2*(s.height+1)-4;
    demand(solid.vertices_m.size()==2*nc+2*border, "Unexpected collar vertex count");
    const double lowest_optical=solid.vertices_m.front().z - s.vertices.front().z + mm.first->z;
    for (std::size_t k=0;k<border;++k) {
        close_to(solid.vertices_m[2*nc+k].z,lowest_optical,1e-12,
                 "Perimeter collar hides the optical relief");
    }

    write_obj((out/"inset_optical_plate.obj").string(),solid);
    write_binary_stl((out/"inset_optical_plate.stl").string(),solid);
    std::cout<<"PASS 46.3 optimized relief preservation and full-size perimeter collar\n";
    // A relief greater than a preferred 3 mm should EXPAND the solid,
    // never reject it or artificially compress the optical geometry.
    s.vertices[0].z=-.0028;
    const auto expanded=make_solid_export(s,opt);
    const auto larger=inspect_mesh(expanded);
    const auto mm2=std::minmax_element(s.vertices.begin(),s.vertices.end(),
          [](const Vec3& a,const Vec3& b){return a.z<b.z;});
    const double relief=mm2.second->z-mm2.first->z;
    close_to(larger.max_m.z,relief+opt.minimum_remaining_thickness_m,1e-12,
             "Automatic expansion beyond preferred 3 mm thickness");
    close_to(larger.minimum_thickness_m,opt.minimum_remaining_thickness_m,1e-12,
             "Minimum backing after automatic expansion");
    demand(larger.watertight,"Expanded plate must remain watertight");
    MeshExportOptions automatic=opt;
    automatic.total_thickness_m=0.0;
    const auto auto_solid=make_solid_export(s,automatic);
    close_to(inspect_mesh(auto_solid).max_m.z,relief+automatic.minimum_remaining_thickness_m,
             1e-12,"Auto thickness from optimized relief");
    write_obj((out/"auto_thickness_plate.obj").string(),auto_solid);
    write_binary_stl((out/"auto_thickness_plate.stl").string(),auto_solid);
    std::cout<<"PASS 46.4 auto-expand solid for optical relief; no thickness-limit rejection\n";
}
void test_invalid_geometry() {
    auto s=flat_grid(4,4,.0635,.0889);
    std::swap(s.triangles[0][1],s.triangles[0][2]);
    bool rejected=false;
    try { (void)make_surface_export(s); }
    catch(const std::invalid_argument&) {rejected=true;}
    demand(rejected,"Inverted surface triangle was accepted");
    std::cout<<"PASS 46.5 reject inverted surface triangle and bad topology\n";
}
int main(int argc,char**argv) {
    try {
        if(argc>2) throw std::invalid_argument("Usage: test_46_mesh_export [output_dir]");
        const fs::path output=argc==2?fs::path(argv[1]):fs::path("build/test_46_output");
        fs::create_directories(output);
        test_flat(output);
        test_relief_and_inset(output);
        test_invalid_geometry();
        std::cout<<"TEST 46 PASS; CAD files in "<<output.string()<<'\n';
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"TEST 46 FAIL: "<<e.what()<<'\n';return 1;
    }
}
