#include "mesh_export.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace caustics {
namespace {
using Tri = std::array<std::size_t, 3>;
using Edge = std::pair<std::size_t, std::size_t>;

bool finite(Vec3 p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}
Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
void check_surface(const ReconstructedSurface& s) {
    if (s.width < 1 || s.height < 1 ||
        s.width == std::numeric_limits<std::size_t>::max() ||
        s.height == std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("Surface must have positive cell dimensions");
    }
    const auto c=s.width+1, r=s.height+1;
    if (c > std::numeric_limits<std::size_t>::max()/r ||
        s.vertices.size()!=c*r || s.triangles.size()!=2*s.width*s.height) {
        throw std::invalid_argument("Surface grid/triangle counts are inconsistent");
    }
    for (Vec3 p:s.vertices) {
        if (!finite(p)) throw std::invalid_argument("Nonfinite surface vertex");
    }
    for (const Tri& t:s.triangles) {
        if (t[0]>=s.vertices.size() || t[1]>=s.vertices.size() ||
            t[2]>=s.vertices.size() || t[0]==t[1] || t[1]==t[2] || t[0]==t[2])
            throw std::invalid_argument("Invalid surface triangle indices");
        Vec3 a=s.vertices[t[0]],b=s.vertices[t[1]],d=s.vertices[t[2]];
        const double signed_xy=(b.x-a.x)*(d.y-a.y)-(b.y-a.y)*(d.x-a.x);
        if (!(signed_xy>0.0) || !std::isfinite(signed_xy))
            throw std::invalid_argument("Reconstructed surface folds in XY or has wrong winding");
    }
}
std::vector<std::size_t> perimeter(std::size_t c,std::size_t r) {
    std::vector<std::size_t> b;
    b.reserve(2*(c+r)-4);
    for(std::size_t x=0;x<c;++x) b.push_back(x);
    for(std::size_t y=1;y<r;++y) b.push_back(y*c+c-1);
    for(std::size_t x=c-1;x-->0;) b.push_back((r-1)*c+x);
    for(std::size_t y=r-1;y-->1;) b.push_back(y*c);
    return b;
}
Vec3 minimum(const std::vector<Vec3>& a) {
    Vec3 m=a.front();
    for(Vec3 p:a) { m.x=std::min(m.x,p.x);m.y=std::min(m.y,p.y);m.z=std::min(m.z,p.z); }
    return m;
}
Vec3 maximum(const std::vector<Vec3>& a) {
    Vec3 m=a.front();
    for(Vec3 p:a) { m.x=std::max(m.x,p.x);m.y=std::max(m.y,p.y);m.z=std::max(m.z,p.z); }
    return m;
}
void push_triangle(ExportMesh& m,std::size_t a,std::size_t b,std::size_t c) {
    m.triangles.push_back({a,b,c});
}
double unit_factor(ExportUnit u) {return u==ExportUnit::Millimeters ? 1000.0 : 1.0;}
void write_le32(std::ostream& out,std::uint32_t n) {
    char b[4] = {static_cast<char>(n&255),static_cast<char>((n>>8)&255),
                 static_cast<char>((n>>16)&255),static_cast<char>((n>>24)&255)};
    out.write(b,4);
}
void write_float(std::ostream& out,double v) {
    if(!std::isfinite(v) || std::abs(v)>std::numeric_limits<float>::max())
        throw std::overflow_error("STL vertex/normal cannot be represented as float");
    float f=static_cast<float>(v);
    std::uint32_t bits=0;
    static_assert(sizeof(f)==sizeof(bits),"STL requires 32-bit float");
    std::memcpy(&bits,&f,4);
    write_le32(out,bits);
}
} // namespace

ExportMesh make_surface_export(const ReconstructedSurface& s) {
    check_surface(s);
    ExportMesh m;
    m.vertices_m=s.vertices;
    m.triangles=s.triangles;
    validate_export_mesh(m);
    return m;
}

ExportMesh make_solid_export(const ReconstructedSurface& s,
                             const MeshExportOptions& o) {
    check_surface(s);
    if (!std::isfinite(o.total_thickness_m) || o.total_thickness_m<0 ||
        !std::isfinite(o.minimum_remaining_thickness_m) ||
        o.minimum_remaining_thickness_m<=0) {
        throw std::invalid_argument("Invalid plate thickness options");
    }
    const bool footprint=(o.nominal_width_m!=0.0 || o.nominal_height_m!=0.0);
    if(footprint && (!(o.nominal_width_m>0) || !(o.nominal_height_m>0) ||
        !std::isfinite(o.nominal_width_m) || !std::isfinite(o.nominal_height_m)))
        throw std::invalid_argument("Specify both positive nominal footprint dimensions");
    const Vec3 lo=minimum(s.vertices),hi=maximum(s.vertices);
    const double sag=hi.z-lo.z;
    const double required=sag+o.minimum_remaining_thickness_m;
    // No maximum thickness constraint: always retain the optical relief.
    const double total_thickness=std::max(o.total_thickness_m,required);
    const double remaining=total_thickness-sag;
    if (!std::isfinite(sag) || !std::isfinite(total_thickness) ||
        !std::isfinite(remaining) || !(remaining>0.0)) {
        throw std::invalid_argument("Nonfinite or invalid surface relief/thickness");
    }

    const std::size_t n=s.vertices.size(),c=s.width+1,r=s.height+1;
    const auto b=perimeter(c,r);
    ExportMesh m;
    m.solid=true;
    m.vertices_m.reserve(2*n+2*b.size());
    for(Vec3 p:s.vertices) m.vertices_m.push_back({p.x,p.y,total_thickness+(p.z-hi.z)});
    for(Vec3 p:s.vertices) m.vertices_m.push_back({p.x,p.y,0.0});
    for(const Tri& t:s.triangles) {
        push_triangle(m,t[0],t[1],t[2]);
        push_triangle(m,n+t[2],n+t[1],n+t[0]);
    }

    // The reference mesh is inset. An optional collar extends that inner
    // boundary to the actual plate footprint without altering optical vertices.
    bool collar=false;
    if(footprint) {
        const double scale=std::max(o.nominal_width_m,o.nominal_height_m);
        const double tol=std::max(1e-12,scale*1e-10);
        if(lo.x < -tol || lo.y < -tol || hi.x>o.nominal_width_m+tol ||
           hi.y>o.nominal_height_m+tol) {
            throw std::invalid_argument("Optimized surface exceeds requested plate footprint");
        }
        collar=(lo.x>tol || lo.y>tol || hi.x<o.nominal_width_m-tol ||
                hi.y<o.nominal_height_m-tol);
        if(collar && !(lo.x>tol && lo.y>tol &&
                        hi.x<o.nominal_width_m-tol &&
                        hi.y<o.nominal_height_m-tol)) {
            throw std::invalid_argument("Perimeter collar needs an inset on all four sides");
        }
    }

    std::vector<std::size_t> top_edge, bottom_edge;
    top_edge.reserve(b.size());bottom_edge.reserve(b.size());
    if(collar) {
        const double dx=hi.x-lo.x,dy=hi.y-lo.y;
        if(!(dx>0 && dy>0)) throw std::invalid_argument("Degenerate surface footprint");
        const std::size_t outer_top=m.vertices_m.size();
        for(std::size_t k:b) {
            Vec3 p=s.vertices[k];
            const double x=(p.x-lo.x)/dx*o.nominal_width_m;
            const double y=(p.y-lo.y)/dy*o.nominal_height_m;
            m.vertices_m.push_back({x,y,remaining});
        }
        const std::size_t outer_bottom=m.vertices_m.size();
        for(std::size_t k:b) {
            Vec3 p=s.vertices[k];
            m.vertices_m.push_back({(p.x-lo.x)/dx*o.nominal_width_m,
                                    (p.y-lo.y)/dy*o.nominal_height_m,0.0});
        }
        for(std::size_t i=0;i<b.size();++i) {
            const std::size_t j=(i+1)%b.size();
            const std::size_t a=b[i],d=b[j];
            const std::size_t A=outer_top+i,D=outer_top+j;
            // Top collar: the surrounding face lies at the lowest optical height,
            // so the designed refractive relief is exposed above the surrounding
            // plate instead of buried below a high, flat rim.
            // Catch a collar XY fold rather than exporting intersecting faces.
            const auto check_ccw = [&](std::size_t u,std::size_t v,std::size_t w) {
                const Vec3 P=m.vertices_m[u],Q=m.vertices_m[v],R=m.vertices_m[w];
                const double cross_xy=(Q.x-P.x)*(R.y-P.y)-(Q.y-P.y)*(R.x-P.x);
                if (!(cross_xy>0.0) || !std::isfinite(cross_xy))
                    throw std::invalid_argument("Perimeter collar has a folded/degenerate XY triangle");
            };
            check_ccw(a,A,D);
            check_ccw(a,D,d);
            push_triangle(m,a,A,D);
            push_triangle(m,a,D,d);
            // Bottom is the reverse orientation of the collar top.
            push_triangle(m,n+a,outer_bottom+j,outer_bottom+i);
            push_triangle(m,n+a,n+d,outer_bottom+j);
            top_edge.push_back(A);
            bottom_edge.push_back(outer_bottom+i);
        }
    } else {
        for(std::size_t i:b) {top_edge.push_back(i);bottom_edge.push_back(n+i);}
    }
    for(std::size_t i=0;i<b.size();++i) {
        const std::size_t j=(i+1)%b.size();
        push_triangle(m,top_edge[i],bottom_edge[i],top_edge[j]);
        push_triangle(m,top_edge[j],bottom_edge[i],bottom_edge[j]);
    }
    validate_export_mesh(m);
    const auto stats=inspect_mesh(m);
    if(!stats.watertight || stats.signed_volume_m3<=0 ||
        std::abs(stats.minimum_thickness_m-remaining)>1e-9)
        throw std::runtime_error("Constructed solid failed geometry validation");
    return m;
}

MeshDiagnostics inspect_mesh(const ExportMesh& mesh) {
    MeshDiagnostics out;
    if(mesh.vertices_m.empty() || mesh.triangles.empty())
        throw std::invalid_argument("Mesh contains no geometry");
    for(Vec3 p:mesh.vertices_m)
        if(!finite(p)) throw std::invalid_argument("Nonfinite export mesh vertex");
    out.min_m=minimum(mesh.vertices_m);out.max_m=maximum(mesh.vertices_m);
    std::map<Edge,std::pair<unsigned,int>> edge_counts;
    for(const Tri& t:mesh.triangles) {
        for(auto i:t) if(i>=mesh.vertices_m.size())
            throw std::invalid_argument("Export triangle index outside vertex array");
        if(t[0]==t[1] || t[1]==t[2] || t[0]==t[2])
            throw std::invalid_argument("Degenerate export triangle indices");
        Vec3 a=mesh.vertices_m[t[0]],b=mesh.vertices_m[t[1]],c=mesh.vertices_m[t[2]];
        const auto cr=cross(b-a,c-a);
        if(!(norm(cr)>0.0) || !finite(cr))
            throw std::invalid_argument("Geometrically degenerate export triangle");
        out.signed_volume_m3+=dot(a,cross(b,c))/6.0;
        for(int i=0;i<3;++i) {
            const std::size_t u=t[i],v=t[(i+1)%3];
            Edge e=std::minmax(u,v);
            auto& info=edge_counts[e];
            ++info.first;
            info.second+=(u<v?1:-1);
        }
    }
    for(const auto& kv:edge_counts) {
        const auto count=kv.second.first;
        if(count==1) ++out.boundary_edges;
        else if(count!=2) ++out.nonmanifold_edges;
        if(count==2 && kv.second.second!=0) ++out.inconsistent_winding_edges;
    }
    out.watertight=out.boundary_edges==0 && out.nonmanifold_edges==0 &&
                   out.inconsistent_winding_edges==0;
    out.relief_m=out.max_m.z-out.min_m.z;
    if(mesh.solid) {
        // Flat bottom z=0 is guaranteed by construction of the solid.
        // Distinguish full solid thickness from minimum local glass thickness:
        // its minimum equals top-min-z, assuming the lower surface is flat.
        double min_positive=std::numeric_limits<double>::infinity();
        for(Vec3 p:mesh.vertices_m) if(p.z>0) min_positive=std::min(min_positive,p.z);
        out.minimum_thickness_m=std::isfinite(min_positive)?min_positive:0.0;
    }
    return out;
}

void validate_export_mesh(const ExportMesh& mesh) {
    const auto d=inspect_mesh(mesh);
    if(d.nonmanifold_edges!=0 || d.inconsistent_winding_edges!=0)
        throw std::invalid_argument("Export mesh is nonmanifold or has inconsistent winding");
    if(mesh.solid && (!d.watertight || !(d.signed_volume_m3>0)))
        throw std::invalid_argument("Solid mesh must be closed and positively oriented");
}

void write_obj(const std::string& path,const ExportMesh& mesh,ExportUnit units) {
    validate_export_mesh(mesh);
    std::ofstream out(path);
    if(!out) throw std::runtime_error("Cannot open OBJ for writing: "+path);
    out.imbue(std::locale::classic());
    out << "# Caustics OBJ; units: " << (units==ExportUnit::Millimeters?"mm":"m") << "\n";
    out << std::setprecision(17);
    const double f=unit_factor(units);
    for(Vec3 p:mesh.vertices_m) out<<"v "<<p.x*f<<' '<<p.y*f<<' '<<p.z*f<<'\n';
    for(const Tri& t:mesh.triangles)
        out<<"f "<<t[0]+1<<' '<<t[1]+1<<' '<<t[2]+1<<'\n';
    out.flush();
    if(!out) throw std::runtime_error("OBJ write failed: "+path);
}

void write_binary_stl(const std::string& path,const ExportMesh& mesh,ExportUnit units) {
    validate_export_mesh(mesh);
    if(mesh.triangles.size()>std::numeric_limits<std::uint32_t>::max())
        throw std::overflow_error("Too many STL triangles");
    std::ofstream out(path,std::ios::binary);
    if(!out) throw std::runtime_error("Cannot open STL for writing: "+path);
    char header[80]{};
    const std::string label=std::string("Caustics STL | UNITS: ")+
        (units==ExportUnit::Millimeters?"mm":"m");
    std::memcpy(header,label.data(),std::min<std::size_t>(label.size(),80));
    out.write(header,80);
    write_le32(out,static_cast<std::uint32_t>(mesh.triangles.size()));
    const double f=unit_factor(units);
    for(const Tri& t:mesh.triangles) {
        const Vec3 a=mesh.vertices_m[t[0]],b=mesh.vertices_m[t[1]],c=mesh.vertices_m[t[2]];
        const Vec3 n=normalized(cross(b-a,c-a));
        for(double v:{n.x,n.y,n.z}) write_float(out,v);
        for(Vec3 p:{a,b,c}) for(double v:{p.x*f,p.y*f,p.z*f}) write_float(out,v);
        const char attribute[2]={0,0};out.write(attribute,2);
    }
    out.flush();
    if(!out) throw std::runtime_error("STL write failed: "+path);
}

} // namespace caustics
