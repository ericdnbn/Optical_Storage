#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace surface_parity {
struct P { double x{}, y{}, z{}; };
struct Case {
    std::size_t n{};
    double focal_m{}, refractive_index{}, aperture_width_m{}, aperture_height_m{};
    std::vector<P> original, target;
};
inline std::string stage_name(unsigned pass, const std::string& kind) {
    char number[4];
    std::snprintf(number,sizeof(number),"%02u",pass);
    return std::string("pass_")+number+"_"+kind+".csv";
}
inline void write_points(const std::string& filename,const std::vector<P>& v) {
    std::ofstream f(filename);
    if(!f) throw std::runtime_error("Cannot write "+filename);
    f<<std::setprecision(17);
    for(const auto& p:v) {
        if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z))
            throw std::runtime_error("Nonfinite value for "+filename);
        f<<p.x<<','<<p.y<<','<<p.z<<'\n';
    }
}
inline Case load_case(const std::string& filename) {
    std::ifstream f(filename);
    if(!f) throw std::runtime_error("Cannot read "+filename);
    Case c;
    f>>c.n>>c.focal_m>>c.refractive_index>>c.aperture_width_m>>c.aperture_height_m;
    if(!f||c.n<4||c.n>512||c.focal_m<=0||c.refractive_index<=1||
       c.aperture_width_m<=0||c.aperture_height_m<=0)
        throw std::runtime_error("Invalid case header: "+filename);
    for(std::size_t i=0;i<c.n*c.n;++i) {
        P v,t;
        if(!(f>>v.x>>v.y>>v.z>>t.x>>t.y>>t.z))
            throw std::runtime_error("Truncated input: "+filename);
        c.original.push_back(v);c.target.push_back(t);
    }
    return c;
}
inline void write_case(const std::string& file,const Case& c) {
    std::ofstream f(file);
    if(!f) throw std::runtime_error("Cannot write "+file);
    f<<std::setprecision(17)<<c.n<<' '<<c.focal_m<<' '<<c.refractive_index
     <<' '<<c.aperture_width_m<<' '<<c.aperture_height_m<<'\n';
    if(c.original.size()!=c.n*c.n||c.target.size()!=c.n*c.n)
        throw std::runtime_error("Bad case point count");
    for(std::size_t i=0;i<c.original.size();++i) {
        const auto& a=c.original[i];const auto& b=c.target[i];
        f<<a.x<<' '<<a.y<<' '<<a.z<<' '
         <<b.x<<' '<<b.y<<' '<<b.z<<'\n';
    }
}
inline std::string slash(const std::string& p) {
    return p.back()=='/' ? p : p+"/";
}
} // namespace surface_parity
