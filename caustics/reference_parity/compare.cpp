#include "ot_grid_solver.hpp"
#include "ot_map.hpp"
#include "otsolver_2dgrid.h"

#include <Eigen/Core>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {
using caustics::Point2D;

struct Data {
    std::size_t n;
    std::string name;
    std::vector<double> density; // OUR row-major: density[y*n+x]
};

std::size_t vi(std::size_t x, std::size_t y, std::size_t n) {
    return y * (n+1) + x;
}

void check(bool condition, const std::string& why) {
    if (!condition) throw std::runtime_error(why);
}

std::vector<std::size_t> parse_sizes(const std::string& text) {
    std::vector<std::size_t> r;
    std::istringstream stream(text);
    std::string part;
    while (std::getline(stream, part, ',')) {
        std::size_t consumed = 0;
        const unsigned long v = std::stoul(part, &consumed);
        check(consumed == part.size() && v >= 2 && v <= 512,
              "Resolution must be an integer from 2 to 512: " + part);
        if (std::find(r.begin(), r.end(), static_cast<std::size_t>(v)) == r.end())
            r.push_back(static_cast<std::size_t>(v));
    }
    check(!r.empty(), "No resolutions specified");
    return r;
}

std::vector<Data> make_cases(std::size_t n) {
    const std::vector<std::string> names = {
        "uniform", "ramp_x", "ramp_y", "gaussian", "ring", "high_contrast"
    };
    std::vector<Data> cases;
    for (const auto& name : names) {
        Data c{n, name, std::vector<double>(n*n, 0.0)};
        for (std::size_t y=0; y<n; ++y) {
            for (std::size_t x=0; x<n; ++x) {
                const double u=(x+0.5)/static_cast<double>(n);
                const double v=(y+0.5)/static_cast<double>(n);
                const double dx=u-0.5, dy=v-0.5;
                double d=1.0;
                if (name == "ramp_x") d=1.0+0.55*(2*u-1.0);
                else if (name == "ramp_y") d=1.0-0.48*(2*v-1.0);
                else if (name == "gaussian") {
                    d=0.12+2.5*std::exp(-((u-0.33)*(u-0.33)/0.012
                                             +(v-0.65)*(v-0.65)/0.035))
                           +1.7*std::exp(-((u-0.76)*(u-0.76)/0.025
                                             +(v-0.28)*(v-0.28)/0.009));
                } else if (name == "ring") {
                    const double r=std::sqrt(dx*dx+dy*dy);
                    const double z=(r-0.29)/0.055;
                    d=0.06+3.0*std::exp(-z*z);
                } else if (name == "high_contrast") {
                    const double ex=(u-0.34)/0.13, ey=(v-0.67)/0.07;
                    d=0.03+(ex*ex+ey*ey<1.0 ? 3.5 : 0.0)
                         +6.0*std::exp(-((u-0.77)*(u-0.77)/0.0028
                                              +(v-0.27)*(v-0.27)/0.006));
                }
                check(std::isfinite(d) && d>0.0, "Invalid case density");
                c.density[y*n+x]=d;
            }
        }
        cases.push_back(std::move(c));
    }
    return cases;
}

Eigen::VectorXd to_reference(const Data& data) {
    const auto n=data.n;
    Eigen::VectorXd r(static_cast<Eigen::Index>(n*n));
    // Reference's make_face_index(i,j) = j+i*n; i is x and j is y.
    // Our density[y*n+x] must therefore be transposed to x*n+y.
    for (std::size_t y=0; y<n; ++y)
        for (std::size_t x=0; x<n; ++x)
            r[static_cast<Eigen::Index>(x*n+y)] = data.density[y*n+x];
    return r;
}

std::vector<Point2D> from_reference(otmap::TransportMap& map, std::size_t n) {
    const auto& src_mesh=map.origin_mesh();
    const auto& dst_mesh=map.fwd_mesh();
    check(static_cast<std::size_t>(src_mesh.vertices_size())==(n+1)*(n+1) &&
          dst_mesh.vertices_size()==src_mesh.vertices_size(),
          "Upstream mesh vertex count mismatch");
    std::vector<Point2D> result((n+1)*(n+1));
    for (std::size_t y=0; y<=n; ++y) {
        for (std::size_t x=0; x<=n; ++x) {
            const std::size_t ref_index=x*(n+1)+y; // upstream x-major vertices
            const double u=static_cast<double>(x)/n, v=static_cast<double>(y)/n;
            const surface_mesh::Surface_mesh::Vertex ref_v(static_cast<int>(ref_index));
            const auto& src=src_mesh.position(ref_v);
            const auto& dst=dst_mesh.position(ref_v);
            check(std::abs(src[0]-u)<1e-10 && std::abs(src[1]-v)<1e-10,
                  "Reference vertex ordering or coordinate convention changed");
            result[vi(x,y,n)] = {dst[0],dst[1]};
        }
    }
    return result;
}

double cell_area(Point2D a, Point2D b, Point2D c, Point2D d) {
    return 0.5*((d.x_m-a.x_m)*(c.y_m-b.y_m)
               -(d.y_m-a.y_m)*(c.x_m-b.x_m));
}

struct Metrics {
    double area_residual=0.0; // sum (cell_area - cell_mass)^2 / cell_area_uniform
    double total_area=0.0;
    double transport_cost=0.0; // density-weighted squared centroid displacement
    double max_area_error=0.0;
    std::size_t folded=0;
};

Metrics measure(const std::vector<Point2D>& p, const Data& data) {
    const auto n=data.n;
    check(p.size()==(n+1)*(n+1), "Wrong mapped vertex count");
    Metrics m;
    const double total_mass=std::accumulate(data.density.begin(),data.density.end(),0.0);
    check(total_mass>0 && std::isfinite(total_mass),"Invalid input mass");
    const double uniform_area=1.0/static_cast<double>(n*n);
    for(std::size_t y=0;y<n;++y) {
        for(std::size_t x=0;x<n;++x) {
            auto a=p[vi(x,y,n)],b=p[vi(x+1,y,n)];
            auto c=p[vi(x,y+1,n)],d=p[vi(x+1,y+1,n)];
            const double area=cell_area(a,b,c,d);
            const double mass=data.density[y*n+x]/total_mass;
            const double error=area-mass;
            const double mx=(a.x_m+b.x_m+c.x_m+d.x_m)*0.25;
            const double my=(a.y_m+b.y_m+c.y_m+d.y_m)*0.25;
            const double cx=(x+0.5)/static_cast<double>(n);
            const double cy=(y+0.5)/static_cast<double>(n);
            check(std::isfinite(area)&&std::isfinite(mx)&&std::isfinite(my),
                  "Non-finite mapped cell");
            m.area_residual+=error*error/uniform_area;
            m.total_area+=area;
            m.transport_cost+=mass*((mx-cx)*(mx-cx)+(my-cy)*(my-cy));
            m.max_area_error=std::max(m.max_area_error,std::abs(error));
            if(area<=0) ++m.folded;
        }
    }
    return m;
}

struct Difference {
    double rmse=0.0;
    double max_distance=0.0;
    double rmse_x=0.0;
    double rmse_y=0.0;
};

Difference compare(const std::vector<Point2D>& a, const std::vector<Point2D>& b) {
    check(a.size()==b.size() && !a.empty(),"Mismatched map sizes");
    Difference r;
    for(std::size_t i=0;i<a.size();++i) {
        const double dx=a[i].x_m-b[i].x_m;
        const double dy=a[i].y_m-b[i].y_m;
        check(std::isfinite(dx)&&std::isfinite(dy),"Non-finite map difference");
        const double d2=dx*dx+dy*dy;
        r.rmse+=d2;
        r.rmse_x+=dx*dx;
        r.rmse_y+=dy*dy;
        r.max_distance=std::max(r.max_distance,std::sqrt(d2));
    }
    r.rmse=std::sqrt(r.rmse/a.size());
    r.rmse_x=std::sqrt(r.rmse_x/a.size());
    r.rmse_y=std::sqrt(r.rmse_y/a.size());
    return r;
}

struct InverseDifference {
    double rmse=0.0;
    double max_distance=0.0;
    std::size_t failed=0;
    std::size_t compared=0;
};

InverseDifference compare_inverse(const caustics::GridMap2D& our_map,
                                  otmap::TransportMap& upstream) {
    caustics::InverseMapIndex our_inverse(our_map);
    upstream.init_inverse();
    InverseDifference result;
    double squared_sum=0.0;
    // Fixed off-boundary uniform-map queries; inversion of identical points.
    for(int j=0;j<8;++j) for(int i=0;i<8;++i) {
        const double u=(i+0.5)/8.0, v=(j+0.5)/8.0;
        try {
            const auto a=our_inverse.invert({u,v});
            const Eigen::Vector2d b=upstream.inv_fast(Eigen::Vector2d(u,v));
            if(!std::isfinite(a.x_m) || !std::isfinite(a.y_m) ||
               !b.allFinite()) { ++result.failed; continue; }
            const double dx=a.x_m-b[0], dy=a.y_m-b[1];
            const double distance=std::hypot(dx,dy);
            squared_sum+=distance*distance;
            result.max_distance=std::max(result.max_distance,distance);
            ++result.compared;
        } catch (const std::exception&) {
            ++result.failed;
        }
    }
    result.rmse=result.compared ? std::sqrt(squared_sum/result.compared) :
                           std::numeric_limits<double>::quiet_NaN();
    return result;
}

template <typename F>
std::pair<double, decltype(std::declval<F>()())> timed(F&& operation) {
    const auto start=Clock::now();
    auto result=operation();
    const auto stop=Clock::now();
    const double ms=std::chrono::duration<double,std::milli>(stop-start).count();
    return {ms,std::move(result)};
}

std::string cell(const std::string& s) {
    // Sanitize error text so one row remains one CSV record.
    std::string out=s;
    for(auto& c:out) if(c==','||c=='\n'||c=='\r') c=' ';
    return out;
}

} // namespace

int main(int argc,char** argv) {
    try {
        if(argc < 3 || argc > 4) {
            std::cerr << "Usage: reference_parity OUTPUT_DIRECTORY RESOLUTIONS_CSV [MAX_ITER]\n"
                      << "Example: reference_parity results 16,32,64,128,256 1500\n";
            return 2;
        }
        const fs::path out(argv[1]);
        const auto resolutions=parse_sizes(argv[2]);
        const int max_iter=(argc==4 ? std::stoi(argv[3]) : 1500);
        check(max_iter>0 && max_iter<=10000,"Invalid max iterations");
        fs::create_directories(out);
        std::ofstream csv(out/"comparison.csv");
        std::ofstream report(out/"report.md");
        check(csv.good() && report.good(),"Cannot open result files");
        csv << "n,case,ours_ms,upstream_ms,ours_iterations,ours_converged,"
               "ours_area_residual,upstream_area_residual,ours_folded,upstream_folded,"
               "ours_total_area,upstream_total_area,ours_transport_cost,upstream_transport_cost,"
               "map_rmse,map_rmse_x,map_rmse_y,map_max_error,"
               "inverse_rmse,inverse_max_error,inverse_failed_queries,status,message\n";
        report << "# Fast Caustic Design / caustics OT numerical parity\n\n"
                  "Input arrays are identical after x-major vs row-major reindexing. "
                  "Both use Eigen SimplicialLDLT (no CHOLMOD), conjugate-Jacobian "
                  "search, threshold 1e-7, maximum iterations " << max_iter << ". "
                  "Density floor is zero and max-density-ratio is unlimited.\n\n"
                  "Timings measure repeated solves on an initialized grid, **excluding "
                  "sparse factorization/initialization**. Results are approximate and "
                  "should not be used as hardware-independent performance claims.\n\n"
                  "| N | Case | Map RMSE | Inverse RMSE | Max vertex error | Our area residual | Upstream area residual | Our ms | Upstream ms | Status |\n"
                  "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|\n";

        caustics::TransportOptions our_opts;
        our_opts.max_iterations=static_cast<std::size_t>(max_iter);
        our_opts.residual_threshold=1e-7;
        our_opts.density_floor_fraction=0.0;
        our_opts.max_density_ratio=std::numeric_limits<double>::max();
        our_opts.beta=caustics::BetaMethod::ConjugateJacobian;
        otmap::SolverOptions ref_opts;
        ref_opts.max_iter=max_iter;
        ref_opts.threshold=our_opts.residual_threshold;
        ref_opts.max_ratio=our_opts.max_density_ratio;
        ref_opts.beta=otmap::BetaOpt::ConjugateJacobian;

        std::size_t completed=0, failed=0, review=0;
        std::cout<<std::scientific<<std::setprecision(6);
        csv<<std::setprecision(16);
        report<<std::scientific<<std::setprecision(4);
        for(const std::size_t n:resolutions) {
            std::cout << "\n== " << n << "x" << n << " ==\n" << std::flush;
            otmap::GridBasedTransportSolver ref_solver;
            ref_solver.set_verbose_level(0);
            const auto init_start=Clock::now();
            ref_solver.init(static_cast<int>(n));
            const double ref_init_ms=std::chrono::duration<double,std::milli>(Clock::now()-init_start).count();
            // Warm our thread-local sparse factorization before timing a solve.
            const auto ours_init_start=Clock::now();
            const std::vector<double> uniform(n*n,1.0);
            const auto warm=caustics::solve_to_uniform(uniform,n,our_opts);
            check(warm.converged,"Our uniform warm-up failed");
            const double ours_init_ms=std::chrono::duration<double,std::milli>(Clock::now()-ours_init_start).count();
            std::cout << "factorize+init ms: ours=" << ours_init_ms
                      << " upstream=" << ref_init_ms << '\n';
            report << "\nGrid "<<n<<" factorization/init+uniform warmup times (ms): "
                   <<"ours="<<ours_init_ms<<", upstream="<<ref_init_ms<<".\n\n";
            for(const auto& data:make_cases(n)) {
                try {
                    auto our_timed=timed([&] {
                        return caustics::solve_to_uniform(data.density,n,our_opts);
                    });
                    auto upstream_density=to_reference(data);
                    auto upstream_timed=timed([&] {
                        return ref_solver.solve(upstream_density,ref_opts);
                    });
                    const auto& ours=our_timed.second;
                    auto ours_map=ours.map_to_uniform.mapped_vertices;
                    auto upstream_map=from_reference(upstream_timed.second,n);
                    const auto om=measure(ours_map,data);
                    const auto rm=measure(upstream_map,data);
                    const auto d=compare(ours_map,upstream_map);
                    const auto inv=compare_inverse(ours.map_to_uniform,upstream_timed.second);
                    const bool geometry_ok=om.folded==0 && rm.folded==0 &&
                         std::abs(om.total_area-1.0)<1e-6 &&
                         std::abs(rm.total_area-1.0)<1e-6;
                    // These are review flags, NOT a claim that reference is exact.
                    const bool needs_review= !ours.converged || !geometry_ok ||
                         inv.failed != 0 || !std::isfinite(inv.rmse) ||
                         inv.rmse>0.01 || d.rmse>0.01 || d.max_distance>0.04 ||
                         om.area_residual>1e-4 || rm.area_residual>1e-4;
                    const std::string status=needs_review?"REVIEW":"OK";
                    csv<<n<<','<<data.name<<','<<our_timed.first<<','<<upstream_timed.first<<','
                       <<ours.iterations<<','<<(ours.converged?1:0)<<','
                       <<om.area_residual<<','<<rm.area_residual<<','
                       <<om.folded<<','<<rm.folded<<','
                       <<om.total_area<<','<<rm.total_area<<','
                       <<om.transport_cost<<','<<rm.transport_cost<<','
                       <<d.rmse<<','<<d.rmse_x<<','<<d.rmse_y<<','<<d.max_distance<<','
                       <<inv.rmse<<','<<inv.max_distance<<','<<inv.failed<<','
                       <<status<<",\n";
                    report<<"| "<<n<<" | "<<data.name<<" | "<<d.rmse
                          <<" | "<<inv.rmse<<" | "<<d.max_distance
                          <<" | "<<om.area_residual<<" | "<<rm.area_residual
                          <<" | "<<our_timed.first<<" | "<<upstream_timed.first<<" | "<<status<<" |\n";
                    std::cout << data.name << ": rmse=" << d.rmse
                              << " max=" << d.max_distance << " inverse_rmse=" << inv.rmse
                              << " residual ours/ref=" << om.area_residual << "/"
                              << rm.area_residual << " " << status << '\n' << std::flush;
                    ++completed;
                    if(needs_review) ++review;
                } catch(const std::exception& e) {
                    ++failed;
                    const std::string message=cell(e.what());
                    csv<<n<<','<<data.name<<",,,,,,,,,,,,,,,,,,,,ERROR,"<<message<<'\n';
                    report<<"| "<<n<<" | "<<data.name<<" | — | — | — | — | — | — | — | ERROR: "<<message<<" |\n";
                    std::cerr<<"ERROR "<<n<<"/"<<data.name<<": "<<message<<'\n';
                }
            }
        }
        report<<"\n## Interpretation\n\n"
              <<"- `OK` means the heuristic review thresholds were met; it does **not** "
                "mean bit-for-bit equivalence. `REVIEW` indicates a deviation worth investigating.\n"
              <<"- Map RMSE is Euclidean vertex displacement on the normalized unit square.\n"
              <<"- Inverse RMSE uses 64 fixed interior points, comparing our cached BVH "
                "against upstream `inv_fast` on the same uniform-domain queries.\n"
              <<"- Area residual = N² × sum((mapped cell area − normalized input cell mass)²).\n"
              <<"- Input cases include uniform, x-ramp, y-ramp, two Gaussians, ring, and high-contrast spots.\n"
              <<"- Reference solver's own iteration count is not exposed by its API; "
                "we compare its independently measured residual instead.\n"
              <<"- The source and destination are normalized unit squares; no optics, "
                "inverse Snell, or surface reconstruction is included.\n";
        report<<"\nCompleted: "<<completed<<"; errors: "<<failed
              <<"; review cases: "<<review<<".\n";
        std::cout<<"\nCompleted="<<completed<<" errors="<<failed
                 <<" review="<<review<<"\nOutputs: "<<(out/"comparison.csv")
                 <<" and "<<(out/"report.md")<<'\n';
        return failed ? 1 : 0;
    } catch(const std::exception& e) {
        std::cerr<<"FATAL reference parity: "<<e.what()<<'\n';
        return 2;
    }
}
