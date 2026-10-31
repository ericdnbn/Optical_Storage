#include "ot_grid_solver.hpp"
#include "ot_map.hpp"
#include "transport.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace caustics;
constexpr double kPi = 3.14159265358979323846;

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
void near(double actual, double expected, double tol,
          const std::string& why) {
    require(std::isfinite(actual) && std::abs(actual - expected) <= tol,
            why + " (actual=" + std::to_string(actual) +
            ", expected=" + std::to_string(expected) + ")");
}

TransportOptions solver_options() {
    TransportOptions opt;
    opt.max_iterations = 1500;
    opt.residual_threshold = 1e-7;
    opt.density_floor_fraction = 0.0;
    return opt;
}

std::vector<double> ramp_density(std::size_t n, double a) {
    std::vector<double> rho(n*n);
    for (std::size_t y = 0; y < n; ++y) {
        for (std::size_t x = 0; x < n; ++x) {
            const double u = (static_cast<double>(x) + 0.5) / n;
            rho[y*n+x] = 1.0 + a*(2.0*u - 1.0);
        }
    }
    return rho;
}

std::vector<double> smooth_density(std::size_t n) {
    std::vector<double> rho(n*n);
    for (std::size_t y = 0; y < n; ++y) {
        for (std::size_t x = 0; x < n; ++x) {
            const double u = (static_cast<double>(x) + 0.5) / n;
            const double v = (static_cast<double>(y) + 0.5) / n;
            rho[y*n+x] = 1.0 + 0.25*std::cos(2*kPi*u)*std::cos(2*kPi*v);
        }
    }
    return rho;
}

std::size_t vid(std::size_t x, std::size_t y, std::size_t n) {
    return y*(n+1)+x;
}

double cross(Point2D a, Point2D b) {
    return a.x_m*b.y_m-a.y_m*b.x_m;
}
Point2D diff(Point2D a, Point2D b) {
    return {a.x_m-b.x_m,a.y_m-b.y_m};
}

double quad_area(Point2D a, Point2D b, Point2D c, Point2D d) {
    // a=lower-left, b=lower-right, c=upper-left, d=upper-right
    return 0.5 * cross(diff(d,a),diff(c,b));
}

// Exact map for rho(u,v)=1+a(2u-1) -> uniform:
// U(u) = integral_0^u rho(s) ds = u+a(u*u-u), V(v)=v.
double exact_ramp_x(double u, double a) {
    return u+a*(u*u-u);
}

void test_40_1_uniform_identity() {
    constexpr std::size_t n = 12;
    std::vector<double> rho(n*n,1.0);
    const auto sol = solve_to_uniform(rho,n,solver_options());
    require(sol.converged, "Uniform density failed to converge");
    near(sol.residual,0.0,1e-12,"Uniform residual");
    validate_map(sol.map_to_uniform);
    for (std::size_t i=0;i<sol.map_to_uniform.source_vertices.size();++i) {
        const auto a=sol.map_to_uniform.source_vertices[i];
        const auto b=sol.map_to_uniform.mapped_vertices[i];
        near(a.x_m,b.x_m,1e-11,"Identity vertex x");
        near(a.y_m,b.y_m,1e-11,"Identity vertex y");
    }
}

void test_40_2_area_matches_density() {
    constexpr std::size_t n=20;
    const auto rho=smooth_density(n);
    const auto sol=solve_to_uniform(rho,n,solver_options());
    require(sol.converged,"Smooth-density solve did not converge");
    validate_map(sol.map_to_uniform);
    double sum_area=0.0, rmse_sq=0.0, max_error=0.0;
    const auto& p=sol.map_to_uniform.mapped_vertices;
    for(std::size_t y=0;y<n;++y) {
        for(std::size_t x=0;x<n;++x) {
            const double area=quad_area(p[vid(x,y,n)],p[vid(x+1,y,n)],
                                        p[vid(x,y+1,n)],p[vid(x+1,y+1,n)]);
            require(area>0.0,"Mapped quad has nonpositive area");
            const double relative=area*n*n-rho[y*n+x];
            sum_area+=area;
            rmse_sq+=relative*relative;
            max_error=std::max(max_error,std::abs(relative));
        }
    }
    const double rmse=std::sqrt(rmse_sq/(n*n));
    std::cout << "    area density RMSE=" << rmse
              << ", maximum error=" << max_error << '\n';
    near(sum_area,1.0,2e-5,"Mapped area not conserved");
    require(rmse<0.01,"Mapped area differs from prescribed density");
}

void test_40_3_analytic_1d_transport() {
    constexpr std::size_t n=20;
    constexpr double a=0.6;
    const auto rho=ramp_density(n,a);
    const auto sol=solve_to_uniform(rho,n,solver_options());
    require(sol.converged,"Separable-density solve did not converge");
    validate_map(sol.map_to_uniform);
    double max_error=0.0;
    for(std::size_t x=0;x<=n;++x) {
        const double u=static_cast<double>(x)/n;
        const auto p=sol.map_to_uniform.mapped_vertices[vid(x,n/2,n)];
        max_error=std::max(max_error,std::abs(p.x_m-exact_ramp_x(u,a)));
        near(p.y_m,0.5,0.02,"Separable map should preserve y");
    }
    std::cout << "    analytic ramp max |dx|=" << max_error << '\n';
    require(max_error<0.02,"Numerical map disagrees with analytic CDF");
}

void test_40_4_round_trip() {
    constexpr std::size_t n=16;
    const auto sol=solve_to_uniform(smooth_density(n),n,solver_options());
    require(sol.converged,"Round-trip density solve did not converge");
    validate_map(sol.map_to_uniform);
    double max_error=0.0;
    for(int iy=0;iy<9;++iy) {
        for(int ix=0;ix<9;++ix) {
            // Points off grid lines and away from boundaries.
            const Point2D p{(ix+0.37)/10.0,(iy+0.29)/10.0};
            const auto q=evaluate_map(sol.map_to_uniform,p);
            const auto r=invert_map(sol.map_to_uniform,q);
            max_error=std::max({max_error,
                std::abs(r.x_m-p.x_m),std::abs(r.y_m-p.y_m)});
        }
    }
    std::cout << "    inverse round-trip max error=" << max_error << '\n';
    require(max_error<1e-6,"Forward/inverse discrepancy");
}

IrradianceGrid grid(std::size_t n,double width,double height,
                    const std::vector<double>& rho) {
    return {n,n,width,height,rho};
}

Point2D mapped_subcell(const TransportMap& m,std::size_t x,std::size_t y,
                       double u,double v) {
    const std::size_t n=m.source_width;
    const auto& a=m.mapped_vertices[vid(x,y,n)];
    const auto& b=m.mapped_vertices[vid(x+1,y,n)];
    const auto& c=m.mapped_vertices[vid(x,y+1,n)];
    const auto& d=m.mapped_vertices[vid(x+1,y+1,n)];
    return {
        (1-u)*(1-v)*a.x_m+u*(1-v)*b.x_m+(1-u)*v*c.x_m+u*v*d.x_m,
        (1-u)*(1-v)*a.y_m+u*(1-v)*b.y_m+(1-u)*v*c.y_m+u*v*d.y_m
    };
}

struct RasterResult {
    std::vector<double> mass;
    double outside_mass=0.0;
};

// Numerically push forward source-cell power as a distribution of rays.
// Each source pixel has constant irradiance, so subcell samples have
// equal shares of that pixel's normalized power. Target deposition is
// a histogram: no artificial bilinear blur at target pixel centers.
RasterResult forward_raster(const IrradianceGrid& source,
                            const IrradianceGrid& target,
                            const TransportMap& map,
                            std::size_t samples_per_axis=10) {
    const std::size_t n=source.width;
    require(source.height==n && target.width==n && target.height==n,
            "Forward raster requires equal square grids");
    require(map.mapped_vertices.size()==(n+1)*(n+1),
            "Invalid composed mesh vertex count");
    RasterResult out;
    out.mass.assign(n*n,0.0);
    const double source_sum=std::accumulate(
        source.values.begin(),source.values.end(),0.0);
    require(source_sum>0.0,"Zero source power");
    for(std::size_t y=0;y<n;++y) {
        for(std::size_t x=0;x<n;++x) {
            const double portion=source.values[y*n+x]/source_sum /
                static_cast<double>(samples_per_axis*samples_per_axis);
            for(std::size_t sy=0;sy<samples_per_axis;++sy) {
                for(std::size_t sx=0;sx<samples_per_axis;++sx) {
                    const double u=(sx+0.5)/samples_per_axis;
                    const double v=(sy+0.5)/samples_per_axis;
                    const auto p=mapped_subcell(map,x,y,u,v);
                    const double px=(p.x_m/target.physical_width_m+0.5)*n;
                    const double py=(p.y_m/target.physical_height_m+0.5)*n;
                    if (!std::isfinite(px)||!std::isfinite(py)||
                        px < -1e-8 || py < -1e-8 ||
                        px > n+1e-8 || py > n+1e-8) {
                        out.outside_mass+=portion;
                        continue;
                    }
                    const auto ix=std::min(n-1,static_cast<std::size_t>(
                        std::max(0.0,px)));
                    const auto iy=std::min(n-1,static_cast<std::size_t>(
                        std::max(0.0,py)));
                    out.mass[iy*n+ix]+=portion;
                }
            }
        }
    }
    return out;
}

double l1(const std::vector<double>& observed,
          const std::vector<double>& target) {
    require(observed.size()==target.size(),"Histogram sizes differ");
    const double total=std::accumulate(target.begin(),target.end(),0.0);
    require(total>0.0,"Zero target mass");
    double err=0.0;
    for(std::size_t i=0;i<target.size();++i)
        err+=std::abs(observed[i]-target[i]/total);
    return err;
}

void test_40_5_power_conservation() {
    constexpr std::size_t n=12;
    const auto rho=smooth_density(n);
    const auto s=grid(n,0.088,0.063,rho);
    const auto t=grid(n,0.25,0.20,rho);
    const auto m=compute_transport(s,t,solver_options());
    require(m.converged,"Identical distributions did not converge");
    const auto raster=forward_raster(s,t,m);
    const double captured=std::accumulate(raster.mass.begin(),
                                         raster.mass.end(),0.0);
    near(captured,1.0,1e-10,"Transport failed to conserve source power");
    near(raster.outside_mass,0.0,1e-10,"Rays escaped target domain");
    const double err=l1(raster.mass,t.values);
    std::cout << "    identical-profile histogram L1=" << err << '\n';
    require(err<0.08,"Identical source/target profiles lost fidelity");
}

void test_40_6_reconstructed_target() {
    constexpr std::size_t n=16;
    const auto sr=ramp_density(n,+0.45);
    const auto tr=ramp_density(n,-0.45);
    const auto s=grid(n,0.088,0.063,sr);
    const auto t=grid(n,0.25,0.20,tr);
    const auto m=compute_transport(s,t,solver_options());
    require(m.converged,"Nonuniform source-to-target solve failed");
    const auto projected=forward_raster(s,t,m,12);
    near(projected.outside_mass,0.0,1e-10,"Outside target domain");
    near(std::accumulate(projected.mass.begin(),projected.mass.end(),0.0),
         1.0,1e-10,"Nonuniform projection lost power");
    const double error=l1(projected.mass,t.values);
    const double source_total=std::accumulate(sr.begin(),sr.end(),0.0);
    std::vector<double> identity(sr.size());
    for(std::size_t i=0;i<sr.size();++i) identity[i]=sr[i]/source_total;
    const double baseline=l1(identity,tr); // No spatial redistribution.
    std::cout << "    target histogram L1=" << error
              << ", identity baseline L1=" << baseline << '\n';
    require(error<0.22,"Transported irradiance differs too much from target");
    require(error<baseline*0.80,
            "Transport failed to improve on identity baseline");
    // Local geometric validity of the composed physical map.
    for(std::size_t y=0;y<n;++y)
        for(std::size_t x=0;x<n;++x) {
            const auto& p=m.mapped_vertices;
            const double area=quad_area(p[vid(x,y,n)],p[vid(x+1,y,n)],
                p[vid(x,y+1,n)],p[vid(x+1,y+1,n)]);
            require(area>0.0,"Composed transport has a folded cell");
        }
}

void test_40_7_resolution_refinement() {
    constexpr double a=0.6;
    const Point2D p{0.37,0.43};
    auto error_at=[](std::size_t n,double a,Point2D p) {
        const auto sol=solve_to_uniform(ramp_density(n,a),n,solver_options());
        require(sol.converged,"Refinement solve did not converge");
        const auto q=evaluate_map(sol.map_to_uniform,p);
        return std::abs(q.x_m-exact_ramp_x(p.x_m,a)) +
               std::abs(q.y_m-p.y_m);
    };
    const double low=error_at(8,a,p);
    const double high=error_at(32,a,p);
    std::cout << "    analytic error 8x8=" << low
              << ", 32x32=" << high << '\n';
    require(high<0.012,"Refined map remains inaccurate");
    require(high<=low+0.002,
            "Refining the transport grid significantly worsened accuracy");
}

} // namespace

int main() {
    struct Test { const char* name; void(*fn)(); };
    const Test tests[] = {
        {"40.1 uniform identity",test_40_1_uniform_identity},
        {"40.2 mapped cell area / density",test_40_2_area_matches_density},
        {"40.3 analytic separable transport",test_40_3_analytic_1d_transport},
        {"40.4 inverse consistency",test_40_4_round_trip},
        {"40.5 normalized power conservation",test_40_5_power_conservation},
        {"40.6 target irradiance reconstruction",test_40_6_reconstructed_target},
        {"40.7 resolution refinement",test_40_7_resolution_refinement}
    };
    int passed=0;
    for(const auto& test:tests) {
        try {
            test.fn();
            std::cout << "PASS " << test.name << '\n';
            ++passed;
        } catch(const std::exception& e) {
            std::cerr << "FAIL " << test.name << ": " << e.what() << '\n';
        }
    }
    std::cout << passed << "/" << (sizeof(tests)/sizeof(tests[0]))
              << " tests passed\n";
    return passed == static_cast<int>(sizeof(tests)/sizeof(tests[0])) ? 0 : 1;
}
