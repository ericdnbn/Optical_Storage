
#include "ot_grid_solver.hpp"
#include "ot_map.hpp"
#include "transport.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

// Analytic-reference validation, not a comparison to the external upstream
// Instant Transport Maps implementation (no upstream executable is supplied).
namespace {
using namespace caustics;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
void near(double actual, double expected, double tol, const std::string& what) {
    require(std::isfinite(actual) && std::abs(actual-expected) <= tol,
            what + " (actual=" + std::to_string(actual) +
            ", expected=" + std::to_string(expected) + ")");
}
std::size_t vid(std::size_t x,std::size_t y,std::size_t n) {
    return y*(n+1)+x;
}
std::vector<double> ramp(std::size_t n,double a,double scale=1.) {
    std::vector<double> rho(n*n);
    for (std::size_t y=0;y<n;++y)
        for (std::size_t x=0;x<n;++x) {
            const double u=(static_cast<double>(x)+0.5)/n;
            rho[y*n+x]=scale*(1.0+a*(2*u-1));
        }
    return rho;
}
// For normalized 1D ramp density rho(u)=1+a(2u-1), its exact CDF.
double cdf(double u,double a) { return u+a*(u*u-u); }
// Independent monotone inverse of the exact CDF via bisection.
double inverse_cdf(double m,double a) {
    double lo=0.0,hi=1.0;
    for (int i=0;i<65;++i) {
        const double mid=0.5*(lo+hi);
        if (cdf(mid,a)<m) lo=mid;
        else hi=mid;
    }
    return 0.5*(lo+hi);
}
double area(Point2D a,Point2D b,Point2D c,Point2D d) {
    const double d1x=d.x_m-a.x_m,d1y=d.y_m-a.y_m;
    const double d2x=c.x_m-b.x_m,d2y=c.y_m-b.y_m;
    return 0.5*(d1x*d2y-d1y*d2x);
}
TransportOptions opts() {
    TransportOptions op;
    op.max_iterations=1500;
    op.residual_threshold=1e-7;
    op.density_floor_fraction=0.0;
    op.beta=BetaMethod::ConjugateJacobian;
    return op;
}
void test_uniform() {
    constexpr std::size_t n=20;
    auto rho=std::vector<double>(n*n,13.0);
    const auto s=solve_to_uniform(rho,n,opts());
    require(s.converged && s.iterations==0,"Uniform solution should be immediate");
    near(s.residual,0.0,1e-20,"Uniform residual");
    validate_map(s.map_to_uniform);
    for (std::size_t i=0;i<s.map_to_uniform.source_vertices.size();++i) {
        const auto a=s.map_to_uniform.source_vertices[i];
        const auto b=s.map_to_uniform.mapped_vertices[i];
        near(a.x_m,b.x_m,1e-12,"Uniform x");
        near(a.y_m,b.y_m,1e-12,"Uniform y");
    }
    std::cout << "44.1 identity and scale normalization PASS\n";
}
void test_analytic_ramp() {
    constexpr double a=0.55;
    constexpr std::size_t n=24;
    const auto rho=ramp(n,a,2.7);
    const auto s=solve_to_uniform(rho,n,opts());
    require(s.converged,"Ramp solver did not converge");
    require(s.residual_history.size()==s.iterations+1,"Residual history length");
    near(s.residual,s.residual_history.back(),1e-15,"Final residual history");
    validate_map(s.map_to_uniform);

    double max_dx=0.0,max_dy=0.0,sum_a=0.0,sum_r2=0.0;
    for (std::size_t y=0;y<=n;++y) {
        for (std::size_t x=0;x<=n;++x) {
            const auto p=s.map_to_uniform.mapped_vertices[vid(x,y,n)];
            const double u=static_cast<double>(x)/n;
            const double v=static_cast<double>(y)/n;
            max_dx=std::max(max_dx,std::abs(p.x_m-cdf(u,a)));
            max_dy=std::max(max_dy,std::abs(p.y_m-v));
        }
    }
    for (std::size_t y=0;y<n;++y) {
        for (std::size_t x=0;x<n;++x) {
            const auto& p=s.map_to_uniform.mapped_vertices;
            const double cell=area(p[vid(x,y,n)],p[vid(x+1,y,n)],
                                   p[vid(x,y+1,n)],p[vid(x+1,y+1,n)]);
            require(cell>0,"Folded cell");
            sum_a+=cell;
            const double expected=rho[y*n+x]/2.7/static_cast<double>(n*n);
            sum_r2+=(cell-expected)*(cell-expected);
        }
    }
    const double independently_computed_residual=sum_r2*static_cast<double>(n*n);
    std::cout << "44.2 ramp analytic max_dx=" << max_dx
              << " max_dy=" << max_dy
              << " solver_residual=" << s.residual
              << " independent_residual=" << independently_computed_residual << '\n';
    near(sum_a,1.0,1e-10,"Total mapped area");
    near(independently_computed_residual,s.residual,2e-12,"Independent area residual");
    require(max_dx<0.018 && max_dy<0.009,
            "Ramp disagrees with analytic mass CDF");
    std::cout << "44.2 analytic CDF and independent residual PASS\n";
}
void test_composed_transport() {
    constexpr std::size_t n=24;
    constexpr double a_source=0.4,a_target=-0.35;
    const IrradianceGrid source{n,n,0.088,0.063,ramp(n,a_source,4.)};
    const IrradianceGrid target{n,n,0.250,0.20,ramp(n,a_target,7.)};
    const auto m=compute_transport(source,target,opts());
    require(m.converged,"Composed transport failed to converge");
    require(m.source_solver.converged && m.target_solver.converged,
            "Invalid solver diagnostics");
    require(m.source_vertices.size()==(n+1)*(n+1),"Source mesh vertex count");
    require(m.mapped_vertices.size()==(n+1)*(n+1),"Target mesh vertex count");
    require(m.destinations.size()==n*n,"Destination count");
    double max_error=0.0,max_y_error=0.0;
    for (std::size_t y=0;y<=n;++y) {
        for (std::size_t x=0;x<=n;++x) {
            const double u=static_cast<double>(x)/n;
            const double v=static_cast<double>(y)/n;
            const double expected=inverse_cdf(cdf(u,a_source),a_target);
            const auto p=m.mapped_vertices[vid(x,y,n)];
            const double actual_u=p.x_m/target.physical_width_m+0.5;
            const double actual_v=p.y_m/target.physical_height_m+0.5;
            max_error=std::max(max_error,std::abs(actual_u-expected));
            max_y_error=std::max(max_y_error,std::abs(actual_v-v));
        }
    }
    for (std::size_t y=0;y<n;++y)
        for (std::size_t x=0;x<n;++x) {
            const auto& p=m.mapped_vertices;
            const auto a=p[vid(x,y,n)],b=p[vid(x+1,y,n)];
            const auto c=p[vid(x,y+1,n)],d=p[vid(x+1,y+1,n)];
            require(area(a,b,c,d)>0.0,"Folded composed cell");
            near(m.destinations[y*n+x].x_m,
                 (a.x_m+b.x_m+c.x_m+d.x_m)*0.25,1e-14,
                 "Composed center x");
            near(m.destinations[y*n+x].y_m,
                 (a.y_m+b.y_m+c.y_m+d.y_m)*0.25,1e-14,
                 "Composed center y");
        }
    std::cout << "44.3 source->target analytic max_du=" << max_error
              << " max_dv=" << max_y_error << '\n';
    require(max_error<0.035 && max_y_error<0.015,
            "Composed geometry disagrees with analytic reference");
    std::cout << "44.3 physical-coordinate composition PASS\n";
}
void test_density_floor() {
    constexpr std::size_t n=12;
    auto src=ramp(n,0.35);
    auto tgt=ramp(n,-0.25);
    TransportOptions op=opts();
    op.density_floor_fraction=0.05;
    const IrradianceGrid s{n,n,0.09,0.07,src};
    const IrradianceGrid t{n,n,0.12,0.10,tgt};
    const auto map=compute_transport(s,t,op);
    require(map.converged,"Density-floor transport did not converge");
    // With a uniform source, composed transport must be the inverse of
    // the direct target-to-uniform solve with IDENTICAL options.
    const IrradianceGrid uniform{n,n,0.09,0.07,std::vector<double>(n*n,1.0)};
    const auto composed=compute_transport(uniform,t,op);
    const auto direct=solve_to_uniform(tgt,n,op);
    require(direct.converged && composed.converged,"Floor parity solve failed");
    const InverseMapIndex inverse(direct.map_to_uniform);
    double max_delta=0.0;
    for (std::size_t y=0;y<=n;++y)
        for (std::size_t x=0;x<=n;++x) {
            const auto p=inverse.invert({static_cast<double>(x)/n,
                                         static_cast<double>(y)/n});
            const auto q=composed.mapped_vertices[vid(x,y,n)];
            max_delta=std::max({max_delta,
                std::abs(p.x_m-(q.x_m/t.physical_width_m+0.5)),
                std::abs(p.y_m-(q.y_m/t.physical_height_m+0.5))});
        }
    for (auto p:map.mapped_vertices)
        require(std::isfinite(p.x_m)&&std::isfinite(p.y_m),
                "Density floor produced invalid geometry");
    std::cout << "44.4 nonzero density-floor max_adapter_delta="
              << max_delta << '\n';
    require(max_delta<1e-11,"Adapter applied density floor differently from solver");
    std::cout << "44.4 single-application density-floor parity PASS\n";
}
} // namespace

int main() {
    try {
        std::cout << std::setprecision(10);
        test_uniform();
        test_analytic_ramp();
        test_composed_transport();
        test_density_floor();
        std::cout << "TEST 44 PASS (analytic reference; upstream parity unverified)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "TEST 44 FAIL: " << e.what() << '\n';
        return 1;
    }
}
