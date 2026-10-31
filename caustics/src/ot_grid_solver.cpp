#include "ot_grid_solver.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#if defined(CAUSTICS_USE_CHOLMOD)
#include <Eigen/CholmodSupport>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace caustics {
namespace {

using Array = Eigen::VectorXd;
using Sparse = Eigen::SparseMatrix<double>;
using Pair = Eigen::Vector2d;

std::size_t vid(std::size_t x, std::size_t y, std::size_t n) {
    return y * (n + 1) + x;
}
std::size_t cid(std::size_t x, std::size_t y, std::size_t n) {
    return y * n + x;
}

struct GridOperators {
    std::size_t n;
    double h;
    double face_area;
    Sparse stiffness;

#if defined(CAUSTICS_USE_CHOLMOD)
    Eigen::CholmodSupernodalLLT<Sparse> factorization;
#else
    Eigen::SimplicialLDLT<Sparse> factorization;
#endif

    explicit GridOperators(std::size_t resolution)
        : n(resolution), h(1.0 / static_cast<double>(resolution)),
          face_area(h * h) {
        const auto cell_count = n * n;
        stiffness.resize(static_cast<Eigen::Index>(cell_count),
                         static_cast<Eigen::Index>(cell_count));
        std::vector<Eigen::Triplet<double>> entries;
        entries.reserve(5 * cell_count);

        // Four diagonal neighbors of each cell, with a mirrored
        // (zero-normal-derivative) boundary stencil.
        for (std::size_t y = 0; y < n; ++y) {
            for (std::size_t x = 0; x < n; ++x) {
                const auto i = static_cast<int>(cid(x, y, n));
                const auto xm = x ? x - 1 : x;
                const auto xp = x + 1 < n ? x + 1 : x;
                const auto ym = y ? y - 1 : y;
                const auto yp = y + 1 < n ? y + 1 : y;
                for (auto xx : {xm, xp}) {
                    for (auto yy : {ym, yp}) {
                        entries.emplace_back(i,
                            static_cast<int>(cid(xx, yy, n)), -0.5);
                    }
                }
                entries.emplace_back(i, i, 2.0);
            }
        }
        stiffness.setFromTriplets(entries.begin(), entries.end());
        // Potential is defined only up to an additive constant. Apply the
        // reference's strong, but finite, gauge penalty at cell zero.
        stiffness.coeffRef(0, 0) += 1.0e4 * std::abs(stiffness.coeff(0, 0));
        stiffness.makeCompressed();
        factorization.compute(stiffness);
        if (factorization.info() != Eigen::Success) {
            throw std::runtime_error("Could not factorize OT pseudo-Laplacian");
        }
    }

    Array solve_direction(const Array& residual) const {
        Array d = factorization.solve(residual);
        if (factorization.info() != Eigen::Success || !d.allFinite()) {
            throw std::runtime_error("OT pseudo-Laplacian solve failed");
        }
        d.array() -= d.mean();
        return d;
    }

    std::vector<Pair> vertex_gradient(const Array& potential) const {
        std::vector<Pair> grad((n + 1) * (n + 1), Pair::Zero());
        const double s = 0.5 * static_cast<double>(n);
        for (std::size_t y = 1; y < n; ++y) {
            for (std::size_t x = 1; x < n; ++x) {
                const double ll = potential[static_cast<Eigen::Index>(cid(x-1,y-1,n))];
                const double lr = potential[static_cast<Eigen::Index>(cid(x,y-1,n))];
                const double ul = potential[static_cast<Eigen::Index>(cid(x-1,y,n))];
                const double ur = potential[static_cast<Eigen::Index>(cid(x,y,n))];
                grad[vid(x,y,n)] = Pair(s * (lr+ur-ll-ul),
                                       s * (ul+ur-ll-lr));
            }
        }
        const double edge_scale = static_cast<double>(n);
        for (std::size_t k = 1; k < n; ++k) {
            grad[vid(k,0,n)].x() = edge_scale *
                (potential[static_cast<Eigen::Index>(cid(k,0,n))] -
                 potential[static_cast<Eigen::Index>(cid(k-1,0,n))]);
            grad[vid(k,n,n)].x() = edge_scale *
                (potential[static_cast<Eigen::Index>(cid(k,n-1,n))] -
                 potential[static_cast<Eigen::Index>(cid(k-1,n-1,n))]);
            grad[vid(0,k,n)].y() = edge_scale *
                (potential[static_cast<Eigen::Index>(cid(0,k,n))] -
                 potential[static_cast<Eigen::Index>(cid(0,k-1,n))]);
            grad[vid(n,k,n)].y() = edge_scale *
                (potential[static_cast<Eigen::Index>(cid(n-1,k,n))] -
                 potential[static_cast<Eigen::Index>(cid(n-1,k-1,n))]);
        }
        return grad;
    }

    // Signed area from the two quadrilateral diagonals. The derivative
    // of this expression under an affine potential step is quadratic.
    void residual(const std::vector<Pair>& grad,
                  const Array& target_density, Array& r) const {
        for (std::size_t y = 0; y < n; ++y) {
            for (std::size_t x = 0; x < n; ++x) {
                const auto a = grad[vid(x,y,n)];
                const auto b = grad[vid(x+1,y,n)];
                const auto c = grad[vid(x,y+1,n)];
                const auto d = grad[vid(x+1,y+1,n)];
                const Pair first = Pair(h,h) + d-a;
                const Pair second = Pair(-h,h) + c-b;
                const double area = 0.5 *
                    (first.x()*second.y() - first.y()*second.x());
                const Eigen::Index id = static_cast<Eigen::Index>(cid(x,y,n));
                r[id] = area - face_area * target_density[id];
            }
        }
    }

    void line_polynomial(const std::vector<Pair>& old_grad,
                         const std::vector<Pair>& dir_grad,
                         Array& a, Array& b) const {
        for (std::size_t y = 0; y < n; ++y) {
            for (std::size_t x = 0; x < n; ++x) {
                const auto p00=vid(x,y,n), p10=vid(x+1,y,n);
                const auto p01=vid(x,y+1,n), p11=vid(x+1,y+1,n);
                const Pair diag_a = Pair(h,h) + old_grad[p11]-old_grad[p00];
                const Pair diag_b = Pair(-h,h) + old_grad[p01]-old_grad[p10];
                const Pair delta_a = dir_grad[p11]-dir_grad[p00];
                const Pair delta_b = dir_grad[p01]-dir_grad[p10];
                const auto cross = [](Pair u, Pair v) {
                    return u.x()*v.y() - u.y()*v.x();
                };
                const auto i = static_cast<Eigen::Index>(cid(x,y,n));
                a[i] = 0.5 * cross(delta_a, delta_b);
                b[i] = 0.5 * (cross(delta_a, diag_b) + cross(diag_a, delta_b));
            }
        }
    }
};

// The reference minimizes the exact quartic squared-area residual
// along the search direction. This evaluates the stationary points
// of the quartic, using the same finite candidate interval.
double best_quartic_step(const Array& r, const Array& a,
                         const Array& b) {
    const std::array<double,5> c = {
        r.squaredNorm(),
        2.0*r.dot(b),
        b.squaredNorm()+2.0*r.dot(a),
        2.0*a.dot(b),
        a.squaredNorm()
    };
    const auto value = [&c](double t) {
        return c[0] + t*(c[1]+t*(c[2]+t*(c[3]+t*c[4])));
    };

    std::vector<double> candidates;
    const double d3 = 4.0*c[4], d2 = 3.0*c[3];
    const double d1 = 2.0*c[2], d0 = c[1];
    const double derivative_scale = std::max({
        std::abs(d0), std::abs(d1), std::abs(d2), std::abs(d3)
    });
    // IMPORTANT: a fixed absolute 1e-30 cutoff can interpret a nearly
    // linear derivative as quadratic, then suffer catastrophic cancellation.
    // Use a relative scale to determine polynomial degree instead.
    const double small = 1e-13 * derivative_scale;
    if (derivative_scale == 0.0) return 0.0;
    if (std::abs(d3) <= small) {
        if (std::abs(d2) <= small) {
            if (std::abs(d1) > small) candidates.push_back(-d0/d1);
        } else {
            const double delta = d1*d1-4.0*d2*d0;
            if (delta >= 0.0) {
                const double root = std::sqrt(delta);
                // Stable quadratic formula: compute the larger-magnitude
                // numerator first, then use the product of the roots.
                const double q = -0.5*(d1+std::copysign(root,d1));
                if (q != 0.0) {
                    candidates.push_back(q/d2);
                    candidates.push_back(d0/q);
                } else {
                    candidates.push_back(-d1/(2.0*d2));
                }
            }
        }
    } else {
        Eigen::Matrix3d companion = Eigen::Matrix3d::Zero();
        companion(1,0) = 1.0;
        companion(2,1) = 1.0;
        companion(0,2) = -d0/d3;
        companion(1,2) = -d1/d3;
        companion(2,2) = -d2/d3;
        Eigen::EigenSolver<Eigen::Matrix3d> eig(companion, false);
        for (int i=0;i<3;++i) {
            const auto root = eig.eigenvalues()[i];
            if (std::abs(root.imag()) < 1e-12*(1.0+std::abs(root.real()))) {
                candidates.push_back(root.real());
            }
        }
    }
    // Include safe trial points, choosing the lowest quartic objective.
    // Zero prevents an erroneous stationary root from increasing the cost.
    candidates.push_back(0.0);
    candidates.push_back(1.0);
    double best_t = 0.0;
    double best_cost = value(0.0);
    for (double t : candidates) {
        if (!std::isfinite(t) || t < -10.0 || t > 10.0) continue;
        const double cost = value(t);
        if (std::isfinite(cost) && cost < best_cost) {
            best_cost = cost;
            best_t = t;
        }
    }
    return best_t;
}

Array normalized_density(const std::vector<double>& values,
                         std::size_t n, const TransportOptions& opt) {
    const auto count = n*n;
    Array rho(static_cast<Eigen::Index>(count));
    if (values.size()!=count) {
        throw std::invalid_argument("OT density must contain N*N cells");
    }
    const double floor_fraction = opt.density_floor_fraction;
    if (!std::isfinite(floor_fraction) || floor_fraction < 0.0) {
        throw std::invalid_argument("Invalid density floor fraction");
    }
    double sum=0.0;
    for (std::size_t i=0;i<count;++i) {
        const double v=values[i];
        if (!std::isfinite(v) || v<0.0) {
            throw std::invalid_argument("OT density must be finite and nonnegative");
        }
        rho[static_cast<Eigen::Index>(i)]=v;
        sum+=v;
    }
    if (!std::isfinite(sum) || sum<=0.0) {
        throw std::invalid_argument("OT density has zero or nonfinite total");
    }
    rho *= static_cast<double>(count)/sum; // integral over unit square = 1
    // Optional extension only. Set floor=0 for exact reference input parity.
    if (floor_fraction>0.0) {
        rho.array() += floor_fraction;
        rho /= (1.0+floor_fraction);
    }
    const double ratio=opt.max_density_ratio;
    if (!(ratio>1.0) || std::isnan(ratio)) {
        throw std::invalid_argument("OT max_density_ratio must exceed one");
    }
    const double minimum=rho.minCoeff();
    const double maximum=rho.maxCoeff();
    const double additive=std::max(0.0,
        (maximum-ratio*minimum)/(ratio-1.0));
    if (std::isfinite(additive) && additive>0.0) {
        // Preserve total integral after adding the uniform background.
        rho.array() = (rho.array()+additive)/(1.0+additive);
    }
    return rho;
}

} // namespace

// A reference solver initializes and factorizes its grid once, then can
// solve more than one density on that same grid. One thread-local grid
// maintains that performance behavior without sharing mutable state.
namespace {
GridOperators& cached_grid(std::size_t n) {
    static thread_local std::unique_ptr<GridOperators> cache;
    if (!cache || cache->n != n) {
        cache = std::make_unique<GridOperators>(n);
    }
    return *cache;
}
} // namespace

GridOTResult solve_to_uniform(const std::vector<double>& density,
                              std::size_t n, const TransportOptions& opt) {
    if (n<2 || n>static_cast<std::size_t>(std::numeric_limits<int>::max()/n) ||
        opt.max_iterations==0 || !std::isfinite(opt.residual_threshold) ||
        opt.residual_threshold<=0.0) {
        throw std::invalid_argument("Invalid OT grid resolution/options");
    }
    const Eigen::Index count=static_cast<Eigen::Index>(n*n);
    const Array rho=normalized_density(density,n,opt);
    GridOperators& op=cached_grid(n);
    Array potential=Array::Zero(count);
    Array residual(count), previous_residual=Array::Zero(count);
    Array direction=Array::Zero(count);
    auto grad=op.vertex_gradient(potential);
    op.residual(grad,rho,residual);
    double error=residual.squaredNorm()/op.face_area;
    GridOTResult result;
    result.residual_history.push_back(error);
    double previous_alpha=0.0;

    while (result.iterations < opt.max_iterations &&
           error > opt.residual_threshold) {
        Array trial=op.solve_direction(residual);
        if (trial.norm() <= 2.0*std::numeric_limits<double>::min()) break;
        if (result.iterations == 0 || opt.beta==BetaMethod::Zero) {
            direction=trial;
        } else {
            const double epsilon=previous_alpha/2.0;
            const Array dr=residual-previous_residual;
            const double denom=dr.squaredNorm();
            double coefficient=0.0;
            if (denom>0.0 && epsilon!=0.0) {
                const auto shifted_grad=op.vertex_gradient(potential-epsilon*trial);
                Array shifted_residual(count);
                op.residual(shifted_grad,rho,shifted_residual);
                coefficient=(dr.dot(shifted_residual-residual)/denom)
                            *(previous_alpha/epsilon);
                if (!std::isfinite(coefficient)) coefficient=0.0;
                coefficient=std::max(-1.0,coefficient);
            }
            direction=trial+coefficient*direction;
        }
        const auto dir_grad=op.vertex_gradient(direction);
        Array a(count), b(count);
        op.line_polynomial(grad,dir_grad,a,b);
        const double alpha=best_quartic_step(residual,a,b);
        previous_residual=residual;
        potential.noalias() += alpha*direction;
        for (std::size_t j=0;j<grad.size();++j) {
            grad[j] += alpha*dir_grad[j];
        }
        residual.array() += alpha*b.array() + (alpha*alpha)*a.array();
        error=residual.squaredNorm()/op.face_area;
        if (!std::isfinite(error)) {
            throw std::runtime_error("OT optimization produced nonfinite residual");
        }
        result.residual_history.push_back(error);
        ++result.iterations;
        previous_alpha=alpha;
    }

    result.residual=error;
    result.converged=(error<=opt.residual_threshold);
    result.map_to_uniform.cells_x=n;
    result.map_to_uniform.cells_y=n;
    result.map_to_uniform.source_vertices.reserve((n+1)*(n+1));
    result.map_to_uniform.mapped_vertices.reserve((n+1)*(n+1));
    for (std::size_t y=0;y<=n;++y) {
        for (std::size_t x=0;x<=n;++x) {
            const Point2D p{static_cast<double>(x)/n,static_cast<double>(y)/n};
            result.map_to_uniform.source_vertices.push_back(p);
            result.map_to_uniform.mapped_vertices.push_back({
                p.x_m + grad[vid(x,y,n)].x(),
                p.y_m + grad[vid(x,y,n)].y()
            });
        }
    }
    return result;
}

} // namespace caustics
