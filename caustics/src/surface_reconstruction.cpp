#include "surface_reconstruction.hpp"

#include <ceres/ceres.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace caustics {
namespace {

using Triangle = std::array<std::size_t, 3>;
using Vertex = std::array<double, 3>;
using Edge = std::pair<std::size_t, std::size_t>;

Vec3 cross3(const Vec3& a, const Vec3& b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}

bool finite3(const Vec3& p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

std::size_t id(std::size_t x, std::size_t y, std::size_t columns) {
    return y * columns + x;
}

double cotangent_at(const Vec3& i, const Vec3& j, const Vec3& k) {
    const Vec3 a = i-k;
    const Vec3 b = j-k;
    const double area2 = norm(cross3(a,b));
    if (!(area2 > 0.0) || !std::isfinite(area2)) {
        throw std::invalid_argument("Degenerate original mesh triangle");
    }
    return dot(a,b) / area2;
}

struct Neighborhoods {
    std::vector<std::vector<std::size_t>> neighbors;
    // Local indices into neighbors[v], in positive-Z winding.
    std::vector<std::vector<std::array<std::size_t,2>>> face_pairs;
    std::vector<std::vector<double>> cot_weights;
};

Neighborhoods build_neighborhoods(
    const std::vector<Vec3>& original,
    const std::vector<Triangle>& triangles
) {
    const std::size_t count = original.size();
    std::vector<std::set<std::size_t>> adjacency(count);
    std::vector<std::vector<Edge>> incident(count);
    std::map<Edge, std::vector<double>> opposite_cots;

    for (const Triangle& t : triangles) {
        const auto a=t[0], b=t[1], c=t[2];
        adjacency[a].insert(b); adjacency[a].insert(c);
        adjacency[b].insert(a); adjacency[b].insert(c);
        adjacency[c].insert(a); adjacency[c].insert(b);
        incident[a].emplace_back(b,c);
        incident[b].emplace_back(c,a);
        incident[c].emplace_back(a,b);

        auto add_cot = [&](std::size_t i, std::size_t j, std::size_t k) {
            opposite_cots[std::minmax(i,j)].push_back(
                cotangent_at(original[i], original[j], original[k])
            );
        };
        add_cot(a,b,c);
        add_cot(b,c,a);
        add_cot(c,a,b);
    }

    Neighborhoods out;
    out.neighbors.resize(count);
    out.face_pairs.resize(count);
    out.cot_weights.resize(count);

    for (std::size_t v=0; v<count; ++v) {
        auto& neighbors=out.neighbors[v];
        neighbors.assign(adjacency[v].begin(), adjacency[v].end());
        std::map<std::size_t,std::size_t> local_index;
        for (std::size_t k=0; k<neighbors.size(); ++k) {
            local_index[neighbors[k]]=k;
        }
        for (const Edge& face : incident[v]) {
            out.face_pairs[v].push_back({
                local_index.at(face.first), local_index.at(face.second)
            });
        }
        for (std::size_t j : neighbors) {
            const auto& cots=opposite_cots.at(std::minmax(v,j));
            if (cots.size()!=1 && cots.size()!=2) {
                throw std::invalid_argument("Nonmanifold triangulation");
            }
            // Exactly the reference boundary/interior cotangent rule:
            // one cotangent on a boundary edge, average of two otherwise.
            out.cot_weights[v].push_back(
                cots.size()==1 ? cots[0] : 0.5*(cots[0]+cots[1])
            );
        }
    }
    return out;
}

struct NormalCost {
    std::vector<std::array<std::size_t,2>> faces;
    Vec3 wanted;
    double weight;

    template<class T>
    bool operator()(T const* const* p, T* r) const {
        T accum[3]={T(0),T(0),T(0)};
        for (const auto& f : faces) {
            T a[3],b[3],a2=T(0),b2=T(0);
            for (int d=0;d<3;++d) {
                a[d]=p[f[0]+1][d]-p[0][d];
                b[d]=p[f[1]+1][d]-p[0][d];
                a2+=a[d]*a[d];
                b2+=b[d]*b[d];
            }
            using std::sqrt;
            using std::acos;
            const T ia=T(1)/sqrt(a2);
            const T ib=T(1)/sqrt(b2);
            for (int d=0;d<3;++d) {
                a[d]*=ia;
                b[d]*=ib;
            }
            // Match the reference's angle-weighted cross products,
            // reflected into our +Z propagation convention.
            const T theta=acos(a[0]*b[0]+a[1]*b[1]+a[2]*b[2]);
            accum[0]+=(a[1]*b[2]-a[2]*b[1])*theta;
            accum[1]+=(a[2]*b[0]-a[0]*b[2])*theta;
            accum[2]+=(a[0]*b[1]-a[1]*b[0])*theta;
        }
        using std::sqrt;
        const T inv=T(1)/sqrt(
            accum[0]*accum[0]+accum[1]*accum[1]+accum[2]*accum[2]
        );
        r[0]=T(weight)*(accum[0]*inv-T(wanted.x));
        r[1]=T(weight)*(accum[1]*inv-T(wanted.y));
        r[2]=T(weight)*(accum[2]*inv-T(wanted.z));
        return true;
    }
};

struct LaplacianCost {
    std::vector<double> weights;
    double weight;

    template<class T>
    bool operator()(T const* const* p, T* r) const {
        T z=T(0);
        for (std::size_t k=0;k<weights.size();++k) {
            z+=T(weights[k])*(p[k+1][2]-p[0][2]);
        }
        r[0]=T(0);
        r[1]=T(0);
        r[2]=T(weight)*z;
        return true;
    }
};

struct DirectionCost {
    double original_x, original_y, weight;
    template<class T>
    bool operator()(const T* const p, T* r) const {
        r[0]=T(weight)*(p[0]-T(original_x));
        r[1]=T(weight)*(p[1]-T(original_y));
        r[2]=T(0);
        return true;
    }
};

Vec3 diagnostic_vertex_normal(
    std::size_t v,
    const std::vector<Vec3>& vertices,
    const Neighborhoods& g
) {
    Vec3 sum{0,0,0};
    for (const auto& f : g.face_pairs[v]) {
        Vec3 a=normalized(vertices[g.neighbors[v][f[0]]]-vertices[v]);
        Vec3 b=normalized(vertices[g.neighbors[v][f[1]]]-vertices[v]);
        const double angle=std::acos(std::clamp(dot(a,b),-1.0,1.0));
        sum=sum+cross3(a,b)*angle;
    }
    return normalized(sum);
}

void check_options(const SurfaceReconstructionOptions& o) {
    if (!o.max_iterations ||
        o.max_iterations>static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        o.num_threads<1 ||
        !std::isfinite(o.coordinate_unit_m) || o.coordinate_unit_m<0 ||
        !std::isfinite(o.normal_weight) || !(o.normal_weight>0) ||
        !std::isfinite(o.regularization_weight) || o.regularization_weight<0 ||
        !std::isfinite(o.directional_weight) || !(o.directional_weight>0) ||
        !std::isfinite(o.boundary_direction_multiplier) ||
        !(o.boundary_direction_multiplier>0)) {
        throw std::invalid_argument("Invalid surface reconstruction options");
    }
}

} // namespace

struct SurfaceReconstructionSolver::Impl {
    std::size_t columns, rows;
    SurfaceReconstructionOptions options;
    std::vector<Vec3> original_unit;
    std::vector<Triangle> triangles;
    Neighborhoods neighborhoods;
    double origin_x, origin_y, unit_m;

    Impl(
        std::size_t c, std::size_t r,
        const std::vector<Vec3>& original,
        const SurfaceReconstructionOptions& opts
    ) : columns(c), rows(r), options(opts),
        origin_x(0), origin_y(0), unit_m(0) {
        check_options(options);
        if (c<2 || r<2 || c>std::numeric_limits<std::size_t>::max()/r ||
            original.size()!=c*r) {
            throw std::invalid_argument("Invalid reference mesh dimensions");
        }
        for (const Vec3& v : original) {
            if (!finite3(v)) {
                throw std::invalid_argument("Nonfinite reference mesh vertex");
            }
        }
        const double dx=original[id(1,0,c)].x-original[0].x;
        const double dy=original[id(0,1,c)].y-original[0].y;
        if (!(dx>0) || !(dy>0)) {
            throw std::invalid_argument("Reference mesh must be an ascending XY grid");
        }
        unit_m=options.coordinate_unit_m>0
            ? options.coordinate_unit_m
            : (c-1)*dx;
        origin_x=original[0].x;
        origin_y=original[0].y;
        if (!(unit_m>0) || !std::isfinite(unit_m)) {
            throw std::invalid_argument("Invalid reference mesh width");
        }
        const double tol=1e-7*std::max(dx,dy);
        original_unit.reserve(c*r);
        for (std::size_t y=0;y<r;++y) {
            for (std::size_t x=0;x<c;++x) {
                const Vec3& p=original[id(x,y,c)];
                if (std::abs(p.x-(origin_x+x*dx))>tol ||
                    std::abs(p.y-(origin_y+y*dy))>tol ||
                    std::abs(p.z-original[0].z)>tol) {
                    throw std::invalid_argument("Reference mesh must be regular and flat");
                }
                original_unit.push_back({
                    (p.x-origin_x)/unit_m,
                    (p.y-origin_y)/unit_m,
                    p.z/unit_m
                });
            }
        }
        triangles.reserve(2*(c-1)*(r-1));
        for (std::size_t y=0;y+1<r;++y) {
            for (std::size_t x=0;x+1<c;++x) {
                const auto a=id(x,y,c),b=id(x+1,y,c);
                const auto d=id(x+1,y+1,c),e=id(x,y+1,c);
                triangles.push_back({a,b,e});
                triangles.push_back({e,b,d});
            }
        }
        neighborhoods=build_neighborhoods(original_unit, triangles);
    }

    ReconstructedSurface solve(
        const std::vector<Vec3>& current,
        const std::vector<Vec3>& normals
    ) const {
        const std::size_t n=columns*rows;
        if (current.size()!=n || normals.size()!=n) {
            throw std::invalid_argument("Current mesh / normals size mismatch");
        }
        std::vector<Vertex> xyz(n);
        for (std::size_t i=0;i<n;++i) {
            if (!finite3(current[i]) || !finite3(normals[i]) ||
                !(norm(normals[i])>0) || !(normals[i].z>0)) {
                throw std::invalid_argument("Invalid current vertex or +Z normal");
            }
            xyz[i]={
                (current[i].x-origin_x)/unit_m,
                (current[i].y-origin_y)/unit_m,
                current[i].z/unit_m
            };
        }

        ceres::Problem problem;
        for (std::size_t i=0;i<n;++i) {
            std::vector<double*> blocks;
            blocks.reserve(neighborhoods.neighbors[i].size()+1);
            blocks.push_back(xyz[i].data());
            for (std::size_t neighbor : neighborhoods.neighbors[i]) {
                blocks.push_back(xyz[neighbor].data());
            }
            const std::size_t x=i%columns,y=i/columns;
            const bool boundary=x==0 || y==0 || x+1==columns || y+1==rows;
            const double dw=options.directional_weight*(
                boundary ? options.boundary_direction_multiplier : 1.0
            );
            problem.AddResidualBlock(
                new ceres::AutoDiffCostFunction<DirectionCost,3,3>(
                    new DirectionCost{
                        original_unit[i].x,original_unit[i].y,dw
                    }
                ), nullptr, xyz[i].data()
            );
            if (!boundary) {
                auto* cost=new ceres::DynamicAutoDiffCostFunction<NormalCost,4>(
                    new NormalCost{
                        neighborhoods.face_pairs[i],
                        normalized(normals[i]),
                        options.normal_weight
                    }
                );
                for (std::size_t k=0;k<blocks.size();++k) cost->AddParameterBlock(3);
                cost->SetNumResiduals(3);
                problem.AddResidualBlock(cost,nullptr,blocks);
            }
            if (options.regularization_weight>0) {
                auto* cost=new ceres::DynamicAutoDiffCostFunction<LaplacianCost,4>(
                    new LaplacianCost{
                        neighborhoods.cot_weights[i],
                        options.regularization_weight
                    }
                );
                for (std::size_t k=0;k<blocks.size();++k) cost->AddParameterBlock(3);
                cost->SetNumResiduals(3);
                problem.AddResidualBlock(cost,nullptr,blocks);
            }
        }

        ceres::Solver::Options solver;
        solver.max_num_iterations=static_cast<int>(options.max_iterations);
        solver.linear_solver_type=ceres::ITERATIVE_SCHUR;
        solver.dense_linear_algebra_library_type=ceres::LAPACK;
        solver.num_threads=options.num_threads;
        solver.minimizer_progress_to_stdout=options.verbose;
        ceres::Solver::Summary summary;
        ceres::Solve(solver,&problem,&summary);
        if (!summary.IsSolutionUsable()) {
            throw std::runtime_error("Ceres reconstruction failed: "+summary.BriefReport());
        }

        ReconstructedSurface result;
        result.width=columns-1;
        result.height=rows-1;
        result.triangles=triangles;
        result.vertices.reserve(n);
        std::vector<Vec3> dimensionless;
        dimensionless.reserve(n);
        for (const Vertex& p : xyz) {
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
                throw std::runtime_error("Nonfinite optimized mesh vertex");
            }
            dimensionless.push_back({p[0],p[1],p[2]});
            result.vertices.push_back({
                origin_x+unit_m*p[0],
                origin_y+unit_m*p[1],
                unit_m*p[2]
            });
        }
        double sum_squared=0.0;
        std::size_t interior_count=0;
        for (std::size_t y=1;y+1<rows;++y) {
            for (std::size_t x=1;x+1<columns;++x) {
                const std::size_t i=id(x,y,columns);
                const Vec3 delta=diagnostic_vertex_normal(
                    i,dimensionless,neighborhoods
                )-normalized(normals[i]);
                sum_squared+=dot(delta,delta);
                ++interior_count;
            }
        }
        result.normal_rmse=interior_count
            ? std::sqrt(sum_squared/interior_count) : 0.0;
        result.iterations=summary.iterations.empty() ? 0 : summary.iterations.size()-1;
        result.converged=summary.termination_type==ceres::CONVERGENCE;
        result.solver_report=summary.BriefReport();
        return result;
    }
};

SurfaceReconstructionSolver::SurfaceReconstructionSolver(
    std::size_t vertex_columns,
    std::size_t vertex_rows,
    const std::vector<Vec3>& original_vertices,
    const SurfaceReconstructionOptions& options
) : impl_(std::make_unique<Impl>(
        vertex_columns,vertex_rows,original_vertices,options
    )) {}

SurfaceReconstructionSolver::~SurfaceReconstructionSolver()=default;
SurfaceReconstructionSolver::SurfaceReconstructionSolver(
    SurfaceReconstructionSolver&&
) noexcept=default;
SurfaceReconstructionSolver& SurfaceReconstructionSolver::operator=(
    SurfaceReconstructionSolver&&
) noexcept=default;

ReconstructedSurface SurfaceReconstructionSolver::solve(
    const std::vector<Vec3>& current_vertices,
    const std::vector<Vec3>& desired_normals
) const {
    return impl_->solve(current_vertices,desired_normals);
}

ReconstructedSurface reconstruct_surface(
    const TransportMap& transport,
    const SurfaceNormalField& desired_normals,
    const SurfaceReconstructionOptions& options
) {
    const std::size_t nx=transport.source_width;
    const std::size_t ny=transport.source_height;
    const std::size_t max=std::numeric_limits<std::size_t>::max();
    if (!nx || !ny || nx==max || ny==max || nx+1>max/(ny+1)) {
        throw std::invalid_argument("Invalid transport grid dimensions");
    }
    const std::size_t n=(nx+1)*(ny+1);
    if (transport.source_vertices.size()!=n ||
        desired_normals.width!=nx || desired_normals.height!=ny ||
        desired_normals.normals.size()!=n) {
        throw std::invalid_argument("Transport / normal field dimensions differ");
    }
    std::vector<Vec3> flat;
    flat.reserve(n);
    for (const auto& p : transport.source_vertices) {
        flat.push_back({p.x_m,p.y_m,0.0});
    }
    SurfaceReconstructionSolver solver(nx+1,ny+1,flat,options);
    return solver.solve(flat,desired_normals.normals);
}

} // namespace caustics
