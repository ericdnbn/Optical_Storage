#include "ot_map.hpp"

#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace caustics {
namespace {

constexpr double kTolerance = 1e-10;

struct V2 { double x, y; };
V2 operator+(V2 a,V2 b) { return {a.x+b.x,a.y+b.y}; }
V2 operator-(V2 a,V2 b) { return {a.x-b.x,a.y-b.y}; }
V2 operator*(V2 a,double k) { return {a.x*k,a.y*k}; }
double cross(V2 a,V2 b) { return a.x*b.y-a.y*b.x; }
double dot(V2 a,V2 b) { return a.x*b.x+a.y*b.y; }
double norm2(V2 a) { return dot(a,a); }
V2 v2(Point2D p) { return {p.x_m,p.y_m}; }
Point2D p2(V2 v) { return {v.x,v.y}; }
bool finite(V2 v) { return std::isfinite(v.x)&&std::isfinite(v.y); }
std::size_t vid(std::size_t x,std::size_t y,std::size_t nx) {
    return y*(nx+1)+x;
}
void storage_check(const GridMap2D& map) {
    const auto max=std::numeric_limits<std::size_t>::max();
    if (!map.cells_x || !map.cells_y || map.cells_x==max ||
        map.cells_y==max || (map.cells_x+1)>max/(map.cells_y+1)) {
        throw std::invalid_argument("Invalid OT map dimensions");
    }
    const auto n=(map.cells_x+1)*(map.cells_y+1);
    if (map.source_vertices.size()!=n || map.mapped_vertices.size()!=n) {
        throw std::invalid_argument("Invalid OT map vertex storage");
    }
}
struct Quad { V2 a,b,c,d; }; // southwest, southeast, northwest, northeast
Quad quad_at(const GridMap2D& map,std::size_t x,std::size_t y) {
    return {v2(map.mapped_vertices[vid(x,y,map.cells_x)]),
            v2(map.mapped_vertices[vid(x+1,y,map.cells_x)]),
            v2(map.mapped_vertices[vid(x,y+1,map.cells_x)]),
            v2(map.mapped_vertices[vid(x+1,y+1,map.cells_x)])};
}
V2 bilinear(const Quad& q,double u,double v) {
    return q.a*((1-u)*(1-v))+q.b*(u*(1-v))+
           q.c*((1-u)*v)+q.d*(u*v);
}
double signed_quad_area(const Quad& q) {
    return 0.5*cross(q.d-q.a, q.c-q.b);
}
void quad_check(const Quad& q) {
    if (!finite(q.a)||!finite(q.b)||!finite(q.c)||!finite(q.d)) {
        throw std::invalid_argument("Nonfinite mapped vertex");
    }
    const V2 b=q.b-q.a, c=q.c-q.a, d=q.a-q.b-q.c+q.d;
    const double scale=std::max({norm2(b),norm2(c),norm2(d)});
    for (double det : {cross(b,c),cross(b,c+d),
                       cross(b+d,c),cross(b+d,c+d)}) {
        if (!(det>1e-12*scale)) {
            throw std::invalid_argument("Degenerate or folded OT quad");
        }
    }
}

// Analytic inverse of a bilinear quad, not a triangulated approximation.
bool invert_quad(const Quad& q,V2 position,double& out_u,double& out_v) {
    const V2 b=q.b-q.a,c=q.c-q.a,d=q.a-q.b-q.c+q.d;
    const V2 target=position-q.a;
    const double scale=std::max({norm2(b),norm2(c),norm2(d)});
    const double eps=1e-13*scale;
    const double A=-cross(b,d), B=cross(target,d)-cross(b,c),
                 C=cross(target,c);
    double roots[2]{};
    int root_count=0;
    if (std::abs(A)<=eps) {
        if (std::abs(B)<=eps) return false;
        roots[root_count++]=-C/B;
    } else {
        const double disc=B*B-4*A*C;
        if (disc< -eps*scale) return false;
        const double s=std::sqrt(std::max(0.0,disc));
        const double h=-0.5*(B+std::copysign(s,B));
        if (h!=0.0) {
            roots[root_count++]=h/A;
            roots[root_count++]=C/h;
        } else {
            roots[root_count++]=-B/(2*A);
        }
    }
    for (int i=0;i<root_count;++i) {
        double u=roots[i];
        if (!std::isfinite(u)||u< -kTolerance||u>1+kTolerance) continue;
        u=std::clamp(u,0.0,1.0);
        const V2 axis=c+d*u;
        if (!(norm2(axis)>eps)) continue;
        double v=dot(target-b*u,axis)/norm2(axis);
        if (!std::isfinite(v)||v< -kTolerance||v>1+kTolerance) continue;
        v=std::clamp(v,0.0,1.0);
        if (norm2(bilinear(q,u,v)-position)>
            1e-18*std::max(1.0,scale)) continue;
        out_u=u;
        out_v=v;
        return true;
    }
    return false;
}

struct Bounds {
    double xmin=std::numeric_limits<double>::infinity();
    double ymin=std::numeric_limits<double>::infinity();
    double xmax=-std::numeric_limits<double>::infinity();
    double ymax=-std::numeric_limits<double>::infinity();
    void add(V2 p) {
        xmin=std::min(xmin,p.x); ymin=std::min(ymin,p.y);
        xmax=std::max(xmax,p.x); ymax=std::max(ymax,p.y);
    }
    void merge(const Bounds& other) {
        add({other.xmin,other.ymin});
        add({other.xmax,other.ymax});
    }
    bool contains(V2 p) const {
        return p.x>=xmin-kTolerance && p.x<=xmax+kTolerance &&
               p.y>=ymin-kTolerance && p.y<=ymax+kTolerance;
    }
};
Bounds quad_bounds(const Quad& q) {
    Bounds bounds;
    bounds.add(q.a); bounds.add(q.b);
    bounds.add(q.c); bounds.add(q.d);
    return bounds;
}

} // namespace

void validate_map(const GridMap2D& map) {
    storage_check(map);
    for (std::size_t y=0;y<=map.cells_y;++y) {
        for (std::size_t x=0;x<=map.cells_x;++x) {
            const Point2D p=map.source_vertices[vid(x,y,map.cells_x)];
            if (!std::isfinite(p.x_m)||!std::isfinite(p.y_m)||
                std::abs(p.x_m-static_cast<double>(x)/map.cells_x)>kTolerance||
                std::abs(p.y_m-static_cast<double>(y)/map.cells_y)>kTolerance) {
                throw std::invalid_argument("Source vertices must form a unit-square grid");
            }
        }
    }
    for (std::size_t y=0;y<map.cells_y;++y)
        for (std::size_t x=0;x<map.cells_x;++x)
            quad_check(quad_at(map,x,y));
}

Point2D evaluate_map(const GridMap2D& map,Point2D p) {
    storage_check(map);
    if (!std::isfinite(p.x_m)||!std::isfinite(p.y_m)||
        p.x_m< -kTolerance||p.x_m>1+kTolerance||
        p.y_m< -kTolerance||p.y_m>1+kTolerance) {
        throw std::out_of_range("Point outside unit source domain");
    }
    const double fx=std::clamp(p.x_m,0.0,1.0)*map.cells_x;
    const double fy=std::clamp(p.y_m,0.0,1.0)*map.cells_y;
    const auto x=std::min(static_cast<std::size_t>(fx),map.cells_x-1);
    const auto y=std::min(static_cast<std::size_t>(fy),map.cells_y-1);
    const Quad q=quad_at(map,x,y);
    if (!finite(q.a) || !finite(q.b) || !finite(q.c) || !finite(q.d)) {
        throw std::invalid_argument("Nonfinite mapped vertex");
    }
    return p2(bilinear(q,fx-x,fy-y));
}

struct InverseMapIndex::Impl {
    struct Node {
        Bounds region;
        int left=-1,right=-1;
        std::size_t begin=0,end=0;
        bool leaf() const { return left<0; }
    };
    const GridMap2D* map;
    std::vector<Bounds> boxes;
    std::vector<double> cell_scores;
    std::vector<std::size_t> order;
    std::vector<Node> nodes;

    explicit Impl(const GridMap2D& source, MapValidationMode validation,
                  const std::vector<double>* density):map(&source) {
        storage_check(source);
        if (validation == MapValidationMode::Strict) {
            validate_map(source);
        } else {
            // Reference builds a BVH on the finite mapped mesh even when
            // some bilinear quads are compressed, folded, or overlapping.
            for (std::size_t y=0;y<=source.cells_y;++y) {
                for (std::size_t x=0;x<=source.cells_x;++x) {
                    const Point2D p=source.source_vertices[vid(x,y,source.cells_x)];
                    if (!std::isfinite(p.x_m) || !std::isfinite(p.y_m) ||
                        std::abs(p.x_m-static_cast<double>(x)/source.cells_x)>kTolerance ||
                        std::abs(p.y_m-static_cast<double>(y)/source.cells_y)>kTolerance) {
                        throw std::invalid_argument("Source vertices must form a unit-square grid");
                    }
                }
            }
            for (Point2D p : source.mapped_vertices) {
                if (!std::isfinite(p.x_m) || !std::isfinite(p.y_m)) {
                    throw std::invalid_argument("Nonfinite mapped vertex");
                }
            }
        }
        if (source.cells_x>std::numeric_limits<std::size_t>::max()/source.cells_y) {
            throw std::invalid_argument("OT map has too many cells");
        }
        const std::size_t count=source.cells_x*source.cells_y;
        if (count>static_cast<std::size_t>(std::numeric_limits<int>::max()/2)) {
            throw std::invalid_argument("OT spatial index exceeds supported size");
        }
        if (density && density->size()!=count) {
            throw std::invalid_argument("Inverse density must contain one value per mapped cell");
        }
        boxes.resize(count);
        cell_scores.resize(count);
        order.resize(count);
        std::iota(order.begin(),order.end(),0);
        for (std::size_t y=0;y<source.cells_y;++y) {
            for (std::size_t x=0;x<source.cells_x;++x) {
                const std::size_t c=y*source.cells_x+x;
                const Quad q=quad_at(source,x,y);
                boxes[c]=quad_bounds(q);
                const double score=density ? (*density)[c] :
                    std::max(0.0,signed_quad_area(q));
                if (!std::isfinite(score) || score<0.0) {
                    throw std::invalid_argument("Invalid inverse selection density");
                }
                cell_scores[c]=score;
            }
        }
        nodes.reserve(count*2);
        build(0,count,0);
    }

    int build(std::size_t begin,std::size_t end,int depth) {
        const int id=static_cast<int>(nodes.size());
        nodes.emplace_back();
        Bounds domain;
        Bounds centroid;
        for (std::size_t i=begin;i<end;++i) {
            const Bounds& b=boxes[order[i]];
            domain.merge(b);
            centroid.add({0.5*(b.xmin+b.xmax),0.5*(b.ymin+b.ymax)});
        }
        nodes[id].region=domain;
        nodes[id].begin=begin;
        nodes[id].end=end;
        if (end-begin<=4 || depth>=24) return id;
        const bool use_x=(centroid.xmax-centroid.xmin)>=
                          (centroid.ymax-centroid.ymin);
        const std::size_t pivot=begin+(end-begin)/2;
        auto key=[&](std::size_t i) {
            const Bounds& b=boxes[i];
            return use_x ? b.xmin+b.xmax : b.ymin+b.ymax;
        };
        std::nth_element(order.begin()+begin,order.begin()+pivot,
                         order.begin()+end,[&](std::size_t a,std::size_t b){
            const double ka=key(a),kb=key(b);
            return ka==kb ? a<b : ka<kb;
        });
        const int left=build(begin,pivot,depth+1);
        const int right=build(pivot,end,depth+1);
        nodes[id].left=left;
        nodes[id].right=right;
        return id;
    }

    bool search(V2 p, Point2D& result, std::size_t* matching_cells) const {
        // Query ALL overlapping cells, as in the reference's inv() path.
        // Its intended selection is the candidate with maximum density.
        std::array<int,64> stack{};
        int top=0;
        stack[top++]=0;
        std::size_t best=std::numeric_limits<std::size_t>::max();
        std::size_t hits=0;
        double best_u=0.0,best_v=0.0,best_score=-1.0;
        while (top) {
            const int i=stack[--top];
            const Node& node=nodes[i];
            if (!node.region.contains(p)) continue;
            if (node.leaf()) {
                for (std::size_t j=node.begin;j<node.end;++j) {
                    const std::size_t c=order[j];
                    if (!boxes[c].contains(p)) continue;
                    const std::size_t x=c%map->cells_x,y=c/map->cells_x;
                    double u=0.0,v=0.0;
                    if (invert_quad(quad_at(*map,x,y),p,u,v)) {
                        ++hits;
                        const double score=cell_scores[c];
                        if (score>best_score || (score==best_score && c<best)) {
                            best=c;
                            best_score=score;
                            best_u=u;
                            best_v=v;
                        }
                    }
                }
            } else {
                stack[top++]=node.left;
                stack[top++]=node.right;
            }
        }
        if (matching_cells) *matching_cells=hits;
        if (best==std::numeric_limits<std::size_t>::max()) return false;
        result={(static_cast<double>(best%map->cells_x)+best_u)/map->cells_x,
                (static_cast<double>(best/map->cells_x)+best_v)/map->cells_y};
        return true;
    }
};

InverseMapIndex::InverseMapIndex(const GridMap2D& map,
                                 MapValidationMode validation,
                                 const std::vector<double>* density)
    : impl_(std::make_unique<Impl>(map,validation,density)) {}
InverseMapIndex::~InverseMapIndex()=default;
InverseMapIndex::InverseMapIndex(InverseMapIndex&&) noexcept=default;
InverseMapIndex& InverseMapIndex::operator=(InverseMapIndex&&) noexcept=default;

bool InverseMapIndex::try_invert(Point2D p, Point2D& out,
                                bool clamp_unit,
                                std::size_t* matching_cells) const {
    if (matching_cells) *matching_cells=0;
    if (!std::isfinite(p.x_m)||!std::isfinite(p.y_m)) return false;
    if (clamp_unit) {
        p.x_m=std::clamp(p.x_m,0.0,1.0);
        p.y_m=std::clamp(p.y_m,0.0,1.0);
    }
    return impl_->search(v2(p),out,matching_cells);
}

Point2D InverseMapIndex::invert(Point2D p,bool clamp_unit) const {
    if (!std::isfinite(p.x_m)||!std::isfinite(p.y_m)) {
        throw std::invalid_argument("Nonfinite inverse OT query");
    }
    Point2D result;
    if (!try_invert(p,result,clamp_unit)) {
        throw std::out_of_range("Point has no preimage in mapped OT mesh");
    }
    return result;
}

Point2D invert_map(const GridMap2D& map,Point2D p) {
    InverseMapIndex index(map);
    return index.invert(p);
}
std::vector<Point2D> invert_map_batch(const GridMap2D& map,
                                      const std::vector<Point2D>& points,
                                      bool clamp_unit) {
    InverseMapIndex index(map);
    std::vector<Point2D> output;
    output.reserve(points.size());
    for (Point2D p : points) output.push_back(index.invert(p,clamp_unit));
    return output;
}

} // namespace caustics
