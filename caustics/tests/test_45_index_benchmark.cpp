
#include "ot_map.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Correctness plus runtime cost of the reusable BVH versus calling the
// convenience invert_map() function, which rebuilds a BVH per query.
namespace {
using namespace caustics;
using Clock=std::chrono::steady_clock;
constexpr double kPi=3.14159265358979323846;
volatile double sink=0.0;

void require(bool ok,const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
GridMap2D make_map(std::size_t n) {
    GridMap2D map;
    map.cells_x=n; map.cells_y=n;
    map.source_vertices.reserve((n+1)*(n+1));
    map.mapped_vertices.reserve((n+1)*(n+1));
    for (std::size_t y=0;y<=n;++y) {
        for (std::size_t x=0;x<=n;++x) {
            const double u=static_cast<double>(x)/n;
            const double v=static_cast<double>(y)/n;
            map.source_vertices.push_back({u,v});
            map.mapped_vertices.push_back({
                u+0.12*u*(1.0-u)*std::sin(2*kPi*v),
                v+0.10*v*(1.0-v)*std::sin(2*kPi*u)
            });
        }
    }
    return map;
}
std::vector<Point2D> make_queries(const GridMap2D& map,std::size_t n) {
    std::vector<Point2D> points;
    points.reserve(n);
    for (std::size_t i=0;i<n;++i) {
        // Fixed deterministic off-grid queries, avoiding edge ambiguity.
        const double u=(static_cast<double>((i*7919u)%n)+0.23)/n;
        const double v=(static_cast<double>((i*6151u+179u)%n)+0.71)/n;
        points.push_back(evaluate_map(map,{u,v}));
    }
    return points;
}
template<class Action>
double milliseconds(Action&& fn) {
    const auto begin=Clock::now();
    fn();
    return std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
}
void small_parity_and_speed() {
    constexpr std::size_t n=40;
    const auto map=make_map(n);
    const auto queries=make_queries(map,160);
    std::vector<Point2D> old_results, fast_results;
    old_results.reserve(queries.size());fast_results.reserve(queries.size());
    double old_ms=milliseconds([&] {
        for (auto p:queries) old_results.push_back(invert_map(map,p));
    });
    InverseMapIndex index(map);
    const double fast_ms=milliseconds([&] {
        for (auto p:queries) fast_results.push_back(index.invert(p));
    });
    double max_error=0.0,round_trip_error=0.0;
    for (std::size_t i=0;i<queries.size();++i) {
        max_error=std::max({max_error,
            std::abs(old_results[i].x_m-fast_results[i].x_m),
            std::abs(old_results[i].y_m-fast_results[i].y_m)});
        const double expected_u=(static_cast<double>((i*7919u)%queries.size())+0.23)/queries.size();
        const double expected_v=(static_cast<double>((i*6151u+179u)%queries.size())+0.71)/queries.size();
        round_trip_error=std::max({round_trip_error,
            std::abs(fast_results[i].x_m-expected_u),
            std::abs(fast_results[i].y_m-expected_v)});
    }
    require(max_error<1e-10,"Cached BVH does not match convenience API");
    require(round_trip_error<1e-8,"Inverse results do not match original source points");
    // Exercise batch API against the same validated inverse results.
    const auto batch=invert_map_batch(map,queries);
    for (std::size_t i=0;i<batch.size();++i) {
        require(std::abs(batch[i].x_m-fast_results[i].x_m)<1e-10 &&
                std::abs(batch[i].y_m-fast_results[i].y_m)<1e-10,
                "Batch inverse mismatch");
        sink=sink+batch[i].x_m;
    }
    std::cout << "45.1 N=" << n << " queries=" << queries.size()
              << " standalone_ms=" << old_ms << " reusable_ms=" << fast_ms
              << " speedup=" << old_ms/std::max(fast_ms,1e-12)
              << "x max_difference=" << max_error
              << " max_round_trip_error=" << round_trip_error << '\n';
    std::cout << "45.1 reused-vs-rebuilt BVH numerical parity PASS\n";
}
void large_benchmark(std::size_t n,std::size_t query_count) {
    const auto map=make_map(n);
    const auto queries=make_queries(map,query_count);
    std::unique_ptr<InverseMapIndex> index;
    const double build_ms=milliseconds([&] {
        index=std::make_unique<InverseMapIndex>(map);
    });
    double max_round_trip=0.0;
    const double query_ms=milliseconds([&] {
        double local=0.0;
        for (std::size_t i=0;i<queries.size();++i) {
            const auto r=index->invert(queries[i]);
            const double u=(static_cast<double>((i*7919u)%query_count)+0.23)/query_count;
            const double v=(static_cast<double>((i*6151u+179u)%query_count)+0.71)/query_count;
            max_round_trip=std::max({max_round_trip,
                std::abs(r.x_m-u),std::abs(r.y_m-v)});
            local+=r.x_m+0.3*r.y_m;
        }
        sink=sink+local;
    });
    std::cout << "45.2 N=" << n << " cells=" << n*n
              << " queries=" << queries.size()
              << " index_build_ms=" << build_ms
              << " query_ms=" << query_ms
              << " max_round_trip=" << max_round_trip
              << " lookups_per_second=" << 1000.0*queries.size()/std::max(query_ms,1e-9)
              << '\n';
    require(max_round_trip<1e-8,"Large-grid round-trip inverse failed");
    require(std::isfinite(query_ms) && std::isfinite(build_ms),
            "Invalid benchmark timings");
    std::cout << "45.2 larger-grid BVH benchmark PASS\n";
}
} // namespace
int main(int argc,char**argv) {
    try {
        std::size_t resolution=256;
        std::size_t queries=20000;
        if (argc>=2) resolution=std::stoul(argv[1]);
        if (argc>=3) queries=std::stoul(argv[2]);
        if (argc>3 || resolution<2 || resolution>1024 ||
            queries==0 || queries>10000000) {
            throw std::invalid_argument(
                "Usage: test_45_index_benchmark [resolution 2..1024] [queries 1..10000000]");
        }
        std::cout << std::fixed << std::setprecision(5);
        small_parity_and_speed();
        large_benchmark(resolution,queries);
        std::cout << "TEST 45 PASS (timings are informational, no speed threshold)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "TEST 45 FAIL: " << e.what() << '\n';
        return 1;
    }
}
