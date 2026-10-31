
#pragma once

#include <cstddef>
#include <limits>
#include <vector>

namespace caustics {

// Row-major irradiance samples (W/m^2) on a centered physical plane.
struct IrradianceGrid {
    std::size_t width = 0;
    std::size_t height = 0;
    double physical_width_m = 0.0;
    double physical_height_m = 0.0;
    std::vector<double> values;

    void validate() const;
};

struct Point2D {
    double x_m = 0.0;
    double y_m = 0.0;
};

enum class BetaMethod {
    Zero,
    ConjugateJacobian
};

struct TransportOptions {
    std::size_t max_iterations = 1000;
    double residual_threshold = 1e-7;
    BetaMethod beta = BetaMethod::ConjugateJacobian;
    double max_density_ratio = std::numeric_limits<double>::max();

    // Clamp each irradiance sample to at least this fraction of
    // its grid's mean irradiance. Nonzero flooring changes the target.
    double density_floor_fraction = 0.0;
};

struct SolverDiagnostics {
    std::size_t iterations = 0;
    double residual = 0.0;
    bool converged = false;
};

// Vertex arrays are (source_width+1) * (source_height+1), row-major.
// All stored coordinates are meters; vertices describe a piecewise
// bilinear map from the source plane to the target plane.
struct TransportMap {
    std::size_t source_width = 0;
    std::size_t source_height = 0;
    std::vector<Point2D> source_vertices;
    std::vector<Point2D> mapped_vertices;

    // Mapped source pixel centers, in row-major order.
    std::vector<Point2D> destinations;

    SolverDiagnostics source_solver;
    SolverDiagnostics target_solver;
    bool converged = false;
};

// Map source irradiance to target irradiance using two maps to
// uniform density and inverse composition. Both sampled grids must
// currently be square and have the same resolution. Physical plane
// dimensions can differ, but normalized-square OT is not generally
// optimal under anisotropic physical (rectangular) scaling.
//
// Source and target mass are independently normalized; this is a
// redistribution map, not a power-efficiency or optical-loss model.
TransportMap compute_transport(
    const IrradianceGrid& source,
    const IrradianceGrid& target,
    const TransportOptions& options = {}
);

}  // namespace caustics
