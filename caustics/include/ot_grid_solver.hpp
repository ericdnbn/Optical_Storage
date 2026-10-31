#pragma once

#include "ot_map.hpp"
#include "transport.hpp"

#include <cstddef>
#include <vector>

namespace caustics {

// Discrete cell-density -> uniform-area map computed with the
// instant-transport-maps potential formulation.
struct GridOTResult {
    GridMap2D map_to_uniform;
    std::size_t iterations = 0;
    double residual = 0.0; // sum(cell_area - density/N^2)^2 / (1/N^2)
    bool converged = false;
    std::vector<double> residual_history;
};

// Density is row-major, N-by-N cell-centered data. Source and destination
// vertex coordinates are dimensionless in [0,1]^2. The optional density
// floor is controlled by TransportOptions; for reference parity set it to 0.
GridOTResult solve_to_uniform(
    const std::vector<double>& cell_density,
    std::size_t cells_per_axis,
    const TransportOptions& options = {}
);

} // namespace caustics
