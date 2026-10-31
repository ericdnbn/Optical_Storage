
#pragma once

#include "geometry.hpp"
#include "transport.hpp"

#include <cstddef>
#include <vector>

namespace caustics {

// First-pass design geometry: the exit surface is initially z = 0,
// and the target screen is z = projection_distance_m.
// Incoming rays are already inside the glass (after the flat entry face).
struct SurfaceNormalOptions {
    double projection_distance_m = 1.5;
    double n_glass = 1.4585;
    double n_air = 1.0;
    Vec3 incident_direction = {0.0, 0.0, 1.0};
};

struct SurfaceNormalField {
    std::size_t width = 0;   // Grid cells in x
    std::size_t height = 0;  // Grid cells in y

    // Row-major (width+1) * (height+1) vertex data.
    std::vector<Vec3> normals;
    std::vector<Vec3> outgoing_directions;
};

// Inverse Snell: find the unit interface normal from the incident
// medium toward the transmitted medium that sends incident -> outgoing.
// Throws if this forward-refraction geometry is physically impossible.
Vec3 inverse_refract_normal(
    const Vec3& incident,
    const Vec3& outgoing,
    double n_incident,
    double n_transmitted
);

// Compute desired glass-to-air exit-surface normals, one per transport
// vertex, assuming the surface initially lies in z = 0.
SurfaceNormalField compute_surface_normals(
    const TransportMap& transport,
    const SurfaceNormalOptions& options = {}
);

} // namespace caustics
