#pragma once

#include "surface_reconstruction.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace caustics {

// All values in this API are meters. Export writers convert to the
// requested file units. STL has no standardized unit field; the caller
// must preserve the chosen units in the downstream CAD workflow.
enum class ExportUnit { Meters, Millimeters };

struct ExportMesh {
    std::vector<Vec3> vertices_m;
    std::vector<std::array<std::size_t, 3>> triangles;
    bool solid = false;
};

struct MeshExportOptions {
    // Preferred plate thickness (meters), NOT a hard ceiling.
    // 0.0 means automatically choose the thinnest solid that preserves the
    // optimized relief and the backing allowance below. When positive,
    // the exporter expands it as necessary instead of changing the relief.
    double total_thickness_m = 0.0;
    // Flat-entrance-face backing allowance. This is a configurable geometric
    // allowance, NOT a verified fabrication or strength requirement.
    double minimum_remaining_thickness_m = 0.0005;
    // Optional full outside footprint, measured from (0,0) to (width,height).
    // Zero means: export only the reconstructed mesh's actual XY footprint.
    // When supplied, both must be positive. Adds a nonoptical perimeter collar
    // if the reconstructed surface is inset on all four sides.
    double nominal_width_m = 0.0;
    double nominal_height_m = 0.0;
};

struct MeshDiagnostics {
    Vec3 min_m{0.0,0.0,0.0};
    Vec3 max_m{0.0,0.0,0.0};
    double relief_m = 0.0;
    double minimum_thickness_m = 0.0;
    double signed_volume_m3 = 0.0;
    std::size_t boundary_edges = 0;
    std::size_t nonmanifold_edges = 0;
    std::size_t inconsistent_winding_edges = 0;
    bool watertight = false;
};

// Preserve original optimized coordinates, including the unconstrained Z gauge.
ExportMesh make_surface_export(const ReconstructedSurface& surface);

// Construct a closed solid with a flat z=0 entrance face and an optimized
// exit face whose MAX z equals the *actual* total thickness, defined as
// max(options.total_thickness_m, surface relief + backing allowance).
// A zero preferred thickness selects the minimum geometric thickness.
// Relative relief is preserved exactly; no squeezing/stretching and no
// rejection merely because the surface needs more glass than preferred.
// Optional collar reaches the full nominal footprint, but is NOT optically
// optimized and should not be treated as usable aperture.
ExportMesh make_solid_export(const ReconstructedSurface& surface,
                             const MeshExportOptions& options = {});

MeshDiagnostics inspect_mesh(const ExportMesh& mesh);
void validate_export_mesh(const ExportMesh& mesh);

void write_obj(const std::string& path, const ExportMesh& mesh,
               ExportUnit units = ExportUnit::Millimeters);
void write_binary_stl(const std::string& path, const ExportMesh& mesh,
                      ExportUnit units = ExportUnit::Millimeters);

}  // namespace caustics
