#pragma once

#include "transport.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace caustics {

// Dimensionless unit-square source and destination coordinates; Point2D's
// legacy field names still say "_m" for compatibility.
struct GridMap2D {
    std::size_t cells_x = 0;
    std::size_t cells_y = 0;
    std::vector<Point2D> source_vertices;
    std::vector<Point2D> mapped_vertices;
};

// Strict, independent diagnostic: requires a regular source grid and a
// strictly positive bilinear Jacobian at all four corners of every cell.
// Call explicitly when inspecting folds; the reference-compatible BVH does
// not impose this global requirement.
void validate_map(const GridMap2D& map);

// Forward bilinear interpolation does not require globally invertible cells.
Point2D evaluate_map(const GridMap2D& map, Point2D p);

enum class MapValidationMode {
    ReferenceCompatible, // finite geometry, permit locally folded/overlapping quads
    Strict               // validate_map() before building the index
};

// Constructs a temporary index; fine for infrequent calls, not bulk mapping.
// Throws std::out_of_range when there is no inverse. For surface generation,
// use the reusable index and try_invert() instead.
Point2D invert_map(const GridMap2D& map, Point2D p);

class InverseMapIndex {
public:
    // density is optional, row-major input-cell density of cells_x*cells_y
    // elements, e.g. target irradiance. It is COPIED into the index.
    // When absent, mapped signed cell area serves as a density proxy.
    // Multiple inverse hits are resolved by highest density, not cell ID.
    explicit InverseMapIndex(
        const GridMap2D& map,
        MapValidationMode validation = MapValidationMode::ReferenceCompatible,
        const std::vector<double>* density = nullptr
    );
    ~InverseMapIndex();
    InverseMapIndex(InverseMapIndex&&) noexcept;
    InverseMapIndex& operator=(InverseMapIndex&&) noexcept;
    InverseMapIndex(const InverseMapIndex&) = delete;
    InverseMapIndex& operator=(const InverseMapIndex&) = delete;

    // Existing throwing API, preserving non-clamping default for callers.
    Point2D invert(Point2D p, bool clamp_to_unit_square = false) const;

    // Reference-style per-query inverse. Returns false when no mapped quad
    // contains the query; leaves `out` UNMODIFIED on failure. Reference
    // clamps inverse query coordinates to the unit square by default.
    // `matching_cells` optionally reports ambiguity (0 if none).
    bool try_invert(
        Point2D p,
        Point2D& out,
        bool clamp_to_unit_square = true,
        std::size_t* matching_cells = nullptr
    ) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Kept for existing callers; throws on individual inverse failures.
std::vector<Point2D> invert_map_batch(
    const GridMap2D& map,
    const std::vector<Point2D>& queries,
    bool clamp_to_unit_square = false
);

} // namespace caustics
