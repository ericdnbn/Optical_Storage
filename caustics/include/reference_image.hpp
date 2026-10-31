#pragma once

#include "transport.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace caustics {

// Unmodified 8-bit decoded raster in row-major, interleaved-channel order.
// The reference's two-dimensional CImg path reads channel 0 even for RGB.
struct ReferenceImage {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t channels = 0;
    std::vector<std::uint8_t> samples;
};

// Read an 8-bit PNG or JPEG file via the platform's libpng/libjpeg libraries.
// We deliberately do not apply gamma or color-management transforms.
// A PNG palette is expanded to RGB; alpha is discarded, as in the reference's
// first-channel sampling path.
ReferenceImage load_reference_image(const std::string& path);

// Density after the reference application's orientation and min/max scaling.
// Stored row-major. Width/height are in solver orientation, which swaps
// image dimensions (square images are required for reference parity).
struct ReferenceDensity {
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<double> values;
};

// Reproduces reference load_image -> rotate90ClockwiseAndFlipX ->
// scaleAndTranslate(...,0,1). Does NOT add a positivity floor, blur,
// gamma correction, or renormalize total mass.
ReferenceDensity prepare_reference_density(const ReferenceImage& image);

// Convert processed samples to our existing grid abstraction.
IrradianceGrid make_reference_irradiance_grid(
    const ReferenceDensity& density,
    double physical_width_m = 1.0,
    double physical_height_m = 1.0
);

} // namespace caustics
