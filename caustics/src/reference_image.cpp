#include "reference_image.hpp"

#include <png.h>

extern "C" {
#include <jpeglib.h>
}

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace caustics {
namespace {

bool ends_with_case_insensitive(const std::string& str, const char* suffix) {
    const std::size_t n = std::strlen(suffix);
    if (str.size() < n) return false;
    for (std::size_t i = 0; i < n; ++i) {
        char c = str[str.size() - n + i];
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
        if (c != suffix[i]) return false;
    }
    return true;
}

ReferenceImage read_png(const std::string& path) {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_file(&image, path.c_str())) {
        throw std::runtime_error("PNG open failed: " + path);
    }

    // Explicit RGB: grayscale values are replicated; palette is expanded;
    // alpha is discarded. No gamma correction is requested.
    image.format = PNG_FORMAT_RGB;
    const png_alloc_size_t byte_count = PNG_IMAGE_SIZE(image);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(byte_count));
    if (!png_image_finish_read(&image, nullptr, bytes.data(), 0, nullptr)) {
        const std::string reason = image.message;
        png_image_free(&image);
        throw std::runtime_error("PNG decode failed: " + reason);
    }
    const auto width = static_cast<std::size_t>(image.width);
    const auto height = static_cast<std::size_t>(image.height);
    png_image_free(&image);
    return {width, height, 3, std::move(bytes)};
}

struct JpegError {
    jpeg_error_mgr base;
    jmp_buf jump;
    char message[JMSG_LENGTH_MAX];
};

void jpeg_error_exit(j_common_ptr info) {
    auto* error = reinterpret_cast<JpegError*>(info->err);
    (*info->err->format_message)(info, error->message);
    longjmp(error->jump, 1);
}

ReferenceImage read_jpeg(const std::string& path) {
    FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("JPEG open failed: " + path);

    jpeg_decompress_struct decoder{};
    JpegError error{};
    decoder.err = jpeg_std_error(&error.base);
    error.base.error_exit = jpeg_error_exit;
    error.message[0] = '\0';

    if (setjmp(error.jump)) {
        jpeg_destroy_decompress(&decoder);
        std::fclose(file);
        throw std::runtime_error(std::string("JPEG decode failed: ") + error.message);
    }

    jpeg_create_decompress(&decoder);
    jpeg_stdio_src(&decoder, file);
    jpeg_read_header(&decoder, TRUE);
    decoder.out_color_space = JCS_RGB;
    jpeg_start_decompress(&decoder);

    const auto width = static_cast<std::size_t>(decoder.output_width);
    const auto height = static_cast<std::size_t>(decoder.output_height);
    const auto channels = static_cast<std::size_t>(decoder.output_components);
    if (channels != 3 || height == 0 || width == 0 ||
        width > std::numeric_limits<std::size_t>::max() / channels / height) {
        jpeg_destroy_decompress(&decoder);
        std::fclose(file);
        throw std::runtime_error("Unsupported JPEG dimensions or colorspace");
    }

    std::vector<std::uint8_t> bytes(width * height * channels);
    while (decoder.output_scanline < decoder.output_height) {
        JSAMPROW row = bytes.data() +
            static_cast<std::size_t>(decoder.output_scanline) * width * channels;
        jpeg_read_scanlines(&decoder, &row, 1);
    }
    jpeg_finish_decompress(&decoder);
    jpeg_destroy_decompress(&decoder);
    std::fclose(file);
    return {width, height, channels, std::move(bytes)};
}

} // namespace

ReferenceImage load_reference_image(const std::string& path) {
    if (ends_with_case_insensitive(path, ".png")) return read_png(path);
    if (ends_with_case_insensitive(path, ".jpg") ||
        ends_with_case_insensitive(path, ".jpeg")) return read_jpeg(path);
    throw std::invalid_argument("Reference image loader supports PNG and JPEG files");
}

ReferenceDensity prepare_reference_density(const ReferenceImage& image) {
    if (image.width == 0 || image.height == 0 || image.channels == 0 ||
        image.width != image.height ||
        image.width > std::numeric_limits<std::size_t>::max() / image.height ||
        image.width * image.height >
            std::numeric_limits<std::size_t>::max() / image.channels ||
        image.samples.size() != image.width * image.height * image.channels) {
        throw std::invalid_argument("Invalid or non-square image for reference density");
    }

    const std::size_t width = image.width;
    const std::size_t height = image.height;
    ReferenceDensity out;
    out.width = height;
    out.height = width;
    out.values.resize(width * height);

    // Reference load_image(i,j) first takes channel 0 / 255.0.
    // Reference rotate90ClockwiseAndFlipX assigns rotated(j,rows-1-i)
    // = input(i,j). In row-major coordinates this is:
    //   new_x = height-1-old_y, new_y = old_x.
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const double value =
                static_cast<double>(image.samples[(y * width + x) * image.channels]) / 255.0;
            const std::size_t new_x = height - 1 - y;
            const std::size_t new_y = x;
            out.values[new_y * height + new_x] = value;
        }
    }

    const auto range = std::minmax_element(out.values.begin(), out.values.end());
    const double low = *range.first;
    const double high = *range.second;
    if (low == high) {
        std::fill(out.values.begin(), out.values.end(), 0.0);
    } else {
        const double inv_range = 1.0 / (high - low);
        for (double& v : out.values) v = (v - low) * inv_range;
    }
    return out;
}

IrradianceGrid make_reference_irradiance_grid(
    const ReferenceDensity& density,
    double physical_width_m,
    double physical_height_m
) {
    if (density.width == 0 || density.height == 0 ||
        density.width > std::numeric_limits<std::size_t>::max() / density.height ||
        density.values.size() != density.width * density.height ||
        !std::isfinite(physical_width_m) || !(physical_width_m > 0.0) ||
        !std::isfinite(physical_height_m) || !(physical_height_m > 0.0)) {
        throw std::invalid_argument("Invalid reference density or dimensions");
    }
    IrradianceGrid grid;
    grid.width = density.width;
    grid.height = density.height;
    grid.physical_width_m = physical_width_m;
    grid.physical_height_m = physical_height_m;
    grid.values = density.values;
    return grid;
}

} // namespace caustics
