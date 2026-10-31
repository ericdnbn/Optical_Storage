
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace caustics {

// Three-dimensional vector.
struct Vec3 {
    double x, y, z;

    Vec3 operator+(const Vec3& b) const {
        return {x + b.x, y + b.y, z + b.z};
    }

    Vec3 operator-(const Vec3& b) const {
        return {x - b.x, y - b.y, z - b.z};
    }

    Vec3 operator*(double s) const {
        return {x * s, y * s, z * s};
    }

    Vec3 operator/(double s) const {
        if (s == 0.0)
            throw std::invalid_argument("Cannot divide vector by zero");

        return {x / s, y / s, z / s};
    }
};

// Vector dot product.
inline double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

// Vector magnitude.
inline double norm(const Vec3& v) {
    return std::sqrt(dot(v, v));
}

// Return a unit-length vector.
inline Vec3 normalized(const Vec3& v) {
    const double length = norm(v);

    if (!(length > 0.0) || !std::isfinite(length)) {
        throw std::invalid_argument(
            "Cannot normalize a zero or non-finite vector"
        );
    }

    return v / length;
}

/*
 * Calculate refraction using Snell's law.
 *
 * incident:
 *   Unit direction of the incoming ray, pointing toward the interface.
 *
 * interface_normal:
 *   Normal pointing from the incident medium into the transmitted medium.
 *
 * n_incident:
 *   Refractive index of the incident medium.
 *
 * n_transmitted:
 *   Refractive index of the transmitted medium.
 *
 * transmitted:
 *   Output unit direction of the refracted ray.
 *
 * Returns:
 *   true  - refraction succeeds
 *   false - total internal reflection occurs
 */
inline bool refract(
    const Vec3& incident,
    const Vec3& interface_normal,
    double n_incident,
    double n_transmitted,
    Vec3& transmitted
) {
    if (!(n_incident > 0.0) ||
        !(n_transmitted > 0.0) ||
        !std::isfinite(n_incident) ||
        !std::isfinite(n_transmitted)) {
        throw std::invalid_argument(
            "Refractive indices must be positive and finite"
        );
    }

    const Vec3 i = normalized(incident);
    const Vec3 n = normalized(interface_normal);

    const double cos_i = dot(i, n);

    if (cos_i < 0.0) {
        throw std::invalid_argument(
            "Normal must point toward transmitted medium"
        );
    }

    const double eta = n_incident / n_transmitted;

    // Tangential component of transmitted ray.
    const Vec3 tangential = (i - n * cos_i) * eta;

    const double sin_t_sq = dot(tangential, tangential);

    // Check for total internal reflection.
    if (sin_t_sq > 1.0) {
        return false;
    }

    // Normal component of transmitted ray.
    const double cos_t = std::sqrt(
        std::max(0.0, 1.0 - sin_t_sq)
    );

    transmitted = normalized(
        tangential + n * cos_t
    );

    return true;
}

} // namespace caustics
