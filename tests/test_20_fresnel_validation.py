
"""
TEST 20: FRESNEL INTERFACE VALIDATION

Run:
    python -m tests.test_20_fresnel_validation

Tests the real functions in optics.solvers.split_step.

No changes to the production solver are required.
"""

import math
from collections import Counter

import torch

from optics.volume import Sphere
from optics.solvers.split_step import (
    SplitStepSolver,
    fresnel_unpolarized_transmission,
    apply_entry_fresnel,
    apply_exit_fresnel,
    local_wavevector_direction,
)


DTYPE = torch.float64
DEVICE = "cpu"

VOXEL_SIZE = 8e-6
SPHERE_DIAMETER = 5e-4

N_AIR = 1.0
N_GLASS = 1.46
WAVELENGTH = 550e-9

# Relative tolerance for analytic Fresnel comparisons.
RTOL = 1e-9

# Diagnostic threshold, not a physics assertion.
HIGH_EXIT_ANGLE_DEG = 43.0


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"PASS: {message}")


def fresnel(n1, n2, angle_deg):
    cosine = torch.tensor(
        math.cos(math.radians(angle_deg)),
        dtype=DTYPE,
    )

    return fresnel_unpolarized_transmission(
        n1=n1,
        n2=n2,
        cos_theta_i=cosine,
    ).item()


def analytic_normal_transmission(n1, n2):
    return 4.0 * n1 * n2 / (n1 + n2) ** 2


def test_normal_incidence():
    print("\n1. NORMAL-INCIDENCE FRESNEL")
    print("-" * 65)

    expected = analytic_normal_transmission(
        N_AIR, N_GLASS
    )

    entry = fresnel(N_AIR, N_GLASS, 0)
    exit_ = fresnel(N_GLASS, N_AIR, 0)

    print(f"Analytic transmission: {expected:.12f}")
    print(f"Air -> glass:          {entry:.12f}")
    print(f"Glass -> air:          {exit_:.12f}")
    print(f"Two surfaces:          {entry * exit_:.12f}")

    check(
        math.isclose(entry, expected, rel_tol=RTOL),
        "Air-to-glass normal-incidence transmission",
    )

    check(
        math.isclose(exit_, expected, rel_tol=RTOL),
        "Glass-to-air normal-incidence transmission",
    )

    check(
        math.isclose(entry, exit_, rel_tol=RTOL),
        "Normal-incidence interface reciprocity",
    )


def test_oblique_incidence():
    print("\n2. OBLIQUE-INCIDENCE FRESNEL")
    print("-" * 65)

    for angle in (0, 15, 30, 45, 60, 75, 89):
        T = fresnel(N_AIR, N_GLASS, angle)

        print(
            f"Air -> glass | "
            f"{angle:2d} deg | T={T:.9f}"
        )

        check(
            math.isfinite(T) and 0 <= T <= 1,
            f"Valid air-to-glass transmission at {angle} degrees",
        )

    # Reciprocity requires angles related by Snell's law,
    # not equal numerical incidence angles.
    theta_air = math.radians(30)

    theta_glass = math.asin(
        N_AIR / N_GLASS * math.sin(theta_air)
    )

    forward = fresnel(
        N_AIR,
        N_GLASS,
        math.degrees(theta_air),
    )

    reverse = fresnel(
        N_GLASS,
        N_AIR,
        math.degrees(theta_glass),
    )

    print(
        f"\nReciprocal angles: "
        f"{math.degrees(theta_air):.6f} / "
        f"{math.degrees(theta_glass):.6f} degrees"
    )

    print(f"Forward T: {forward:.12f}")
    print(f"Reverse T: {reverse:.12f}")

    check(
        math.isclose(forward, reverse, rel_tol=RTOL),
        "Snell-paired Fresnel reciprocity",
    )


def test_total_internal_reflection():
    print("\n3. TOTAL INTERNAL REFLECTION")
    print("-" * 65)

    critical = math.degrees(
        math.asin(N_AIR / N_GLASS)
    )

    print(f"Critical angle: {critical:.9f} degrees")

    for angle in (
        critical - 5,
        critical - 1,
        critical + 1,
        critical + 5,
        60,
        80,
    ):
        T = fresnel(N_GLASS, N_AIR, angle)

        print(
            f"Glass -> air | "
            f"{angle:9.5f} deg | T={T:.9f}"
        )

        if angle > critical:
            check(
                T == 0.0,
                f"Total internal reflection at {angle:.3f} degrees",
            )
        else:
            check(
                0 < T <= 1,
                f"Transmission below critical angle",
            )


def test_flat_interface_operations():
    print("\n4. FLAT-INTERFACE FIELD OPERATIONS")
    print("-" * 65)

    shape = (16, 16)

    field = torch.ones(
        (1, *shape),
        dtype=torch.complex128,
    )

    mask = torch.ones(
        shape,
        dtype=torch.bool,
    )

    index = torch.full(
        shape,
        N_GLASS,
        dtype=DTYPE,
    )

    normals = torch.zeros(
        (3, *shape),
        dtype=DTYPE,
    )

    # At entry, the outward normal points toward -z.
    normals[2] = -1.0

    theta = torch.zeros(1, dtype=DTYPE)

    entry = apply_entry_fresnel(
        fields=field,
        theta_x=theta,
        theta_y=theta,
        entry_mask=mask,
        surface_normals=normals,
        n_inside=index,
    )

    expected = fresnel(N_AIR, N_GLASS, 0)

    measured = (
        entry.abs().square().sum()
        / field.abs().square().sum()
    ).item()

    print(f"Entry field power ratio: {measured:.12f}")
    print(f"Expected ratio:          {expected:.12f}")

    check(
        math.isclose(measured, expected, rel_tol=RTOL),
        "Entry operation applies power transmission correctly",
    )

    # At exit, the outward normal points toward +z.
    normals[2] = 1.0

    exit_field = apply_exit_fresnel(
        fields=field,
        wavelengths=torch.tensor(
            [WAVELENGTH], dtype=DTYPE
        ),
        exit_mask=mask,
        surface_normals=normals,
        n_inside=index,
        voxel_size=VOXEL_SIZE,
    )

    expected_exit = fresnel(N_GLASS, N_AIR, 0)

    measured_exit = (
        exit_field.abs().square().sum()
        / field.abs().square().sum()
    ).item()

    print(f"Exit field power ratio: {measured_exit:.12f}")
    print(f"Expected ratio:         {expected_exit:.12f}")

    check(
        math.isclose(
            measured_exit,
            expected_exit,
            rel_tol=1e-6,
        ),
        "Exit operation applies normal-incidence power transmission",
    )


def test_sphere_geometry():
    print("\n5. SPHERE BOUNDARY GEOMETRY")
    print("-" * 65)

    sphere = Sphere(
        diameter=SPHERE_DIAMETER,
        voxel_size=VOXEL_SIZE,
        padding_fraction=0.05,
        device=DEVICE,
        dtype=DTYPE,
    )

    solver = SplitStepSolver(
        use_checkpoint=False,
        use_fresnel=True,
    )

    geometry = solver._get_geometry(
        volume=sphere,
        voxel_size=VOXEL_SIZE,
    )

    inside = geometry["grid_mask"] > 0.5
    entry = geometry["entry_masks"]
    exit_ = geometry["exit_masks"]
    normals = geometry["surface_normals"]

    print(f"Grid shape: {tuple(inside.shape)}")
    print(f"Entry voxels: {entry.sum().item()}")
    print(f"Exit voxels:  {exit_.sum().item()}")

    # Count boundary crossings along every (x,y) column.
    entry_count = entry.sum(dim=0)
    exit_count = exit_.sum(dim=0)

    illuminated_columns = inside.any(dim=0)

    print(
        "Entry counts: ",
        Counter(entry_count.flatten().tolist()),
    )

    print(
        "Exit counts:  ",
        Counter(exit_count.flatten().tolist()),
    )

    check(
        torch.equal(entry_count, exit_count),
        "Entry and exit counts match in every column",
    )

    check(
        (entry_count <= 1).all().item(),
        "No column contains multiple entry interfaces",
    )

    check(
        (exit_count <= 1).all().item(),
        "No column contains multiple exit interfaces",
    )

    check(
        (entry_count[illuminated_columns] == 1).all().item(),
        "Every occupied column has exactly one entry",
    )

    check(
        (exit_count[illuminated_columns] == 1).all().item(),
        "Every occupied column has exactly one exit",
    )

    # Check surface normal magnitudes.
    norm = torch.linalg.vector_norm(normals, dim=0)

    boundary = entry | exit_

    boundary_norms = norm[boundary]

    print(
        f"Boundary normal norm range: "
        f"{boundary_norms.min().item():.9f} to "
        f"{boundary_norms.max().item():.9f}"
    )

    check(
        torch.isfinite(boundary_norms).all().item(),
        "Boundary normals are finite",
    )

    check(
        torch.allclose(
            boundary_norms,
            torch.ones_like(boundary_norms),
            atol=1e-6,
        ),
        "Boundary normals are unit length",
    )

    # Geometric incidence-angle distribution for a
    # +z-directed wave, before any optical refraction.
    #
    # This is a geometric diagnostic, not a prediction
    # of the actual internal ray direction.

    cos_entry = normals[2][entry].abs().clamp(0, 1)
    cos_exit = normals[2][exit_].abs().clamp(0, 1)

    entry_angles = torch.rad2deg(torch.acos(cos_entry))
    exit_angles = torch.rad2deg(torch.acos(cos_exit))

    critical = math.degrees(
        math.asin(N_AIR / N_GLASS)
    )

    print("\nGEOMETRIC ANGLE DISTRIBUTION")
    print(
        f"Entry: median={entry_angles.median().item():.3f}, "
        f"max={entry_angles.max().item():.3f} degrees"
    )

    print(
        f"Exit:  median={exit_angles.median().item():.3f}, "
        f"max={exit_angles.max().item():.3f} degrees"
    )

    print(f"Critical glass-air angle: {critical:.3f} degrees")

    fraction_above = (
        (exit_angles > critical)
        .to(DTYPE)
        .mean()
        .item()
    )

    print(
        f"Exit boundary pixels above critical angle "
        f"for a hypothetical +z wave: {fraction_above:.3%}"
    )

    # A +z wave is NOT the correct internal direction
    # everywhere on a curved refracting sphere.
    # Therefore, do not assert that this fraction is zero.

    return sphere, geometry


def test_wavevector_estimator():
    print("\n6. LOCAL WAVEVECTOR ESTIMATOR")
    print("-" * 65)

    shape = (71, 71)

    y = (
        torch.arange(shape[0], dtype=DTYPE)
        - (shape[0] - 1) / 2
    ) * VOXEL_SIZE

    x = (
        torch.arange(shape[1], dtype=DTYPE)
        - (shape[1] - 1) / 2
    ) * VOXEL_SIZE

    Y, X = torch.meshgrid(y, x, indexing="ij")

    n_map = torch.full(
        shape,
        N_GLASS,
        dtype=DTYPE,
    )

    wavelengths = torch.tensor(
        [WAVELENGTH], dtype=DTYPE
    )

    for angle_deg in (0, 5, 15, 30):
        angle = math.radians(angle_deg)

        k = 2 * math.pi * N_GLASS / WAVELENGTH

        phase = k * math.sin(angle) * X

        field = torch.exp(
            1j * phase
        )[None]

        estimated = local_wavevector_direction(
            fields=field,
            wavelengths=wavelengths,
            refractive_index_map=n_map,
            voxel_size=VOXEL_SIZE,
        )

        # Estimate median direction away from grid edges.
        kx = estimated[0, 0, 2:-2, 2:-2].median().item()
        ky = estimated[0, 1, 2:-2, 2:-2].median().item()
        kz = estimated[0, 2, 2:-2, 2:-2].median().item()

        estimated_angle = math.degrees(
            math.atan2(kx, kz)
        )

        print(
            f"Input={angle_deg:5.1f} deg | "
            f"estimated={estimated_angle:9.4f} deg | "
            f"k=({kx:+.5f}, {ky:+.5f}, {kz:+.5f})"
        )

        if angle_deg == 0:
            check(
                abs(estimated_angle) < 0.1,
                "Normal-incidence wavevector estimate",
            )

        # At the current 8-micron pitch, the phase of
        # visible light is severely undersampled.
        # Large-angle results are intentionally diagnostic
        # rather than pass/fail checks.


def main():
    print("\nTEST 20: FRESNEL INTERFACE VALIDATION")
    print("=" * 65)

    test_normal_incidence()
    test_oblique_incidence()
    test_total_internal_reflection()
    test_flat_interface_operations()
    test_sphere_geometry()
    test_wavevector_estimator()

    print("\nTEST 20 COMPLETED")


if __name__ == "__main__":
    main()
