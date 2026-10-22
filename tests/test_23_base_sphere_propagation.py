
"""
TEST 23: BASE-SPHERE PROPAGATION VERIFICATION

Run:
    python -m tests.test_23_base_sphere_propagation

Checks:
  1. Zero delta_n preserves the base glass refractive index.
  2. The voxelized sphere's optical path matches sphere geometry.
  3. The glass phase screens change the transmitted wavefront.
  4. The wavefront curvature has the expected converging sign.
  5. The full Fresnel-enabled solver is compared against the
     phase-only result.

Uses the actual split_step.py functions and solver.

No production code modifications.
"""

import math

import torch

import optics.solvers.split_step as ss
from optics.volume import Sphere


DEVICE = "cpu"
DTYPE = torch.float64

DIAMETER = 500e-6
PITCH = 8e-6
WAVELENGTH = 550e-9

N_AIR = 1.0
DISTANCE_AFTER_VOLUME = 0.0


class FixedPlaneWave:
    """Minimal illumination compatible with SplitStepSolver."""

    def __init__(self, wavelength, irradiance=1.0):
        self.wavelength = wavelength
        self.irradiance = irradiance

    def sample(self, num_samples, resample=True):
        if num_samples != 1:
            raise ValueError("This test uses exactly one sample.")

        return (
            torch.tensor(
                [self.wavelength],
                dtype=DTYPE,
                device=DEVICE,
            ),
            torch.zeros(1, dtype=DTYPE, device=DEVICE),
            torch.zeros(1, dtype=DTYPE, device=DEVICE),
            torch.ones(1, dtype=DTYPE, device=DEVICE),
        )

    def generate_fields(
        self, volume, wavelengths, theta_x, theta_y
    ):
        ny, nx = volume.grid_shape[-2:]

        return torch.ones(
            (len(wavelengths), ny, nx),
            dtype=torch.complex128,
            device=DEVICE,
        ) * math.sqrt(self.irradiance)


def power(field):
    return (
        field.abs().square().sum().item()
        * PITCH**2
    )


def relative_complex_difference(a, b):
    return (
        torch.linalg.vector_norm(a - b)
        / torch.linalg.vector_norm(b).clamp_min(1e-30)
    ).item()


def wrap_phase_difference(a, b):
    """Wrapped phase of a relative to b."""
    return torch.angle(a * b.conj())


def radial_profile_coordinates(ny, nx):
    y = (
        torch.arange(ny, dtype=DTYPE, device=DEVICE)
        - (ny - 1) / 2
    ) * PITCH

    x = (
        torch.arange(nx, dtype=DTYPE, device=DEVICE)
        - (nx - 1) / 2
    ) * PITCH

    return torch.meshgrid(y, x, indexing="ij")


def weighted_quadratic_fit(r2, phase, weight):
    """
    Fit phase = a + b*r^2 using weighted least squares.

    For a converging paraxial wave:
        b = -k/(2*f)

    Therefore:
        f = -k/(2*b)
    """
    x = r2.reshape(-1)
    y = phase.reshape(-1)
    w = weight.reshape(-1)

    good = (
        torch.isfinite(x)
        & torch.isfinite(y)
        & (w > 0)
    )

    x = x[good]
    y = y[good]
    w = w[good]

    # Normalize radial coordinate to avoid poor conditioning.
    scale = x.max().clamp_min(1e-30)
    u = x / scale

    sw = w.sum()
    mu = (w * u).sum() / sw
    my = (w * y).sum() / sw

    variance = (w * (u - mu).square()).sum()
    covariance = (w * (u - mu) * (y - my)).sum()

    slope_normalized = covariance / variance.clamp_min(1e-30)
    slope = slope_normalized / scale

    return slope.item()


def main():
    print("\nTEST 23: BASE-SPHERE PROPAGATION")
    print("=" * 70)

    torch.manual_seed(42)

    sphere = Sphere(
        diameter=DIAMETER,
        voxel_size=PITCH,
        padding_fraction=0.05,
        device=DEVICE,
        dtype=DTYPE,
    )

    delta_n = torch.zeros(
        sphere.object_shape,
        dtype=DTYPE,
        device=DEVICE,
    )

    illumination = FixedPlaneWave(WAVELENGTH)

    # ---------------------------------------------------------
    # 1. Verify physical index construction
    # ---------------------------------------------------------

    n_volume = ss.build_refractive_index_volume(
        volume=sphere,
        delta_n_raw=delta_n,
        background_index=N_AIR,
    )

    mask = ss.embed_mask_in_grid(sphere).bool()

    inside = n_volume[mask]
    outside = n_volume[~mask]

    n_glass = float(sphere.base_index)

    assert torch.allclose(
        inside,
        torch.full_like(inside, n_glass),
    ), "The base glass index is missing or inconsistent."

    assert torch.allclose(
        outside,
        torch.ones_like(outside),
    ), "Background index is not air."

    print("\n1. REFRACTIVE-INDEX VOLUME")
    print("-" * 70)
    print(f"Base glass index: {n_glass:.9f}")
    print(f"Interior index min: {inside.min().item():.9f}")
    print(f"Interior index max: {inside.max().item():.9f}")
    print(f"Exterior index: {outside.mean().item():.9f}")
    print("PASS: Zero delta_n retains the glass sphere")

    # ---------------------------------------------------------
    # 2. Optical path through the voxelized sphere
    # ---------------------------------------------------------

    optical_path = (
        (n_volume - N_AIR).sum(dim=0) * PITCH
    )

    ny, nx = optical_path.shape
    Y, X = radial_profile_coordinates(ny, nx)
    R2 = X.square() + Y.square()

    radius = DIAMETER / 2

    analytic_thickness = (
        2.0 * torch.sqrt(
            (radius**2 - R2).clamp_min(0.0)
        )
    )

    analytic_opd = (
        (n_glass - N_AIR) * analytic_thickness
    )

    aperture = R2 <= radius**2

    # Restrict geometry comparison to the central 80%
    # of the radius to avoid edge voxelization effects.
    core = R2 <= (0.8 * radius)**2

    geometry_error = torch.sqrt(
        (
            (optical_path[core] - analytic_opd[core])
            .square()
        ).mean()
    )

    center = (ny // 2, nx // 2)

    print("\n2. OPTICAL PATH GEOMETRY")
    print("-" * 70)
    print(
        "Voxelized center OPD: "
        f"{optical_path[center].item() * 1e6:.3f} um"
    )
    print(
        "Analytic center OPD:  "
        f"{analytic_opd[center].item() * 1e6:.3f} um"
    )
    print(
        "Core OPD RMSE:        "
        f"{geometry_error.item() * 1e6:.3f} um"
    )

    # An order-one voxel error is acceptable for a
    # stair-stepped boundary at this resolution.
    assert geometry_error.item() < (
        2.0 * PITCH * abs(n_glass - N_AIR)
    ), "Sphere optical path deviates excessively from geometry."

    print("PASS: Sphere optical path is geometrically consistent")

    # ---------------------------------------------------------
    # 3. Actual solver runs
    # ---------------------------------------------------------

    solver_phase = ss.SplitStepSolver(
        use_checkpoint=False,
        use_fresnel=False,
    )

    solver_full = ss.SplitStepSolver(
        use_checkpoint=False,
        use_fresnel=True,
    )

    with torch.no_grad():
        phase_result = solver_phase.forward(
            delta_n_raw=delta_n,
            voxel_size=PITCH,
            illumination=illumination,
            volume=sphere,
            distance_after_volume=DISTANCE_AFTER_VOLUME,
            num_samples=1,
            batch_size=1,
            resample=False,
            return_exit_fields=True,
        )

        full_result = solver_full.forward(
            delta_n_raw=delta_n,
            voxel_size=PITCH,
            illumination=illumination,
            volume=sphere,
            distance_after_volume=DISTANCE_AFTER_VOLUME,
            num_samples=1,
            batch_size=1,
            resample=False,
            return_exit_fields=True,
        )

    phase_field = phase_result["fields"][0]
    full_field = full_result["fields"][0]

    # Air-only reference: same number of layers and
    # propagation steps, but no index contrast.
    incident = illumination.generate_fields(
        sphere,
        torch.tensor([WAVELENGTH], dtype=DTYPE),
        torch.zeros(1, dtype=DTYPE),
        torch.zeros(1, dtype=DTYPE),
    )

    H = ss.make_transfer_function_batch(
        wavelengths=torch.tensor(
            [WAVELENGTH],
            dtype=DTYPE,
            device=DEVICE,
        ),
        voxel_size=PITCH,
        N=nx,
        z=PITCH,
        refractive_index=N_AIR,
    )

    with torch.no_grad():
        air_field = incident
        for _ in range(n_volume.shape[0]):
            air_field = ss.propagate(air_field, H)

    air_field = air_field[0]

    difference = relative_complex_difference(
        phase_field,
        air_field,
    )

    print("\n3. SPHERE VS AIR PROPAGATION")
    print("-" * 70)
    print(
        f"Relative complex field difference: {difference:.9f}"
    )
    print(
        f"Air reference power:  {power(air_field):.9e} W"
    )
    print(
        f"Phase-only power:     {power(phase_field):.9e} W"
    )
    print(
        f"Fresnel-enabled power:{power(full_field):.9e} W"
    )

    assert difference > 1e-6, (
        "Glass sphere produces no measurable complex "
        "field difference relative to air."
    )

    print("PASS: Glass phase screens affect propagation")

    # ---------------------------------------------------------
    # 4. Paraxial wavefront curvature
    # ---------------------------------------------------------

    # Measure a central region to avoid severe
    # spherical aberration and boundary artifacts.
    paraxial = R2 <= (0.25 * radius)**2

    # IMPORTANT:
    # Wrapped phase cannot directly recover the very
    # large optical-path phase across the entire sphere.
    # Unwrap along a central row and fit only the
    # central paraxial region.
    relative_phase = wrap_phase_difference(
        phase_field,
        air_field,
    )

    row = ny // 2

    x_coords = X[row]
    row_phase = relative_phase[row]

    # Unwrap 1D phase along x using adjacent wrapped
    # phase differences.
    phase_steps = torch.angle(
        torch.exp(
            1j * (row_phase[1:] - row_phase[:-1])
        )
    )

    unwrapped = torch.cat([
        row_phase[:1],
        row_phase[:1] + torch.cumsum(
            phase_steps, dim=0
        ),
    ])

    row_core = (
        x_coords.abs() <= 0.25 * radius
    )

    row_r2 = x_coords[row_core].square()
    row_values = unwrapped[row_core]

    slope = weighted_quadratic_fit(
        row_r2,
        row_values,
        torch.ones_like(row_values),
    )

    k0 = 2.0 * math.pi / WAVELENGTH

    if abs(slope) > 1e-15:
        fitted_focal_distance = (
            -k0 / (2.0 * slope)
        )
    else:
        fitted_focal_distance = float("inf")

    expected_efl = (
        n_glass * DIAMETER
        / (4.0 * (n_glass - 1.0))
    )

    expected_bfl = (
        expected_efl - radius
    )

    print("\n4. WAVEFRONT CURVATURE")
    print("-" * 70)

    print(
        f"Measured quadratic phase coefficient: "
        f"{slope:.9e} rad/m^2"
    )
    print(
        f"Fitted wavefront focal distance: "
        f"{fitted_focal_distance * 1e6:.3f} um"
    )
    print(
        f"Expected ball-lens EFL: "
        f"{expected_efl * 1e6:.3f} um"
    )
    print(
        f"Expected ball-lens BFL: "
        f"{expected_bfl * 1e6:.3f} um"
    )

    if slope < 0:
        print(
            "OBSERVATION: Wavefront has the converging "
            "quadratic-phase sign."
        )
    else:
        print(
            "WARNING: Wavefront does not have the "
            "expected converging quadratic-phase sign."
        )

    # This is deliberately diagnostic rather than an
    # assertion. A failed focal-length comparison is
    # exactly what we are trying to detect.

    # ---------------------------------------------------------
    # 5. Fresnel impact
    # ---------------------------------------------------------

    print("\n5. FRESNEL INTERFACE IMPACT")
    print("-" * 70)

    phase_power = power(phase_field)
    full_power = power(full_field)

    transmission = (
        full_power / phase_power
        if phase_power > 0
        else float("nan")
    )

    print(
        f"Full / phase-only power: {transmission:.3%}"
    )

    print(
        "This ratio measures the net effect of the "
        "existing Fresnel boundary operations."
    )

    # ---------------------------------------------------------
    # 6. Final summary
    # ---------------------------------------------------------

    print("\n6. SUMMARY")
    print("-" * 70)

    print(
        "PASS: Base refractive index is included."
    )
    print(
        "PASS: Sphere optical path is constructed."
    )
    print(
        "PASS: Sphere changes the complex field."
    )

    print(
        "DIAGNOSTIC: Compare measured wavefront "
        "curvature against the paraxial ball-lens "
        "reference."
    )

    print(
        "\nTEST 23 COMPLETED"
    )


if __name__ == "__main__":
    main()
