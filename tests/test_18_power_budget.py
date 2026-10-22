
"""
TEST 18: OPTICAL POWER BUDGET AND APERTURE VALIDATION

Run:
    python -m tests.test_18_power_budget

Compares:
    A. Full-grid illumination through the sphere
    B. Circular-aperture illumination through the sphere
    C. Background-only propagation without the sphere

Checks:
    - Incident power for each illumination geometry
    - Exit-plane power
    - Detector-collected power
    - Finite and nonnegative irradiance
    - Exit-plane power does not exceed incident power
      beyond numerical tolerance

The circular aperture is an artificial diagnostic stop,
not a proposed physical component of the glass sphere.
"""

from pathlib import Path
import math

import torch

from optics.volume import Sphere
from optics.solar_sampler import SolarSampler
from optics.illumination import Sunlight
from optics.solvers.split_step import SplitStepSolver
from optics.detector import far_field


ROOT = Path(__file__).resolve().parents[1]

DEVICE = "cpu"
DTYPE = torch.float64

VOXEL_SIZE = 8e-6
SPHERE_DIAMETER = 5e-4
DISTANCE = 1.5

DETECTOR_SHAPE = (256, 256)
DETECTOR_WIDTH = 0.03
DETECTOR_HEIGHT = 0.03

NUM_SAMPLES = 4
BATCH_SIZE = 2

POWER_TOLERANCE = 0.02


def make_circular_aperture(shape, radius, pitch, device, dtype):
    """Centered binary circular aperture on the propagation grid."""

    ny, nx = shape

    y = (
        torch.arange(ny, device=device, dtype=dtype)
        - (ny - 1) / 2
    ) * pitch

    x = (
        torch.arange(nx, device=device, dtype=dtype)
        - (nx - 1) / 2
    ) * pitch

    Y, X = torch.meshgrid(y, x, indexing="ij")

    return ((X**2 + Y**2) <= radius**2).to(dtype)


class AperturedIllumination:
    """
    Wrap an existing illumination object.

    Sampling is delegated unchanged. The aperture is applied
    to incident complex fields before entering the solver.
    """

    def __init__(self, base, aperture):
        self.base = base
        self.aperture = aperture

    def sample(self, num_samples, resample=True):
        return self.base.sample(
            num_samples=num_samples,
            resample=resample,
        )

    def generate_fields(
        self, volume, wavelengths, theta_x, theta_y
    ):
        fields = self.base.generate_fields(
            volume=volume,
            wavelengths=wavelengths,
            theta_x=theta_x,
            theta_y=theta_y,
        )

        return fields * self.aperture[None, :, :]


def calculate_power(field, pitch):
    """Integrate |E|^2 over a transverse plane."""

    return field.abs().square().sum(dim=(-2, -1)) * pitch**2


def detector_image(fields, wavelengths, weights):
    """Incoherent weighted integration on the physical detector."""

    total = None

    for i in range(fields.shape[0]):
        image = far_field(
            exit_field=fields[i],
            wavelength=wavelengths[i],
            distance=DISTANCE,
            input_pitch=VOXEL_SIZE,
            output_shape=DETECTOR_SHAPE,
            detector_width=DETECTOR_WIDTH,
            detector_height=DETECTOR_HEIGHT,
        )

        contribution = weights[i] * image

        total = (
            contribution if total is None
            else total + contribution
        )

    return total


def weighted_power(fields, weights):
    """Total incoherently averaged plane power."""

    per_sample = calculate_power(fields, VOXEL_SIZE)
    return (weights * per_sample).sum()


def evaluate_case(
    name,
    incident_fields,
    output_fields,
    wavelengths,
    weights,
):
    incident_power = weighted_power(
        incident_fields, weights
    )

    exit_power = weighted_power(
        output_fields, weights
    )

    image = detector_image(
        output_fields, wavelengths, weights
    )

    pixel_area = (
        DETECTOR_WIDTH * DETECTOR_HEIGHT
        / image.numel()
    )

    detected_power = image.sum() * pixel_area

    for value in (incident_power, exit_power, detected_power):
        assert torch.isfinite(value)
        assert value.item() >= 0.0

    assert torch.isfinite(image).all()
    assert (image >= 0).all()

    assert incident_power.item() > 0.0

    transmission = (
        exit_power / incident_power
    ).item()

    collection = (
        detected_power / exit_power
    ).item() if exit_power.item() > 0 else float("nan")

    print(f"\n{name}")
    print("-" * 54)
    print(f"Incident power:       {incident_power.item():.9e} W")
    print(f"Exit-plane power:     {exit_power.item():.9e} W")
    print(f"Detector power:       {detected_power.item():.9e} W")
    print(f"Exit / incident:      {transmission:.6f}")
    print(f"Detector / exit:      {collection:.6f}")

    # The split-step model contains transmission losses,
    # not optical gain. Allow a small numerical tolerance.
    assert (
        exit_power.item()
        <= incident_power.item() * (1.0 + POWER_TOLERANCE)
    ), f"{name}: exit power exceeds incident power"

    print("PASS: Exit-plane power budget")

    # Do not assert detector power <= exit power here:
    # the discrete far-field detector must first be
    # independently checked for sampling and quadrature
    # convergence over this particular geometry.

    return {
        "incident": incident_power.item(),
        "exit": exit_power.item(),
        "detected": detected_power.item(),
        "image": image.detach(),
    }


def main():
    torch.manual_seed(42)

    print("\nTEST 18: OPTICAL POWER BUDGET")
    print("=" * 54)

    sphere = Sphere(
        diameter=SPHERE_DIAMETER,
        voxel_size=VOXEL_SIZE,
        padding_fraction=0.05,
        device=DEVICE,
        dtype=DTYPE,
    )

    delta_n = torch.zeros(
        sphere.object_shape,
        dtype=DTYPE,
        device=DEVICE,
    )

    sampler = SolarSampler(
        spectrum_path=str(ROOT / "data" / "ASTMG173.csv"),
        wavelength_range_nm=(400.0, 700.0),
        solar_radius_deg=0.2666,
        limb_darkening_u=0.6,
        scramble=True,
        seed=42,
        device=DEVICE,
        dtype=DTYPE,
    )

    sunlight = Sunlight(
        solar_sampler=sampler,
        irradiance=None,
        device=DEVICE,
        dtype=DTYPE,
    )

    solver = SplitStepSolver(
        use_checkpoint=False,
        use_fresnel=True,
    )

    # --------------------------------------------------
    # 1. Fixed solar samples for all three comparisons
    # --------------------------------------------------

    wavelengths, theta_x, theta_y, weights = (
        sunlight.sample(
            num_samples=NUM_SAMPLES,
            resample=True,
        )
    )

    incident_fields = sunlight.generate_fields(
        volume=sphere,
        wavelengths=wavelengths,
        theta_x=theta_x,
        theta_y=theta_y,
    )

    shape = incident_fields.shape[-2:]

    aperture = make_circular_aperture(
        shape=shape,
        radius=SPHERE_DIAMETER / 2,
        pitch=VOXEL_SIZE,
        device=DEVICE,
        dtype=DTYPE,
    )

    apertured_fields = incident_fields * aperture[None]

    # --------------------------------------------------
    # 2. Analytic incident-power reference
    # --------------------------------------------------

    irradiance = float(sampler.band_irradiance_w_m2)

    analytic_sphere_area = (
        math.pi * (SPHERE_DIAMETER / 2) ** 2
    )

    analytic_sphere_power = (
        irradiance * analytic_sphere_area
    )

    discrete_aperture_area = (
        aperture.sum().item() * VOXEL_SIZE**2
    )

    discrete_aperture_power = (
        irradiance * discrete_aperture_area
    )

    print(f"Propagation grid: {shape}")
    print(f"Solar irradiance: {irradiance:.9f} W/m²")
    print(f"Analytic sphere power: {analytic_sphere_power:.9e} W")
    print(f"Discrete aperture power: {discrete_aperture_power:.9e} W")

    aperture_error = abs(
        discrete_aperture_area / analytic_sphere_area - 1
    )

    print(f"Aperture area discretization error: {aperture_error:.4%}")

    assert aperture_error < 0.05
    print("PASS: Circular aperture geometry")

    sampled_aperture_power = weighted_power(
        apertured_fields, weights
    ).item()

    assert math.isclose(
        sampled_aperture_power,
        discrete_aperture_power,
        rel_tol=0.02,
    )

    print("PASS: Incident aperture power")

    # --------------------------------------------------
    # 3. Full-grid illumination through sphere
    # --------------------------------------------------

    full_result = solver.forward(
        delta_n_raw=delta_n,
        voxel_size=VOXEL_SIZE,
        illumination=sunlight,
        volume=sphere,
        distance_after_volume=DISTANCE,
        num_samples=NUM_SAMPLES,
        batch_size=BATCH_SIZE,
        resample=False,
        return_exit_fields=True,
    )

    full = evaluate_case(
        name="A: FULL GRID THROUGH SPHERE",
        incident_fields=incident_fields,
        output_fields=full_result["fields"],
        wavelengths=full_result["wavelengths"],
        weights=full_result["weights"],
    )

    # --------------------------------------------------
    # 4. Circular aperture through sphere
    # --------------------------------------------------

    apertured_sunlight = AperturedIllumination(
        base=sunlight,
        aperture=aperture,
    )

    aperture_result = solver.forward(
        delta_n_raw=delta_n,
        voxel_size=VOXEL_SIZE,
        illumination=apertured_sunlight,
        volume=sphere,
        distance_after_volume=DISTANCE,
        num_samples=NUM_SAMPLES,
        batch_size=BATCH_SIZE,
        resample=False,
        return_exit_fields=True,
    )

    stopped = evaluate_case(
        name="B: CIRCULAR APERTURE THROUGH SPHERE",
        incident_fields=apertured_fields,
        output_fields=aperture_result["fields"],
        wavelengths=aperture_result["wavelengths"],
        weights=aperture_result["weights"],
    )

    # --------------------------------------------------
    # 5. Background-only reference
    # --------------------------------------------------

    # Direct far-field propagation of the incident plane
    # without a refractive object. This is a free-space
    # reference, not an exact equal-distance comparison
    # to the sphere's exit plane.

    background = evaluate_case(
        name="C: BACKGROUND ONLY (FREE SPACE)",
        incident_fields=incident_fields,
        output_fields=incident_fields,
        wavelengths=wavelengths,
        weights=weights,
    )

    # --------------------------------------------------
    # 6. Compare detector outputs
    # --------------------------------------------------

    print("\nCOMPARISON")
    print("=" * 54)

    print(
        f"Full-grid detector power: "
        f"{full['detected']:.9e} W"
    )

    print(
        f"Apertured detector power: "
        f"{stopped['detected']:.9e} W"
    )

    print(
        f"Background detector power: "
        f"{background['detected']:.9e} W"
    )

    print(
        f"Full-grid / sphere-aperture incident power: "
        f"{full['detected'] / analytic_sphere_power:.6f}"
    )

    print(
        f"Apertured / sphere-aperture incident power: "
        f"{stopped['detected'] / analytic_sphere_power:.6f}"
    )

    # The aperture should reduce total incident power
    # compared with illumination of the entire grid.
    assert stopped["incident"] < full["incident"]

    print("\nPASS: Aperture reduces incident power")

    # --------------------------------------------------
    # 7. Diagnostics
    # --------------------------------------------------

    print("\nINTERPRETATION")
    print("=" * 54)

    print(
        "The full-grid result includes illumination "
        "outside the sphere's projected cross-section."
    )

    print(
        "The apertured result limits the incident "
        "power to the sphere's projected area."
    )

    print(
        "The background reference shows how incident "
        "illumination reaches the detector without "
        "the refractive sphere."
    )

    print(
        "Detector collection ratios are diagnostics, "
        "not yet validated optical efficiencies."
    )

    print("\nTEST 18 COMPLETED")


if __name__ == "__main__":
    main()
