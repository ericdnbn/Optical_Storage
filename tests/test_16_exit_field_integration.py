
"""
Test 16: Split-step solver -> complex exit fields -> far-field detector.

Run:
    python -m tests.test_16_exit_field_integration
"""

from pathlib import Path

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

DETECTOR_WIDTH = 0.03
DETECTOR_HEIGHT = 0.03
DETECTOR_SHAPE = (256, 256)

NUM_SAMPLES = 4
BATCH_SIZE = 2


def main():
    print("\nTEST 16: EXIT-FIELD INTEGRATION")
    print("--------------------------------")

    # --------------------------------------------------
    # 1. Construct optical volume
    # --------------------------------------------------

    sphere = Sphere(
        diameter=SPHERE_DIAMETER,
        voxel_size=VOXEL_SIZE,
        padding_fraction=0.05,
        device=DEVICE,
        dtype=DTYPE,
    )

    # Small trainable refractive-index perturbation.
    # Using zeros avoids random initial conditions.
    delta_n_raw = torch.zeros(
        sphere.object_shape,
        device=DEVICE,
        dtype=DTYPE,
        requires_grad=True,
    )

    # --------------------------------------------------
    # 2. Construct physical sunlight illumination
    # --------------------------------------------------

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

    illumination = Sunlight(
        solar_sampler=sampler,
        irradiance=None,
        device=DEVICE,
        dtype=DTYPE,
    )

    # --------------------------------------------------
    # 3. Run split-step solver to obtain exit fields
    # --------------------------------------------------

    solver = SplitStepSolver(
        use_checkpoint=False,
        use_fresnel=True,
    )

    result = solver.forward(
        delta_n_raw=delta_n_raw,
        voxel_size=VOXEL_SIZE,
        illumination=illumination,
        volume=sphere,
        distance_after_volume=DISTANCE,
        num_samples=NUM_SAMPLES,
        batch_size=BATCH_SIZE,
        resample=True,
        return_exit_fields=True,
    )

    fields = result["fields"]
    wavelengths = result["wavelengths"]
    weights = result["weights"]

    assert fields.shape[0] == NUM_SAMPLES
    assert fields.shape[-2:] == sphere.grid_shape[-2:]
    assert torch.is_complex(fields)

    assert wavelengths.shape == (NUM_SAMPLES,)
    assert weights.shape == (NUM_SAMPLES,)

    assert torch.isfinite(fields.real).all()
    assert torch.isfinite(fields.imag).all()
    assert torch.isfinite(wavelengths).all()
    assert torch.isfinite(weights).all()

    assert (wavelengths > 0).all()
    assert (weights >= 0).all()

    assert torch.allclose(
        weights.sum(),
        torch.ones_like(weights.sum()),
        rtol=1e-10,
        atol=1e-12,
    )

    print(f"Exit field shape: {tuple(fields.shape)}")
    print(f"Exit field dtype: {fields.dtype}")
    print(f"Number of sunlight samples: {NUM_SAMPLES}")
    print("PASS: Complex exit fields")
    print("PASS: Sample alignment and weights")

    # --------------------------------------------------
    # 4. Propagate exit fields to physical detector
    # --------------------------------------------------

    detector_irradiance = None

    for i in range(NUM_SAMPLES):
        image = far_field(
            exit_field=fields[i],
            wavelength=wavelengths[i],
            distance=DISTANCE,
            input_pitch=VOXEL_SIZE,
            output_shape=DETECTOR_SHAPE,
            detector_width=DETECTOR_WIDTH,
            detector_height=DETECTOR_HEIGHT,
        )

        weighted_image = image * weights[i]

        if detector_irradiance is None:
            detector_irradiance = weighted_image
        else:
            detector_irradiance = (
                detector_irradiance + weighted_image
            )

    assert detector_irradiance.shape == DETECTOR_SHAPE
    assert torch.isfinite(detector_irradiance).all()
    assert (detector_irradiance >= 0).all()

    print("\nDETECTOR")
    print("--------------------------------")
    print(f"Detector shape: {tuple(detector_irradiance.shape)}")
    print(f"Maximum irradiance: {detector_irradiance.max().item():.9e} W/m²")

    pixel_area = (
        DETECTOR_WIDTH
        * DETECTOR_HEIGHT
        / detector_irradiance.numel()
    )

    detected_power = (
        detector_irradiance.sum() * pixel_area
    )

    print(f"Detected power: {detected_power.item():.9e} W")

    assert detected_power.item() > 0
    print("PASS: Physical detector irradiance")

    # --------------------------------------------------
    # 5. Verify gradient reaches refractive-index volume
    # --------------------------------------------------

    # Use a spatially varying loss so the test checks
    # sensitivity to the projected image, not only
    # total detected power.

    height, width = DETECTOR_SHAPE

    x = torch.linspace(
        -1.0,
        1.0,
        width,
        device=DEVICE,
        dtype=DTYPE,
    )

    spatial_weight = (
        1.0 + x.square()
    ).unsqueeze(0).expand(height, -1)

    loss = (
        detector_irradiance * spatial_weight
    ).sum() * pixel_area

    loss.backward()

    assert delta_n_raw.grad is not None
    assert torch.isfinite(delta_n_raw.grad).all()

    grad_norm = delta_n_raw.grad.norm().item()

    print("\nGRADIENT")
    print("--------------------------------")
    print(f"Loss: {loss.item():.9e}")
    print(f"Gradient norm: {grad_norm:.9e}")

    assert grad_norm > 0.0

    print("PASS: Gradient reaches refractive-index volume")
    print("\nTEST 16 COMPLETED")


if __name__ == "__main__":
    main()
