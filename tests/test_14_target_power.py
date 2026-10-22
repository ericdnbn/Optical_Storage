
from pathlib import Path
import math

import torch

import tempfile

import numpy as np
from PIL import Image

from optics.targets import generate_physical_target, vertical_line
from optics.solar_sampler import SolarSampler


ROOT = Path(__file__).resolve().parents[1]

DIAMETER = 500e-6

DETECTOR_WIDTH = 0.03
DETECTOR_HEIGHT = 0.03
DETECTOR_RESOLUTION = (256, 256)

TARGET_POWER_FRACTION = 0.25

def test_png_target_conversion(target_power, detector_area):
    """
    Validate the complete PNG -> physical irradiance pipeline.
    """

    height, width = DETECTOR_RESOLUTION

    # Create a known grayscale image in memory.
    # A temporary file tests actual PNG loading.
    pixels = np.zeros((height, width), dtype=np.uint8)

    center = width // 2
    pixels[:, center - 3:center + 3] = 255

    with tempfile.TemporaryDirectory() as temp_dir:
        png_path = Path(temp_dir) / "test_vertical_line.png"

        Image.fromarray(pixels, mode="L").save(png_path)

        target = generate_physical_target(
            png_path=str(png_path),
            target_resolution=DETECTOR_RESOLUTION,
            screen_area_m2=detector_area,
            target_power_watts=target_power,
            dtype=torch.float64,
        )

    assert isinstance(target, torch.Tensor)
    assert target.shape == DETECTOR_RESOLUTION
    assert target.dtype == torch.float64
    assert torch.isfinite(target).all()
    assert (target >= 0).all()

    pixel_area = detector_area / target.numel()
    recovered_power = target.sum().item() * pixel_area

    relative_error = (
        abs(recovered_power - target_power)
        / max(target_power, 1e-30)
    )

    # The image should remain a vertical line.
    center_column = target[:, center].mean()
    edge_column = target[:, 0].mean()

    assert center_column > edge_column
    assert relative_error < 1e-10

    print("\nPNG TARGET CONVERSION")
    print("----------------------")
    print(f"Target shape: {tuple(target.shape)}")
    print(f"Target power: {target_power:.9e} W")
    print(f"Recovered power: {recovered_power:.9e} W")
    print(f"Relative error: {relative_error:.3e}")
    print("PASS: PNG loading")
    print("PASS: Grayscale to linear irradiance")
    print("PASS: Physical power normalization")


def main():
    sampler = SolarSampler(
        spectrum_path=str(ROOT / "data" / "ASTMG173.csv"),
        wavelength_range_nm=(400.0, 700.0),
        solar_radius_deg=0.2666,
        limb_darkening_u=0.6,
        scramble=True,
        seed=42,
        device="cpu",
        dtype=torch.float64,
    )

    solar_irradiance = float(
        sampler.band_irradiance_w_m2.item()
    )

    aperture_area = math.pi * (DIAMETER / 2) ** 2
    available_power = solar_irradiance * aperture_area
    target_power = TARGET_POWER_FRACTION * available_power

    detector_area = DETECTOR_WIDTH * DETECTOR_HEIGHT

    # Generate a normalized vertical-line intensity distribution.
    target = vertical_line(
        N=DETECTOR_RESOLUTION[0],
        sigma=6,
    ).to(dtype=torch.float64)

    # Convert relative intensity into physical irradiance (W/m²).
    pixel_area = detector_area / target.numel()

    target = (
        target / target.sum()
        * target_power / pixel_area
    )

    assert isinstance(target, torch.Tensor)
    assert target.shape == DETECTOR_RESOLUTION
    assert torch.isfinite(target).all()
    assert (target >= 0).all()

    pixel_area = detector_area / target.numel()
    recovered_power = target.sum().item() * pixel_area

    relative_error = (
        abs(recovered_power - target_power)
        / max(target_power, 1e-30)
    )

    print("\nTEST 14: PHYSICAL TARGET POWER")
    print("--------------------------------")
    print(f"Solar irradiance: {solar_irradiance:.6f} W/m²")
    print(f"Aperture area: {aperture_area:.9e} m²")
    print(f"Available power: {available_power:.9e} W")
    print(f"Target fraction: {TARGET_POWER_FRACTION:.2%}")
    print(f"Target power: {target_power:.9e} W")
    print(f"Recovered power: {recovered_power:.9e} W")
    print(f"Relative error: {relative_error:.3e}")
    print(f"Maximum target irradiance: {target.max().item():.6f} W/m²")

    assert 0 < target_power <= available_power
    assert relative_error < 1e-10

    print("\nPASS: Physical target normalization")

    test_png_target_conversion(
        target_power=target_power,
        detector_area=detector_area,
    )
    print("TEST 14 COMPLETED")


if __name__ == "__main__":
    main()
