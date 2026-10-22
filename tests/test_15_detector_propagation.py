
import math

import torch

from optics.detector import far_field, detector_power


DTYPE = torch.float64
DEVICE = "cpu"

WAVELENGTH = 550e-9
DISTANCE = 1.5

APERTURE_WIDTH = 500e-6

DETECTOR_WIDTH = 0.03
DETECTOR_HEIGHT = 0.03
DETECTOR_SHAPE = (256, 256)

INCIDENT_IRRADIANCE = 120.0


def make_square_aperture(pitch):
    # Use a fixed, exactly represented 500 um aperture.
    aperture_pixels = round(APERTURE_WIDTH / pitch)

    if not math.isclose(
        aperture_pixels * pitch,
        APERTURE_WIDTH,
        rel_tol=0,
        abs_tol=1e-12,
    ):
        raise ValueError("Pitch must divide aperture width")

    # Include surrounding zero field.
    n = aperture_pixels * 2

    field = torch.zeros(
        (n, n),
        dtype=torch.complex128,
        device=DEVICE,
    )

    start = (n - aperture_pixels) // 2
    end = start + aperture_pixels

    field[start:end, start:end] = math.sqrt(
        INCIDENT_IRRADIANCE
    )

    return field


def analytic_square_diffraction():
    height, width = DETECTOR_SHAPE

    x = (
        torch.arange(width, dtype=DTYPE)
        - (width - 1) / 2
    ) * (DETECTOR_WIDTH / width)

    y = (
        torch.arange(height, dtype=DTYPE)
        - (height - 1) / 2
    ) * (DETECTOR_HEIGHT / height)

    X, Y = torch.meshgrid(x, y, indexing="xy")

    argument_x = (
        APERTURE_WIDTH * X / (WAVELENGTH * DISTANCE)
    )
    argument_y = (
        APERTURE_WIDTH * Y / (WAVELENGTH * DISTANCE)
    )

    # torch.sinc(t) = sin(pi*t)/(pi*t)
    intensity = (
        INCIDENT_IRRADIANCE
        * APERTURE_WIDTH**4
        / (WAVELENGTH * DISTANCE)**2
        * torch.sinc(argument_x).square()
        * torch.sinc(argument_y).square()
    )

    return intensity


def calculate(pitch):
    field = make_square_aperture(pitch)

    intensity = far_field(
        exit_field=field,
        wavelength=WAVELENGTH,
        distance=DISTANCE,
        input_pitch=pitch,
        output_shape=DETECTOR_SHAPE,
        detector_width=DETECTOR_WIDTH,
        detector_height=DETECTOR_HEIGHT,
    )

    return field, intensity


def main():
    print("\nTEST 15: DETECTOR PROPAGATION")
    print("--------------------------------")

    # 500 um / 50 = 10 um
    # 500 um / 100 = 5 um
    # 500 um / 200 = 2.5 um
    pitches = [10e-6, 5e-6, 2.5e-6]

    analytic = analytic_square_diffraction()
    errors = []

    for pitch in pitches:
        field, result = calculate(pitch)

        normalized_result = result / result.max()
        normalized_analytic = analytic / analytic.max()

        mse = (
            (normalized_result - normalized_analytic)
            .square()
            .mean()
            .item()
        )

        power_in = (
            field.abs().square().sum().item()
            * pitch**2
        )

        power_out = detector_power(
            result,
            DETECTOR_WIDTH,
            DETECTOR_HEIGHT,
        ).item()

        captured_fraction = power_out / power_in

        print(f"\nInput pitch: {pitch * 1e6:.2f} um")
        print(f"Exit grid: {tuple(field.shape)}")
        print(f"Normalized analytic MSE: {mse:.9e}")
        print(f"Input power: {power_in:.9e} W")
        print(f"Detector power: {power_out:.9e} W")
        print(f"Captured fraction: {captured_fraction:.6f}")

        assert torch.isfinite(result).all()
        assert (result >= 0).all()
        assert power_out > 0
        assert captured_fraction <= 1.01

        errors.append(mse)

    print("\nConvergence:")
    for pitch, error in zip(pitches, errors):
        print(f"{pitch * 1e6:.2f} um: {error:.9e}")

    # Finer discretization should approach the analytic result.
    assert errors[-1] < errors[0]
    assert errors[-1] < 1e-4

    # Test gradient propagation through the detector.
    field, _ = calculate(10e-6)

    field = field.detach().requires_grad_(True)

    result = far_field(
        exit_field=field,
        wavelength=WAVELENGTH,
        distance=DISTANCE,
        input_pitch=10e-6,
        output_shape=DETECTOR_SHAPE,
        detector_width=DETECTOR_WIDTH,
        detector_height=DETECTOR_HEIGHT,
    )

    # Use a nonuniform objective so the gradient is meaningful.
    objective = result[
        DETECTOR_SHAPE[0] // 2,
        DETECTOR_SHAPE[1] // 2,
    ]

    objective.backward()

    assert field.grad is not None
    assert torch.isfinite(field.grad).all()
    assert field.grad.abs().max().item() > 0

    print("\nPASS: Analytic diffraction comparison")
    print("PASS: Spatial sampling convergence")
    print("PASS: Detector power sanity check")
    print("PASS: Differentiable detector")
    print("TEST 15 COMPLETED")


if __name__ == "__main__":
    main()
