
import math
import torch


def far_field(
    exit_field,
    wavelength,
    distance,
    input_pitch,
    output_shape,
    detector_width,
    detector_height,
):
    """
    Fraunhofer propagation onto a detector with fixed physical
    coordinates.

    exit_field: (..., Ny, Nx), complex
    wavelength: scalar vacuum wavelength in meters
    distance: propagation distance in meters
    input_pitch: exit-plane sampling pitch in meters
    output_shape: (height, width)
    detector_width, detector_height: meters

    Returns irradiance in W/m^2, assuming |exit_field|^2
    represents incident irradiance in W/m^2.

    The constant global propagation phase is omitted because
    it does not affect intensity.
    """
    if distance <= 0 or input_pitch <= 0:
        raise ValueError("distance and input_pitch must be positive")
    if detector_width <= 0 or detector_height <= 0:
        raise ValueError("Detector dimensions must be positive")

    wavelength = torch.as_tensor(
        wavelength,
        dtype=exit_field.real.dtype,
        device=exit_field.device,
    )

    if wavelength.numel() != 1 or bool((wavelength <= 0).item()):
        raise ValueError("wavelength must be a positive scalar")

    ny, nx = exit_field.shape[-2:]
    height, width = output_shape

    if height <= 0 or width <= 0:
        raise ValueError("Invalid detector resolution")

    device = exit_field.device
    dtype = exit_field.real.dtype

    x = (
        torch.arange(nx, device=device, dtype=dtype)
        - (nx - 1) / 2
    ) * input_pitch

    y = (
        torch.arange(ny, device=device, dtype=dtype)
        - (ny - 1) / 2
    ) * input_pitch

    X = (
        torch.arange(width, device=device, dtype=dtype)
        - (width - 1) / 2
    ) * (detector_width / width)

    Y = (
        torch.arange(height, device=device, dtype=dtype)
        - (height - 1) / 2
    ) * (detector_height / height)

    phase_x = (
        -2j * math.pi
        * X[:, None] * x[None, :]
        / (wavelength * distance)
    )

    phase_y = (
        -2j * math.pi
        * Y[:, None] * y[None, :]
        / (wavelength * distance)
    )

    kernel_x = torch.exp(phase_x)
    kernel_y = torch.exp(phase_y)

    # Separable Fourier integral evaluated directly on the
    # physical detector grid. No periodic output wraparound.
    spectrum = torch.matmul(
        torch.matmul(kernel_y, exit_field),
        kernel_x.transpose(-2, -1),
    )

    amplitude = (
        spectrum
        * input_pitch**2
        / (wavelength * distance)
    )

    return amplitude.abs().square()


def detector_power(
    irradiance,
    detector_width,
    detector_height,
):
    """Integrated optical power captured by the detector."""
    height, width = irradiance.shape[-2:]

    pixel_area = (
        detector_width * detector_height
        / (height * width)
    )

    return irradiance.sum(dim=(-2, -1)) * pixel_area
