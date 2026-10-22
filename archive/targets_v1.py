import torch
import numpy as np
from PIL import Image
import cv2


def vertical_line(N, sigma):
    """
    Create a vertical Gaussian line target.

    Parameters
    ----------
    N : int
        Image resolution.

    sigma : float
        Gaussian width in pixels.

    Returns
    -------
    torch.Tensor
        Shape (N, N), normalized to [0, 1].
    """

    x = torch.arange(N)

    line = torch.exp(
        -(x - N//2)**2 / (2 * sigma**2)
    )

    target = line.repeat(N, 1)

    return target


def checkerboard(
    N,
    num_checks=8,
    normalize=True,
):
    """
    Create a black-and-white checkerboard target.

    Parameters
    ----------
    N : int
        Image resolution.

    num_checks : int
        Number of checkerboard squares along each axis.

    normalize : bool
        Normalize output to [0, 1].

    Returns
    -------
    torch.Tensor
        Shape (N, N).
    """

    rows = torch.arange(N).unsqueeze(1)
    cols = torch.arange(N).unsqueeze(0)

    check_size = N / num_checks

    pattern = (
        torch.floor(rows / check_size)
        + torch.floor(cols / check_size)
    ) % 2

    image = pattern.to(torch.float64)

    if normalize:
        image = image / image.max()

    return image


def png_to_grayscale(
    path,
    output_shape,
    dtype=torch.float64,
):
    """
    Load a PNG, convert it to grayscale, preserve its aspect ratio,
    and place it centered on a black canvas.

    Parameters
    ----------
    path : str or Path
        Path to the PNG image.

    output_shape : tuple[int, int]
        Desired output shape as (height, width).

    dtype : torch.dtype
        Tensor dtype.

    Returns
    -------
    torch.Tensor
        Grayscale target with shape (height, width),
        normalized to [0, 1].
        The image aspect ratio is preserved and unused
        space is filled with black.
    """

    target_height, target_width = output_shape

    image = Image.open(path).convert("L")

    # --------------------------------------------------
    # Determine scale that fits the entire image
    # inside the target canvas.
    # --------------------------------------------------

    scale = min(
        target_width / image.width,
        target_height / image.height,
    )

    new_width = max(1, round(image.width * scale))
    new_height = max(1, round(image.height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )

    # --------------------------------------------------
    # Create black canvas
    # --------------------------------------------------

    canvas = Image.new(
        "L",
        (target_width, target_height),
        color=0,
    )

    # --------------------------------------------------
    # Center resized image
    # --------------------------------------------------

    left = (target_width - new_width) // 2
    top = (target_height - new_height) // 2

    canvas.paste(
        image,
        (left, top),
    )

    # --------------------------------------------------
    # Convert to tensor
    # --------------------------------------------------

    array = np.asarray(
        canvas,
        dtype=np.float64,
    )

    target = torch.from_numpy(array).to(dtype)

    # Convert 8-bit grayscale to relative irradiance
    # target values in [0, 1].
    target = target / 255.0

    return target





def generate_physical_target(
    png_path,
    target_resolution,
    screen_area_m2,
    target_power_watts,
    dtype=torch.float64,
):
    """
    Convert a grayscale PNG into a physical irradiance target.

    The returned tensor is in W/m^2.

    The integrated target power equals target_power_watts
    over the specified detector area.

    This enforces a power budget, but does not guarantee
    that the requested spatial pattern is optically achievable.
    """

    if screen_area_m2 <= 0:
        raise ValueError("screen_area_m2 must be positive")

    if target_power_watts < 0:
        raise ValueError("target_power_watts cannot be negative")

    height, width = target_resolution

    if height <= 0 or width <= 0:
        raise ValueError("Invalid target resolution")

    image = png_to_grayscale(
        path=png_path,
        output_shape=target_resolution,
        dtype=dtype,
    )

    # PNG values are assumed to use standard sRGB encoding.
    # Convert them to linear relative intensity.
    image = image.clamp(0.0, 1.0)

    linear = torch.where(
        image <= 0.04045,
        image / 12.92,
        ((image + 0.055) / 1.055) ** 2.4,
    )

    total_weight = linear.sum()

    if total_weight <= 0:
        raise ValueError("Target image contains no light")

    pixel_area_m2 = screen_area_m2 / (height * width)

    target = (
        linear / total_weight
        * target_power_watts / pixel_area_m2
    )

    return target


def scale_target_to_power(pattern, screen_area_m2, target_power_watts):
    """Scale a nonnegative 2D linear-intensity pattern to total detector power (W).

    Returns irradiance (W/m^2). No per-prediction normalization occurs.
    """
    image = torch.as_tensor(pattern)
    if image.ndim != 2 or not image.is_floating_point():
        raise ValueError('pattern must be a floating-point 2D tensor')
    if not bool(torch.isfinite(image).all()) or bool((image < 0).any()):
        raise ValueError('pattern must be finite and nonnegative')
    if screen_area_m2 <= 0 or target_power_watts <= 0:
        raise ValueError('area and target power must be positive')
    total = image.sum()
    if bool(total <= 0):
        raise ValueError('pattern contains no light')
    pixel_area = screen_area_m2 / image.numel()
    return (image / total) * (target_power_watts / pixel_area)
