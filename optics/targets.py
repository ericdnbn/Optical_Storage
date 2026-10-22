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
    png_path=None,
    target_resolution=None,
    screen_area_m2=None,
    target_power_watts=None,
    dtype=torch.float64,
    target=None,
):
    """
    Convert a PNG or generated target tensor into a physical
    irradiance distribution (W/m²).

    Parameters
    ----------
    png_path : str or None
        Path to a PNG target.

    target_resolution : tuple[int, int]
        Output resolution (height, width).

    screen_area_m2 : float
        Physical area occupied by the target image.

    target_power_watts : float
        Total optical power assigned to the target.

    dtype : torch.dtype
        Output tensor dtype.

    target : torch.Tensor or None
        Generated target image. Expected shape (H, W)
        with nonnegative intensity values.

    Returns
    -------
    torch.Tensor
        Target irradiance in W/m², normalized so its
        integrated power equals target_power_watts.
    """

    import torch
    import torch.nn.functional as F

    if (png_path is None) == (target is None):
        raise ValueError(
            "Provide exactly one of png_path or target"
        )

    if target_resolution is None:
        if target is None:
            raise ValueError(
                "target_resolution is required for PNG targets"
            )
        target_resolution = tuple(target.shape)

    height, width = map(int, target_resolution)

    if height <= 0 or width <= 0:
        raise ValueError("Invalid target resolution")

    if screen_area_m2 is None or screen_area_m2 <= 0:
        raise ValueError("screen_area_m2 must be positive")

    if target_power_watts is None or target_power_watts <= 0:
        raise ValueError("target_power_watts must be positive")

    if target is not None:

        image = torch.as_tensor(
            target,
            dtype=dtype,
        )

        if image.ndim != 2:
            raise ValueError(
                "Generated target must have shape (H, W)"
            )

        if image.shape != (height, width):
            image = F.interpolate(
                image[None, None],
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[0, 0]

        # Generated tensors are already linear intensity
        # distributions; do not apply sRGB conversion.

    else:

        image = png_to_grayscale(
            path=png_path,
            output_shape=(height, width),
            dtype=dtype,
        )

        # PNG grayscale values are assumed to be sRGB encoded.
        image = image.clamp(0.0, 1.0)

        image = torch.where(
            image <= 0.04045,
            image / 12.92,
            ((image + 0.055) / 1.055) ** 2.4,
        )

    if not torch.isfinite(image).all():
        raise ValueError("Target contains NaN or Inf")

    if (image < 0).any():
        raise ValueError("Target intensity must be nonnegative")

    pixel_area_m2 = screen_area_m2 / (height * width)

    total = image.sum() * pixel_area_m2

    if total <= 0:
        raise ValueError("Target contains no optical intensity")

    physical_target = (
        image * (target_power_watts / total)
    )

    return physical_target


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


# =============================================================
# Targets tied to a physically defined observation region
# =============================================================

def vertical_line_on_region(
    region,
    *,
    sigma_m,
    peak_irradiance_w_m2=None,
    target_power_watts=None,
    center_x_m=0.0,
    device='cpu',
    dtype=torch.float64,
):
    """Gaussian vertical stripe on the discovered physical x/y coordinates.

    Exactly one of peak_irradiance_w_m2 or target_power_watts is required.
    Width sigma_m is in METERS, not pixels. A prescribed total power is a
    target choice, NOT an assertion that the sphere can deliver that power.
    """
    if sigma_m <= 0:
        raise ValueError('sigma_m must be positive')
    if (peak_irradiance_w_m2 is None) == (target_power_watts is None):
        raise ValueError('Specify exactly one of peak irradiance or target power')
    x = (torch.arange(region.pixels, device=device, dtype=dtype)
         - (region.pixels - 1)/2) * region.pixel_pitch_m
    pattern = torch.exp(-0.5 * ((x - center_x_m) / sigma_m)**2)
    pattern = pattern[None,:].expand(region.pixels,-1).clone()
    if target_power_watts is not None:
        return scale_target_to_power(pattern, region.area_m2, target_power_watts)
    if peak_irradiance_w_m2 < 0:
        raise ValueError('Peak irradiance cannot be negative')
    return pattern * peak_irradiance_w_m2


def png_target_on_region(
    png_path,
    region,
    *,
    target_power_watts,
    dtype=torch.float64,
):
    """Existing sRGB PNG workflow using the discovered observation area."""
    return generate_physical_target(
        png_path=png_path,
        target_resolution=(region.pixels, region.pixels),
        screen_area_m2=region.area_m2,
        target_power_watts=target_power_watts,
        dtype=dtype,
    )


def integrated_target_power(target, region):
    """Numerical target power in W on the physical observation plane."""
    if tuple(target.shape) != (region.pixels, region.pixels):
        raise ValueError('Target dimensions do not match observation region')
    return target.sum() * region.pixel_area_m2


# =============================================================
# Physical ROI masks for contrast optimization (no power target)
# =============================================================

def stripe_region_masks(region, *, sigma_m, center_x_m=0.0,
                        core_sigma=1.0, background_start_sigma=2.0,
                        background_end_sigma=None, device='cpu',
                        dtype=torch.float64):
    """Return (stripe_mask, background_mask) on physical coordinates.

    sigma_m describes the desired Gaussian stripe scale in meters, not pixels.
    Core and background are disjoint. Background is outside 2*sigma by
    default, optionally restricted to a finite surrounding band.
    Masks are spatial selection regions, NOT prescribed irradiance targets.
    """
    if sigma_m <= 0 or core_sigma <= 0 or background_start_sigma <= core_sigma:
        raise ValueError('Require sigma_m>0 and 0<core_sigma<background_start_sigma')
    if background_end_sigma is not None and background_end_sigma <= background_start_sigma:
        raise ValueError('background_end_sigma must exceed background_start_sigma')
    x = (torch.arange(region.pixels, device=device, dtype=dtype)
         - (region.pixels - 1) / 2) * region.pixel_pitch_m
    d = (x - center_x_m).abs()
    core = d <= core_sigma * sigma_m
    background = d >= background_start_sigma * sigma_m
    if background_end_sigma is not None:
        background = background & (d <= background_end_sigma * sigma_m)
    if not bool(core.any()) or not bool(background.any()):
        raise ValueError('Stripe/background regions unresolved on this observation grid; '
                         'increase resolution or adjust physical stripe width')
    return (core[None, :].expand(region.pixels, -1).clone(),
            background[None, :].expand(region.pixels, -1).clone())
