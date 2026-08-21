import torch
import numpy as np
import PIL as Image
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





def generate_physical_target(png_path, target_resolution, screen_area_m2):
    # 1. Load image and convert to grayscale float
    img = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, target_resolution).astype(np.float32) / 255.0

    # 2. Linearize the PNG (Remove standard gamma encoding)
    # This transforms digital pixel values back to relative light intensity
    linear_target = np.power(img, 2.2)

    # 3. Normalize the map so its average value represents relative power distribution
    # Total sum will be scaled to match conservation of energy
    normalized_target = linear_target / np.sum(linear_target)

    # 4. Calculate total physical power input from sunlight
    # Assume AM1.5 direct solar spectrum (~1000 W/m² total, or ~120 W/m² visible light)
    solar_irradiance_input = 120.0  # W/m² (Visible spectrum)
    glass_aperture_area = 0.01  # e.g., 10cm x 10cm glass block = 0.01 m²
    total_power_watts = solar_irradiance_input * glass_aperture_area

    # 5. Distribute total power across the projection screen area
    # Irradiance = Total Power * (Pixel Relative Intensity / Pixel Area in m²)
    num_pixels = target_resolution[0] * target_resolution[1]
    pixel_area_m2 = screen_area_m2 / num_pixels

    target_irradiance_w_m2 = (
        normalized_target * total_power_watts / pixel_area_m2
    )

    return target_irradiance_w_m2


# Example usage:
# Target image resolution for your glass training simulation
# resolution = (512, 512)
# Physical area where the image is projected (e.g., a 30cm x 30cm screen)
# screen_size_m2 = 0.3 * 0.3

# target_irradiance = generate_physical_target(
#    "target.png", resolution, screen_size_m2
#)
# print(f"Max target irradiance: {np.max(target_irradiance):.2f} W/m²")
# print(f"Mean target irradiance: {np.mean(target_irradiance):.2f} W/m²")
