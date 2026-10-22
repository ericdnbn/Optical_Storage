import torch
import torch.nn.functional as F


def resize_image(image, output_shape):
    """
    Resize an intensity image to the requested resolution.

    Parameters
    ----------
    image : torch.Tensor
        2D intensity image.

    output_shape : tuple
        (height, width)

    Returns
    -------
    torch.Tensor
    """

    image = image.unsqueeze(0).unsqueeze(0)

    image = F.interpolate(
        image,
        size=output_shape,
        mode="bilinear",
        align_corners=False
    )

    return image.squeeze(0).squeeze(0)


def observe(
    detector_irradiance,
    output_shape=None,
):
    """
    Simulate an observation sensor.

    Parameters
    ----------
    detector_input : tensor
        Optical intensity incident on the detector.

    output_shape : tuple or None
        Detector resolution.

    Returns
    -------
    image : tensor
        Detector image.
    """

    image = detector_irradiance

    if output_shape is not None:

        image = resize_image(
            image,
            output_shape,
        )

    return image