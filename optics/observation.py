import torch
import torch.nn.functional as F


def intensity(field):
    """
    Convert a complex optical field into normalized intensity.

    Parameters
    ----------
    field : torch.Tensor
        Complex optical field.

    Returns
    -------
    torch.Tensor
        Normalized intensity image.
    """

    image = torch.abs(field) ** 2

    image = image / image.max()

    return image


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


def observe(field, output_shape=None):
    """
    Convert a propagated complex field into an observed image.

    Parameters
    ----------
    field : complex tensor

    output_shape : tuple or None

    Returns
    -------
    image : tensor
    """

    image = intensity(field)

    if output_shape is not None:

        image = resize_image(
            image,
            output_shape
        )

    return image