import torch

def optics_mse(intensity, target):
    mse = torch.mean(
        (intensity - target) ** 2
    )

    return mse

def optics_cosine(intensity, target, dim):
    cosine = 1 - torch.nn.functional.cosine_similarity(
        intensity.flatten(),
        target.flatten(),
        dim=0
    )

    return cosine


def masked_mean(values, mask):
    if mask.any():
        return values[mask].mean()
    return torch.tensor(
        0.0,
        device=values.device,
        dtype=values.dtype,
    )

def optics_total_variation(delta_n, volume):
    """
    Masked Total Variation regularization.

    Computes TV only between neighboring voxels that are
    both inside the optical object.

    Parameters
    ----------
    delta_n : Tensor
        Trainable refractive index perturbation.
        Shape:
            (Nz, Ny, Nx)

    volume : Volume
        Optical volume containing object_mask.

    Returns
    -------
    Tensor
        Scalar TV penalty.
    """

    mask = volume.object_mask.bool()

    # ----------------------------
    # z-direction
    # ----------------------------

    valid_z = mask[1:, :, :] & mask[:-1, :, :]

    dz = delta_n[1:, :, :] - delta_n[:-1, :, :]

    tv_z = masked_mean(dz.abs(), valid_z)

    # ----------------------------
    # y-direction
    # ----------------------------

    valid_y = mask[:, 1:, :] & mask[:, :-1, :]

    dy = delta_n[:, 1:, :] - delta_n[:, :-1, :]

    tv_y = masked_mean(dy.abs(), valid_y)

    # ----------------------------
    # x-direction
    # ----------------------------

    valid_x = mask[:, :, 1:] & mask[:, :, :-1]

    dx = delta_n[:, :, 1:] - delta_n[:, :, :-1]

    tv_x = masked_mean(dx.abs(), valid_x)

    return tv_z + tv_y + tv_x