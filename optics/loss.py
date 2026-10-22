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

# =============================================================
# Contrast objective: no arbitrary target irradiance
# =============================================================

def stripe_contrast_metrics(intensity, baseline, stripe_mask, background_mask,
                            eps=1e-12):
    """Differentiable metrics in W/m² for fixed observation coordinates.

    baseline is the *unmodified sphere* under the SAME illumination samples.
    Mask means represent area means for equal-area observation pixels.
    """
    if intensity.ndim != 2 or baseline.shape != intensity.shape:
        raise ValueError('intensity and baseline must be matching 2D arrays')
    if stripe_mask.shape != intensity.shape or background_mask.shape != intensity.shape:
        raise ValueError('masks must match intensity shape')
    if not bool(stripe_mask.any()) or not bool(background_mask.any()):
        raise ValueError('both masks must be nonempty')
    if bool((stripe_mask & background_mask).any()):
        raise ValueError('stripe and background masks must not overlap')
    stripe = intensity[stripe_mask].mean()
    background = intensity[background_mask].mean()
    baseline_stripe = baseline[stripe_mask].mean()
    baseline_background = baseline[background_mask].mean()
    scale = baseline_background.clamp_min(eps)
    return {
        'stripe_irradiance': stripe,
        'background_irradiance': background,
        'baseline_stripe_irradiance': baseline_stripe,
        'baseline_background_irradiance': baseline_background,
        'contrast_ratio': stripe / background.clamp_min(eps),
        'stripe_gain_vs_baseline': (stripe - baseline_stripe) / scale,
        'background_change_vs_baseline': (background - baseline_background) / scale,
    }


def stripe_contrast_loss(intensity, baseline, stripe_mask, background_mask,
                         background_penalty=0.5, contrast_weight=0.25,
                         eps=1e-12):
    """Minimize negative baseline-relative stripe gain plus background penalties.

    The loss is dimensionless. No target power or target peak is specified.
    baseline should be detached and computed on identical illumination samples.
    contrast_weight rewards stripe-vs-background separation; background_penalty
    discourages brightening the surrounding region. Both are objective choices,
    not physics-derived tolerances.
    """
    if background_penalty < 0 or contrast_weight < 0:
        raise ValueError('Loss weights must be nonnegative')
    m = stripe_contrast_metrics(intensity, baseline, stripe_mask, background_mask, eps)
    scale = m['baseline_background_irradiance'].clamp_min(eps)
    stripe_gain = (m['stripe_irradiance'] - m['baseline_stripe_irradiance']) / scale
    background_gain = (m['background_irradiance'] - m['baseline_background_irradiance']) / scale
    separation = (m['stripe_irradiance'] - m['background_irradiance']) / scale
    return (-stripe_gain
            + background_penalty * torch.relu(background_gain)
            - contrast_weight * separation)


def stripe_image_loss(
    intensity,
    stripe_mask,
    background_mask,
    uniformity_weight=0.5,
    confinement_weight=0.5,
    eps=1e-12,
):
    """
    Optimize a bright, continuous vertical stripe.

    Assumes image shape [Ny, Nx], with the vertical
    stripe extending along the y-axis.

    All three terms are dimensionless.
    """

    if intensity.ndim != 2:
        raise ValueError("intensity must be 2D")

    if stripe_mask.shape != intensity.shape:
        raise ValueError("stripe_mask shape mismatch")

    if background_mask.shape != intensity.shape:
        raise ValueError("background_mask shape mismatch")

    if not bool(stripe_mask.any()):
        raise ValueError("stripe_mask is empty")

    if not bool(background_mask.any()):
        raise ValueError("background_mask is empty")

    if bool((stripe_mask & background_mask).any()):
        raise ValueError("stripe and background overlap")

    # 1. Stripe-to-background contrast
    stripe_mean = intensity[stripe_mask].mean()
    background_mean = intensity[background_mask].mean()

    contrast_loss = (
        torch.log(background_mean.clamp_min(eps))
        - torch.log(stripe_mean.clamp_min(eps))
    )

    # 2. Uniformity along the vertical direction
    #
    # Calculate mean stripe irradiance in each row.
    stripe_counts = stripe_mask.sum(dim=1)
    valid_rows = stripe_counts > 0

    row_means = (
        (intensity * stripe_mask).sum(dim=1)
        / stripe_counts.clamp_min(1)
    )[valid_rows]

    uniformity_loss = (
        row_means.var(unbiased=False)
        / row_means.mean().square().clamp_min(eps)
    )

    # 3. Horizontal confinement
    #
    # Penalize irradiance in the designated background
    # relative to the desired stripe.
    confinement_loss = (
        background_mean
        / stripe_mean.clamp_min(eps)
    )

    total_loss = (
        contrast_loss
        + uniformity_weight * uniformity_loss
        + confinement_weight * confinement_loss
    )

    return total_loss