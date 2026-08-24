import torch

from torch.utils.checkpoint import checkpoint

from .base import OpticalSolver


# =====================================================
# Material geometry
# =====================================================

def embed_mask_in_grid(volume):

    grid_mask = torch.zeros(
        volume.grid_shape,
        dtype=volume.dtype,
        device=volume.device,
    )

    z0 = volume.padding_voxels
    z1 = z0 + volume.object_voxels

    y0 = volume.padding_voxels
    y1 = y0 + volume.object_voxels

    x0 = volume.padding_voxels
    x1 = x0 + volume.object_voxels

    grid_mask[
        z0:z1,
        y0:y1,
        x0:x1,
    ] = volume.object_mask

    return grid_mask


def embed_volume_in_grid(
    volume,
    delta_n_raw,
):

    grid_delta_n = torch.zeros(
        volume.grid_shape,
        dtype=volume.dtype,
        device=volume.device,
    )

    z0 = volume.padding_voxels
    z1 = z0 + volume.object_voxels

    y0 = volume.padding_voxels
    y1 = y0 + volume.object_voxels

    x0 = volume.padding_voxels
    x1 = x0 + volume.object_voxels

    grid_delta_n[
        z0:z1,
        y0:y1,
        x0:x1,
    ] = (
        delta_n_raw
        * volume.object_mask
    )

    return grid_delta_n


def build_refractive_index_volume(
    volume,
    delta_n_raw,
    background_index=1.0,
):

    mask = embed_mask_in_grid(
        volume
    )

    delta_n = embed_volume_in_grid(
        volume,
        delta_n_raw,
    )

    return (
        background_index
        + mask
        * (
            volume.base_index
            - background_index
        )
        + delta_n
    )


# =====================================================
# Sphere boundary geometry
# =====================================================

def build_boundary_masks(
    grid_mask,
):
    """
    Determine where forward-propagating light enters and exits
    the physical object between z slices.

    Returns
    -------
    entry_masks : bool tensor [Nz, Ny, Nx]
    exit_masks  : bool tensor [Nz, Ny, Nx]
    """

    inside = (
        grid_mask > 0.5
    )

    previous = torch.zeros_like(
        inside
    )

    previous[1:] = inside[:-1]

    following = torch.zeros_like(
        inside
    )

    following[:-1] = inside[1:]

    entry_masks = (
        inside
        & ~previous
    )

    exit_masks = (
        inside
        & ~following
    )

    return (
        entry_masks,
        exit_masks,
    )


def build_sphere_surface_normals(
    volume,
    voxel_size,
):
    """
    Analytic outward normals for a sphere centered on the
    simulation grid.

    Returns
    -------
    normals : tensor [3, Nz, Ny, Nx]
    """

    Nz, Ny, Nx = volume.grid_shape

    device = volume.device
    dtype = volume.dtype

    x = (
        torch.arange(
            Nx,
            device=device,
            dtype=dtype,
        )
        - (Nx - 1) / 2
    ) * voxel_size

    y = (
        torch.arange(
            Ny,
            device=device,
            dtype=dtype,
        )
        - (Ny - 1) / 2
    ) * voxel_size

    z = (
        torch.arange(
            Nz,
            device=device,
            dtype=dtype,
        )
        - (Nz - 1) / 2
    ) * voxel_size

    Z, Y, X = torch.meshgrid(
        z,
        y,
        x,
        indexing="ij",
    )

    radius = torch.sqrt(
        X**2
        + Y**2
        + Z**2
    )

    eps = torch.finfo(dtype).eps

    radius = torch.clamp(
        radius,
        min=eps,
    )

    normals = torch.stack(
        (
            X / radius,
            Y / radius,
            Z / radius,
        ),
        dim=0,
    )

    return normals


# =====================================================
# Fresnel physics
# =====================================================

def fresnel_unpolarized_transmission(
    n1,
    n2,
    cos_theta_i,
):
    """
    Unpolarized Fresnel POWER transmission.

    The scalar field convention is:

        irradiance = |field|²

    Therefore apply sqrt(T) to the field.

    Supports tensor-valued n1/n2/cos(theta).
    """

    cos_theta_i = torch.clamp(
        torch.abs(cos_theta_i),
        min=0.0,
        max=1.0,
    )

    n1 = torch.as_tensor(
        n1,
        dtype=cos_theta_i.dtype,
        device=cos_theta_i.device,
    )

    n2 = torch.as_tensor(
        n2,
        dtype=cos_theta_i.dtype,
        device=cos_theta_i.device,
    )

    sin2_theta_i = (
        1.0
        - cos_theta_i**2
    )

    sin2_theta_t = (
        (n1 / n2) ** 2
        * sin2_theta_i
    )

    total_internal_reflection = (
        sin2_theta_t > 1.0
    )

    cos_theta_t = torch.sqrt(
        torch.clamp(
            1.0 - sin2_theta_t,
            min=0.0,
        )
    )

    eps = torch.finfo(
        cos_theta_i.dtype
    ).eps

    Rs = (
        (
            n1 * cos_theta_i
            - n2 * cos_theta_t
        )
        /
        (
            n1 * cos_theta_i
            + n2 * cos_theta_t
            + eps
        )
    ) ** 2

    Rp = (
        (
            n1 * cos_theta_t
            - n2 * cos_theta_i
        )
        /
        (
            n1 * cos_theta_t
            + n2 * cos_theta_i
            + eps
        )
    ) ** 2

    R = (
        0.5
        * (Rs + Rp)
    )

    T = (
        1.0
        - R
    )

    T = torch.where(
        total_internal_reflection,
        torch.zeros_like(T),
        T,
    )

    return torch.clamp(
        T,
        min=0.0,
        max=1.0,
    )


# =====================================================
# Angular Spectrum propagation
# =====================================================

def make_transfer_function_batch(
    wavelengths,
    voxel_size,
    N,
    z,
    refractive_index=1.0,
):

    dtype = wavelengths.dtype
    device = wavelengths.device

    wavelength_batch = (
        wavelengths[:, None, None]
    )

    k = (
        2.0
        * torch.pi
        * refractive_index
        / wavelength_batch
    )

    fx = torch.fft.fftfreq(
        N,
        d=voxel_size,
        device=device,
        dtype=dtype,
    )

    fy = torch.fft.fftfreq(
        N,
        d=voxel_size,
        device=device,
        dtype=dtype,
    )

    FX, FY = torch.meshgrid(
        fx,
        fy,
        indexing="ij",
    )

    kx = (
        2.0
        * torch.pi
        * FX
    )[None]

    ky = (
        2.0
        * torch.pi
        * FY
    )[None]

    kz2 = (
        k**2
        - kx**2
        - ky**2
    )

    complex_dtype = (
        torch.complex128
        if dtype == torch.float64
        else torch.complex64
    )

    kz = torch.sqrt(
        kz2.to(complex_dtype)
    )

    return torch.exp(
        1j * kz * z
    )


def propagate(
    fields,
    transfer_function,
):

    spectrum = torch.fft.fft2(
        fields,
        dim=(-2, -1),
    )

    return torch.fft.ifft2(
        spectrum
        * transfer_function,
        dim=(-2, -1),
    )


# =====================================================
# Phase screen
# =====================================================

def phase_delay_from_index_map_batch(
    n_layer,
    wavelengths,
    voxel_size,
    background_index=1.0,
):

    return (
        2.0
        * torch.pi
        * (
            n_layer[None]
            - background_index
        )
        * voxel_size
        / wavelengths[:, None, None]
    )


# =====================================================
# Local field direction
# =====================================================

def local_wavevector_direction(
    fields,
    wavelengths,
    refractive_index_map,
    voxel_size,
):
    """
    Estimate the local forward wavevector from the complex field.

    Uses

        grad(phi) =
        Im(conj(E) grad(E)) / |E|²

    which avoids explicit phase unwrapping.

    Returns
    -------
    k_hat : tensor [B, 3, N, N]
    """

    dE_dx = (
        torch.roll(
            fields,
            shifts=-1,
            dims=-1,
        )
        - torch.roll(
            fields,
            shifts=1,
            dims=-1,
        )
    ) / (
        2.0 * voxel_size
    )

    dE_dy = (
        torch.roll(
            fields,
            shifts=-1,
            dims=-2,
        )
        - torch.roll(
            fields,
            shifts=1,
            dims=-2,
        )
    ) / (
        2.0 * voxel_size
    )

    power = (
        torch.abs(fields) ** 2
    )

    eps = torch.finfo(
        fields.real.dtype
    ).eps

    kx = (
        torch.imag(
            torch.conj(fields)
            * dE_dx
        )
        / (power + eps)
    )

    ky = (
        torch.imag(
            torch.conj(fields)
            * dE_dy
        )
        / (power + eps)
    )

    k_mag = (
        2.0
        * torch.pi
        * refractive_index_map[None]
        / wavelengths[:, None, None]
    )

    kz2 = (
        k_mag**2
        - kx**2
        - ky**2
    )

    kz = torch.sqrt(
        torch.clamp(
            kz2,
            min=0.0,
        )
    )

    norm = torch.sqrt(
        kx**2
        + ky**2
        + kz**2
        + eps
    )

    return torch.stack(
        (
            kx / norm,
            ky / norm,
            kz / norm,
        ),
        dim=1,
    )


def illumination_directions(
    theta_x,
    theta_y,
):
    """
    QMC incident direction vectors.

    Returns [B,3].
    """

    kx = torch.sin(
        theta_x
    )

    ky = torch.sin(
        theta_y
    )

    kz = torch.sqrt(
        torch.clamp(
            1.0
            - kx**2
            - ky**2,
            min=0.0,
        )
    )

    k = torch.stack(
        (
            kx,
            ky,
            kz,
        ),
        dim=1,
    )

    return (
        k
        / torch.linalg.vector_norm(
            k,
            dim=1,
            keepdim=True,
        )
    )


# =====================================================
# Curved Fresnel boundary operations
# =====================================================

def apply_entry_fresnel(
    fields,
    theta_x,
    theta_y,
    entry_mask,
    surface_normals,
    n_inside,
):
    """
    Air -> glass Fresnel transmission.

    Incident direction is known exactly from QMC illumination.
    """

    directions = illumination_directions(
        theta_x,
        theta_y,
    )

    nx = surface_normals[0]
    ny = surface_normals[1]
    nz = surface_normals[2]

    cos_i = torch.abs(
        directions[:, 0, None, None] * nx
        + directions[:, 1, None, None] * ny
        + directions[:, 2, None, None] * nz
    )

    T = fresnel_unpolarized_transmission(
        n1=1.0,
        n2=n_inside[None],
        cos_theta_i=cos_i,
    )

    amplitude = torch.sqrt(
        T
    )

    return torch.where(
        entry_mask[None],
        fields * amplitude,
        fields,
    )


def apply_exit_fresnel(
    fields,
    wavelengths,
    exit_mask,
    surface_normals,
    n_inside,
    voxel_size,
):
    """
    Glass -> air Fresnel transmission.

    Unlike the entrance calculation, the local incident
    direction is inferred from the CURRENT propagated field.
    """

    k_hat = local_wavevector_direction(
        fields=fields,
        wavelengths=wavelengths,
        refractive_index_map=n_inside,
        voxel_size=voxel_size,
    )

    normals = surface_normals[None]

    cos_i = torch.abs(
        torch.sum(
            k_hat * normals,
            dim=1,
        )
    )

    T = fresnel_unpolarized_transmission(
        n1=n_inside[None],
        n2=1.0,
        cos_theta_i=cos_i,
    )

    amplitude = torch.sqrt(
        T
    )

    return torch.where(
        exit_mask[None],
        fields * amplitude,
        fields,
    )


# =====================================================
# One illumination batch
# =====================================================

def propagate_batch_through_volume(
    n_volume,
    grid_mask,
    entry_masks,
    exit_masks,
    surface_normals,
    fields,
    wavelengths,
    theta_x,
    theta_y,
    weights,
    voxel_size,
    distance_after_volume,
):

    N = fields.shape[-1]

    # Air propagation between slices.
    H_air_step = make_transfer_function_batch(
        wavelengths=wavelengths,
        voxel_size=voxel_size,
        N=N,
        z=voxel_size,
        refractive_index=1.0,
    )

    for layer in range(
        n_volume.shape[0]
    ):

        n_layer = (
            n_volume[layer]
        )

        # ---------------------------------------------
        # Curved air -> glass boundary
        # ---------------------------------------------

        if entry_masks[layer].any():

            fields = apply_entry_fresnel(
                fields=fields,
                theta_x=theta_x,
                theta_y=theta_y,
                entry_mask=entry_masks[layer],
                surface_normals=surface_normals[:, layer],
                n_inside=n_layer,
            )

        # ---------------------------------------------
        # Spatial refractive-index phase
        # ---------------------------------------------

        phase = (
            phase_delay_from_index_map_batch(
                n_layer=n_layer,
                wavelengths=wavelengths,
                voxel_size=voxel_size,
                background_index=1.0,
            )
        )

        fields = (
            fields
            * torch.exp(
                1j * phase
            )
        )

        # ---------------------------------------------
        # Propagate one dz
        # ---------------------------------------------

        fields = propagate(
            fields,
            H_air_step,
        )

        # ---------------------------------------------
        # Curved glass -> air boundary
        # ---------------------------------------------

        if exit_masks[layer].any():

            fields = apply_exit_fresnel(
                fields=fields,
                wavelengths=wavelengths,
                exit_mask=exit_masks[layer],
                surface_normals=surface_normals[:, layer],
                n_inside=n_layer,
                voxel_size=voxel_size,
            )

    # =================================================
    # Air from sphere to detector
    # =================================================

    H_detector = make_transfer_function_batch(
        wavelengths=wavelengths,
        voxel_size=voxel_size,
        N=N,
        z=distance_after_volume,
        refractive_index=1.0,
    )

    fields = propagate(
        fields,
        H_detector,
    )

    intensities = (
        torch.abs(fields) ** 2
    )

    return torch.sum(
        intensities
        * weights[:, None, None],
        dim=0,
    )


# =====================================================
# Solver
# =====================================================

class SplitStepSolver(OpticalSolver):

    def __init__(
        self,
        use_checkpoint=True,
        use_fresnel=True,
    ):
        self.use_checkpoint = (
            use_checkpoint
        )

        self.use_fresnel = (
            use_fresnel
        )

    def forward(
        self,
        delta_n_raw,
        voxel_size,
        illumination,
        volume,
        distance_after_volume,
        num_samples,
        batch_size=64,
        resample=True,
    ):

        n_volume = (
            build_refractive_index_volume(
                volume=volume,
                delta_n_raw=delta_n_raw,
            )
        )

        grid_mask = (
            embed_mask_in_grid(
                volume
            )
        )

        if self.use_fresnel:

            (
                entry_masks,
                exit_masks,
            ) = build_boundary_masks(
                grid_mask
            )

            surface_normals = (
                build_sphere_surface_normals(
                    volume=volume,
                    voxel_size=voxel_size,
                )
            )

        else:

            entry_masks = torch.zeros_like(
                grid_mask,
                dtype=torch.bool,
            )

            exit_masks = torch.zeros_like(
                grid_mask,
                dtype=torch.bool,
            )

            surface_normals = torch.zeros(
                (
                    3,
                    *volume.grid_shape,
                ),
                dtype=volume.dtype,
                device=volume.device,
            )

        (
            wavelengths,
            theta_x,
            theta_y,
            weights,
        ) = illumination.sample(
            num_samples=num_samples,
            resample=resample,
        )

        total = None

        for start in range(
            0,
            num_samples,
            batch_size,
        ):

            end = min(
                start + batch_size,
                num_samples,
            )

            wl = wavelengths[
                start:end
            ]

            tx = theta_x[
                start:end
            ]

            ty = theta_y[
                start:end
            ]

            w = weights[
                start:end
            ]

            fields = (
                illumination.generate_fields(
                    volume=volume,
                    wavelengths=wl,
                    theta_x=tx,
                    theta_y=ty,
                )
            )

            if (
                self.use_checkpoint
                and torch.is_grad_enabled()
            ):

                batch_image = checkpoint(
                    lambda nv, f, wl_, tx_, ty_, w_: (
                        propagate_batch_through_volume(
                            n_volume=nv,
                            grid_mask=grid_mask,
                            entry_masks=entry_masks,
                            exit_masks=exit_masks,
                            surface_normals=surface_normals,
                            fields=f,
                            wavelengths=wl_,
                            theta_x=tx_,
                            theta_y=ty_,
                            weights=w_,
                            voxel_size=voxel_size,
                            distance_after_volume=distance_after_volume,
                        )
                    ),
                    n_volume,
                    fields,
                    wl,
                    tx,
                    ty,
                    w,
                    use_reentrant=False,
                )

            else:

                batch_image = (
                    propagate_batch_through_volume(
                        n_volume=n_volume,
                        grid_mask=grid_mask,
                        entry_masks=entry_masks,
                        exit_masks=exit_masks,
                        surface_normals=surface_normals,
                        fields=fields,
                        wavelengths=wl,
                        theta_x=tx,
                        theta_y=ty,
                        weights=w,
                        voxel_size=voxel_size,
                        distance_after_volume=distance_after_volume,
                    )
                )

            if total is None:
                total = batch_image

            else:
                total = (
                    total
                    + batch_image
                )

        return {
            "combined": total,
            "wavelengths": wavelengths,
            "theta_x": theta_x,
            "theta_y": theta_y,
            "weights": weights,
        }