import torch

from scipy.ndimage import distance_transform_edt

from torch.utils.checkpoint import checkpoint

from .base import OpticalSolver

def safe_sqrt_nonnegative(
    x,
    zero_mask=None,
):
    """
    Differentiable square root for non-negative quantities.

    Avoids the infinite derivative of sqrt(x) at x = 0.

    Parameters
    ----------
    x : tensor
        Quantity expected to be >= 0.

    zero_mask : bool tensor, optional
        Locations that should be exactly zero in the
        forward physical result.

    Returns
    -------
    tensor
        sqrt(x) with numerically stable gradients.
    """

    eps = torch.finfo(
        x.dtype
    ).eps

    safe_value = torch.sqrt(
        torch.clamp(
            x,
            min=eps,
        )
    )

    if zero_mask is not None:

        safe_value = torch.where(
            zero_mask,
            torch.zeros_like(
                safe_value
            ),
            safe_value,
        )

    return safe_value

# =====================================================
# Material geometry
# =====================================================

def embed_mask_in_grid(
    volume,
):
    """
    Embed the object's local occupancy mask into the full
    computational propagation grid.

    Supports arbitrary object_shape [Nz, Ny, Nx].
    """

    grid_mask = torch.zeros(
        volume.grid_shape,
        dtype=volume.dtype,
        device=volume.device,
    )

    grid_mask[
        volume.object_slices
    ] = volume.object_mask

    return grid_mask


def embed_volume_in_grid(
    volume,
    delta_n_raw,
    object_mask=None,
):
    """
    Embed the trainable refractive-index perturbation into
    the full computational propagation grid.

    Parameters
    ----------
    volume : Volume
        Optical volume containing grid geometry.

    delta_n_raw : torch.Tensor
        Trainable refractive-index perturbation with shape
        volume.object_shape.

    object_mask : torch.Tensor, optional
        Local occupancy mask. If None, use volume.object_mask.

        Supports fractional occupancy values between 0 and 1.

    Returns
    -------
    torch.Tensor
        Refractive-index perturbation embedded in the full
        propagation grid.
    """

    if tuple(delta_n_raw.shape) != tuple(volume.object_shape):
        raise ValueError(
            f"delta_n_raw shape {tuple(delta_n_raw.shape)} "
            f"does not match object_shape {volume.object_shape}."
        )

    if object_mask is None:
        object_mask = volume.object_mask

    if tuple(object_mask.shape) != tuple(volume.object_shape):
        raise ValueError(
            f"object_mask shape {tuple(object_mask.shape)} "
            f"does not match object_shape {volume.object_shape}."
        )

    grid_delta_n = torch.zeros(
        volume.grid_shape,
        dtype=volume.dtype,
        device=volume.device,
    )

    grid_delta_n[volume.object_slices] = (
        delta_n_raw * object_mask
    )

    return grid_delta_n


def build_refractive_index_volume(
    volume,
    delta_n_raw,
    background_index=1.0,
    grid_mask=None,
    object_mask=None,
):
    """
    Construct the full 3D refractive-index distribution.

    Supports either the volume's original occupancy mask
    or a supplied fractional occupancy mask.

    Parameters
    ----------
    volume : Volume
        Optical volume.

    delta_n_raw : torch.Tensor
        Trainable refractive-index perturbation.

    background_index : float
        Refractive index of the surrounding medium.

    grid_mask : torch.Tensor, optional
        Occupancy mask embedded in the full propagation grid.

    object_mask : torch.Tensor, optional
        Occupancy mask in the local object grid.

    Returns
    -------
    torch.Tensor
        Full refractive-index volume [Nz, Ny, Nx].
    """

    if object_mask is None:
        object_mask = volume.object_mask

    if grid_mask is None:
        grid_mask = torch.zeros(
            volume.grid_shape,
            dtype=volume.dtype,
            device=volume.device,
        )

        grid_mask[volume.object_slices] = object_mask

    delta_n = embed_volume_in_grid(
        volume=volume,
        delta_n_raw=delta_n_raw,
        object_mask=object_mask,
    )

    return (
        background_index
        + grid_mask * (
            volume.base_index - background_index
        )
        + delta_n
    )


def analytical_sphere_fractional_mask(
    volume,
):
    """
    Construct an analytical fractional occupancy mask
    for a spherical optical volume.

    Each voxel receives a value between 0 and 1
    representing the fraction of its axial thickness
    occupied by fused silica.

    This preserves the analytical axial optical path
    at each sampled transverse coordinate.

    Parameters
    ----------
    volume : Sphere
        Spherical optical volume.

    Returns
    -------
    torch.Tensor
        Fractional occupancy mask with shape
        volume.object_shape [Nz, Ny, Nx].
    """

    if type(volume).__name__.lower() != "sphere":
        raise TypeError(
            "analytical_sphere_fractional_mask "
            "requires a Sphere volume."
        )

    Nz, Ny, Nx = volume.object_shape

    device = volume.device
    dtype = volume.dtype

    voxel_size = float(volume.voxel_size)
    radius = float(volume.diameter) / 2.0

    # ----------------------------------------------
    # Coordinates of local voxel centers
    # ----------------------------------------------

    z = (
        torch.arange(
            Nz,
            device=device,
            dtype=dtype,
        )
        - (Nz - 1) / 2.0
    ) * voxel_size

    y = (
        torch.arange(
            Ny,
            device=device,
            dtype=dtype,
        )
        - (Ny - 1) / 2.0
    ) * voxel_size

    x = (
        torch.arange(
            Nx,
            device=device,
            dtype=dtype,
        )
        - (Nx - 1) / 2.0
    ) * voxel_size

    # ----------------------------------------------
    # Analytical sphere thickness
    # ----------------------------------------------

    Y, X = torch.meshgrid(
        y,
        x,
        indexing="ij",
    )

    radial_squared = X**2 + Y**2

    half_thickness = torch.sqrt(
        torch.clamp(
            radius**2 - radial_squared,
            min=0.0,
        )
    )

    # ----------------------------------------------
    # Axial boundaries of each voxel
    # ----------------------------------------------

    z_centers = z[:, None, None]

    voxel_lower = (
        z_centers - voxel_size / 2.0
    )

    voxel_upper = (
        z_centers + voxel_size / 2.0
    )

    # ----------------------------------------------
    # Analytical sphere boundaries
    # ----------------------------------------------

    sphere_lower = -half_thickness[None, :, :]
    sphere_upper = half_thickness[None, :, :]

    # ----------------------------------------------
    # Length of intersection along z
    # ----------------------------------------------

    overlap = torch.clamp(
        torch.minimum(
            voxel_upper,
            sphere_upper,
        )
        - torch.maximum(
            voxel_lower,
            sphere_lower,
        ),
        min=0.0,
        max=voxel_size,
    )

    fractional_mask = overlap / voxel_size

    return fractional_mask


# =====================================================
# Sphere boundary geometry
# =====================================================

def build_boundary_masks(
    grid_mask,
    occupancy_threshold=0.5,
):
    """
    Identify entry and exit boundaries for
    forward propagation through an optical volume.

    Supports binary and fractional occupancy masks.

    Parameters
    ----------
    grid_mask : torch.Tensor
        Occupancy mask [Nz, Ny, Nx].

    occupancy_threshold : float
        Threshold used to determine whether a voxel
        belongs to the optical material.

        0.5:
            Original binary-mask behavior.

        0.0:
            Treat any positive fractional occupancy
            as material.

    Returns
    -------
    entry_masks : torch.Tensor
        Boolean mask identifying the first material
        voxel along each forward-propagating column.

    exit_masks : torch.Tensor
        Boolean mask identifying the last material
        voxel along each forward-propagating column.
    """

    if not (0.0 <= occupancy_threshold < 1.0):
        raise ValueError(
            "occupancy_threshold must be in [0, 1)."
        )

    inside = grid_mask > occupancy_threshold

    # ----------------------------------------------
    # Previous axial layer
    # ----------------------------------------------

    previous = torch.zeros_like(
        inside,
        dtype=torch.bool,
    )

    previous[1:] = inside[:-1]

    # ----------------------------------------------
    # Following axial layer
    # ----------------------------------------------

    following = torch.zeros_like(
        inside,
        dtype=torch.bool,
    )

    following[:-1] = inside[1:]

    # ----------------------------------------------
    # Entry and exit transitions
    # ----------------------------------------------

    entry_masks = inside & ~previous
    exit_masks = inside & ~following

    return entry_masks, exit_masks


def build_surface_normal_volume(
    grid_mask,
    voxel_size,
    smoothing_sigma_voxels=1.0,
):
    """
    Construct generic outward surface normals from a voxelized
    object mask using a smoothed signed-distance field.

    Parameters
    ----------
    grid_mask : tensor [Nz, Ny, Nx]
        Binary occupancy map.

    voxel_size : float
        Physical voxel pitch in meters.

    smoothing_sigma_voxels : float
        Gaussian smoothing applied to the signed-distance field
        before taking spatial derivatives.

        A value around 1 voxel is a good default for suppressing
        stair-step artifacts without strongly altering geometry.

    Returns
    -------
    surface_normals : tensor [3, Nz, Ny, Nx]

        Outward unit normals ordered:

            [nx, ny, nz]

    signed_distance : tensor [Nz, Ny, Nx]

        Original unsmoothed signed-distance field in meters.

    smoothed_signed_distance : tensor [Nz, Ny, Nx]

        Smoothed field actually used to calculate normals.
    """

    from scipy.ndimage import (
        distance_transform_edt,
        gaussian_filter,
    )

    if grid_mask.ndim != 3:
        raise ValueError(
            "grid_mask must have shape [Nz, Ny, Nx]."
        )

    if voxel_size <= 0:
        raise ValueError(
            "voxel_size must be greater than zero."
        )

    if smoothing_sigma_voxels < 0:
        raise ValueError(
            "smoothing_sigma_voxels must be non-negative."
        )

    device = grid_mask.device
    dtype = grid_mask.dtype

    # ==================================================
    # Occupancy map
    # ==================================================

    inside_np = (
        grid_mask
        .detach()
        .cpu()
        .numpy()
        > 0.5
    )

    if not inside_np.any():
        raise ValueError(
            "Volume contains no occupied voxels."
        )

    if inside_np.all():
        raise ValueError(
            "Volume completely fills the computational grid. "
            "Air padding is required."
        )

    # ==================================================
    # Signed Euclidean distance
    #
    # positive outside
    # negative inside
    # ==================================================

    outside_distance = distance_transform_edt(
        ~inside_np,
        sampling=voxel_size,
    )

    inside_distance = distance_transform_edt(
        inside_np,
        sampling=voxel_size,
    )

    signed_distance_np = (
        outside_distance
        - inside_distance
    )

    # ==================================================
    # Smooth only for normal estimation.
    #
    # Keep the original SDF as the actual geometry
    # diagnostic.
    # ==================================================

    if smoothing_sigma_voxels > 0:

        smoothed_np = gaussian_filter(
            signed_distance_np,
            sigma=smoothing_sigma_voxels,
            mode="nearest",
        )

    else:

        smoothed_np = signed_distance_np

    signed_distance = (
        torch.from_numpy(
            signed_distance_np
        )
        .to(
            device=device,
            dtype=dtype,
        )
    )

    smoothed_signed_distance = (
        torch.from_numpy(
            smoothed_np
        )
        .to(
            device=device,
            dtype=dtype,
        )
    )

    D = smoothed_signed_distance

    # ==================================================
    # Finite-difference gradient
    #
    # Tensor convention:
    #     [z, y, x]
    # ==================================================

    dD_dz = torch.zeros_like(D)
    dD_dy = torch.zeros_like(D)
    dD_dx = torch.zeros_like(D)

    # z
    dD_dz[1:-1] = (
        D[2:]
        - D[:-2]
    ) / (
        2.0 * voxel_size
    )

    dD_dz[0] = (
        D[1]
        - D[0]
    ) / voxel_size

    dD_dz[-1] = (
        D[-1]
        - D[-2]
    ) / voxel_size

    # y
    dD_dy[:, 1:-1, :] = (
        D[:, 2:, :]
        - D[:, :-2, :]
    ) / (
        2.0 * voxel_size
    )

    dD_dy[:, 0, :] = (
        D[:, 1, :]
        - D[:, 0, :]
    ) / voxel_size

    dD_dy[:, -1, :] = (
        D[:, -1, :]
        - D[:, -2, :]
    ) / voxel_size

    # x
    dD_dx[:, :, 1:-1] = (
        D[:, :, 2:]
        - D[:, :, :-2]
    ) / (
        2.0 * voxel_size
    )

    dD_dx[:, :, 0] = (
        D[:, :, 1]
        - D[:, :, 0]
    ) / voxel_size

    dD_dx[:, :, -1] = (
        D[:, :, -1]
        - D[:, :, -2]
    ) / voxel_size

    # ==================================================
    # Normalize gradient
    # ==================================================

    norm_squared = (
        dD_dx**2
        + dD_dy**2
        + dD_dz**2
    )

    eps = torch.finfo(
        dtype
    ).eps

    norm = torch.sqrt(
        norm_squared
        + eps
    )

    surface_normals = torch.stack(
        (
            dD_dx / norm,
            dD_dy / norm,
            dD_dz / norm,
        ),
        dim=0,
    )

    return (
        surface_normals,
        signed_distance,
        smoothed_signed_distance,
    )


def flat_interface_normals(
    fields,
    entry=True,
):
    """
    Outward normals for a flat plate whose
    entrance and exit faces are perpendicular to z.

    Returns [3, Ny, Nx].
    """
    Ny, Nx = fields.shape[-2:]

    normals = torch.zeros(
        (3, Ny, Nx),
        dtype=fields.real.dtype,
        device=fields.device,
    )

    normals[2] = -1.0 if entry else 1.0

    return normals


def analytical_sphere_interface_normals(
    volume,
    entry=True,
):
    """
    Calculate analytical outward surface normals for
    the front or back surface of a spherical volume.

    Parameters
    ----------
    volume : Sphere
        Spherical optical volume.

    entry : bool
        True:
            Front surface (negative z).

        False:
            Back surface (positive z).

    Returns
    -------
    torch.Tensor
        Surface normals [3, Ny, Nx] on the full
        computational transverse grid.

        Component order: [nx, ny, nz].

    Notes
    -----
    Normals outside the sphere's projected disk
    are set to zero.

    At the exact silhouette, the surface is tangent
    to the propagation direction.
    """

    if type(volume).__name__.lower() != "sphere":
        raise TypeError(
            "Analytical sphere normals require "
            "a Sphere volume."
        )

    _, Ny, Nx = volume.grid_shape

    device = volume.device
    dtype = volume.dtype

    dx = float(volume.voxel_size)
    radius = float(volume.diameter) / 2.0

    y = (
        torch.arange(
            Ny,
            device=device,
            dtype=dtype,
        )
        - (Ny - 1) / 2.0
    ) * dx

    x = (
        torch.arange(
            Nx,
            device=device,
            dtype=dtype,
        )
        - (Nx - 1) / 2.0
    ) * dx

    Y, X = torch.meshgrid(
        y,
        x,
        indexing="ij",
    )

    radial_squared = X.square() + Y.square()

    inside_disk = radial_squared <= radius**2

    z_magnitude = torch.sqrt(
        torch.clamp(
            radius**2 - radial_squared,
            min=0.0,
        )
    )

    Z = (
        -z_magnitude
        if entry
        else z_magnitude
    )

    normals = torch.stack(
        (
            X / radius,
            Y / radius,
            Z / radius,
        ),
        dim=0,
    )

    normals = torch.where(
        inside_disk.unsqueeze(0),
        normals,
        torch.zeros_like(normals),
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

    Scalar-field convention:

        irradiance = |field|^2

    Therefore the field amplitude is later multiplied
    by sqrt(T).

    This implementation avoids singular gradients at
    the critical angle / total internal reflection.
    """

    # --------------------------------------------------
    # Incident angle
    # --------------------------------------------------

    cos_theta_i = torch.clamp(
        torch.abs(
            cos_theta_i
        ),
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

    # --------------------------------------------------
    # Snell's law
    #
    # sin^2(theta_t)
    # =
    # (n1/n2)^2 sin^2(theta_i)
    # --------------------------------------------------

    sin2_theta_i = (
        1.0
        - cos_theta_i**2
    )

    sin2_theta_t = (
        (n1 / n2) ** 2
        * sin2_theta_i
    )

    total_internal_reflection = (
        sin2_theta_t >= 1.0
    )

    # --------------------------------------------------
    # Stable transmitted-angle cosine
    #
    # Forward result is exactly zero under TIR,
    # but sqrt() itself never receives zero.
    # --------------------------------------------------

    cos2_theta_t = (
        1.0
        - sin2_theta_t
    )

    cos_theta_t = (
        safe_sqrt_nonnegative(
            cos2_theta_t,
            zero_mask=total_internal_reflection,
        )
    )

    eps = torch.finfo(
        cos_theta_i.dtype
    ).eps

    # --------------------------------------------------
    # s-polarization reflection
    # --------------------------------------------------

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

    # --------------------------------------------------
    # p-polarization reflection
    # --------------------------------------------------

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

    # --------------------------------------------------
    # Unpolarized sunlight
    # --------------------------------------------------

    R = (
        0.5
        * (
            Rs
            + Rp
        )
    )

    T = (
        1.0
        - R
    )

    # --------------------------------------------------
    # Total internal reflection:
    #
    # no forward transmitted power.
    # --------------------------------------------------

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
    Ny,
    Nx,
    z,
    refractive_index=1.0,
):
    dtype = wavelengths.dtype
    device = wavelengths.device

    wavelength_batch = wavelengths[:, None, None]

    k = (
        2.0 * torch.pi * refractive_index
        / wavelength_batch
    )

    fy = torch.fft.fftfreq(
        Ny, d=voxel_size, device=device, dtype=dtype
    )

    fx = torch.fft.fftfreq(
        Nx, d=voxel_size, device=device, dtype=dtype
    )

    FY, FX = torch.meshgrid(
        fy, fx, indexing="ij"
    )

    ky = (2.0 * torch.pi * FY)[None]
    kx = (2.0 * torch.pi * FX)[None]

    kz2 = k**2 - kx**2 - ky**2

    complex_dtype = (
        torch.complex128
        if dtype == torch.float64
        else torch.complex64
    )

    kz = torch.sqrt(kz2.to(complex_dtype))

    return torch.exp(1j * kz * z)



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
# Scaled Fresnel propagation to a physical detector
# =====================================================


def propagate_to_detector_fresnel(
    exit_fields,
    wavelengths,
    input_pitch_m,
    distance_m,
    detector_pixels=None,
    detector_width_m=None,
):
    """
    Differentiable scaled Fresnel propagation from a
    rectangular input field to a square detector.

    Input:
        exit_fields [B, Ny, Nx]

    Output:
        detector_fields [B, M, M]
        metadata dictionary
    """

    if exit_fields.ndim != 3:
        raise ValueError(
            "exit_fields must have shape [B, Ny, Nx]"
        )

    if (
        wavelengths.ndim != 1
        or wavelengths.numel() != exit_fields.shape[0]
    ):
        raise ValueError(
            "wavelengths must have shape [B]"
        )

    if distance_m <= 0 or input_pitch_m <= 0:
        raise ValueError(
            "distance_m and input_pitch_m must be positive"
        )

    Ny, Nx = exit_fields.shape[-2:]

    M = (
        max(Ny, Nx)
        if detector_pixels is None
        else int(detector_pixels)
    )

    if M < 2:
        raise ValueError(
            "detector_pixels must be >= 2"
        )

    wl_min = float(
        wavelengths.detach().min().item()
    )

    max_width = (
        wl_min * float(distance_m)
        / float(input_pitch_m)
    )

    width = (
        max_width
        if detector_width_m is None
        else float(detector_width_m)
    )

    if not 0 < width <= max_width * (1 + 1e-8):
        raise ValueError(
            f"detector_width_m must be in "
            f"(0, {max_width:.6g}] m"
        )

    rdtype = exit_fields.real.dtype
    device = exit_fields.device

    # Independent input coordinates
    x = (
        torch.arange(Nx, device=device, dtype=rdtype)
        - (Nx - 1) / 2
    ) * input_pitch_m

    y = (
        torch.arange(Ny, device=device, dtype=rdtype)
        - (Ny - 1) / 2
    ) * input_pitch_m

    # Square detector coordinates
    X = (
        torch.arange(M, device=device, dtype=rdtype)
        - (M - 1) / 2
    ) * (width / M)

    Y = X

    k = (
        2 * torch.pi / wavelengths
    ).to(dtype=rdtype)

    factor = (
        -1j * (k / distance_m)[:, None, None]
    )

    # [B, M, Nx]
    kernel_x = torch.exp(
        factor
        * X[None, :, None]
        * x[None, None, :]
    )

    # [B, M, Ny]
    kernel_y = torch.exp(
        factor
        * Y[None, :, None]
        * y[None, None, :]
    )

    # [B, Ny, Nx]
    chirp_in = torch.exp(
        (0.5j * (k / distance_m)[:, None, None])
        * (
            y[None, :, None]**2
            + x[None, None, :]**2
        )
    )

    f = exit_fields * chirp_in

    # First transform y, then x
    f = torch.matmul(kernel_y, f)

    f = torch.matmul(
        f,
        kernel_x.transpose(-1, -2)
    )

    chirp_out = torch.exp(
        (0.5j * (k / distance_m)[:, None, None])
        * (
            Y[None, :, None]**2
            + X[None, None, :]**2
        )
    )

    # Omit global exp(ikz), which cancels
    # from irradiance.
    f = (
        f
        * chirp_out
        * (
            input_pitch_m**2
            / (
                1j
                * wavelengths[:, None, None]
                * distance_m
            )
        )
    )

    return f, {
        "detector_width_m": width,
        "detector_pixel_pitch_m": width / M,
        "detector_pixels": M,
        "exit_pixel_pitch_m": float(input_pitch_m),
        "exit_width_m": Nx * float(input_pitch_m),
        "exit_height_m": Ny * float(input_pitch_m),
        "detector_distance_m": float(distance_m),
        "sampling_width_limit_m": max_width,
        "model": "rectangular finite-aperture scaled Fresnel",
    }



def propagate_reference_plus_scattered(
    exit_fields, entrance_fields, wavelengths, theta_x, theta_y,
    voxel_size, volume_depth_m, distance_m, observation_pixels=None,
    observation_width_m=None,
):
    """Free-space plane-wave reference + finite-window object perturbation.

    This is valid for incident *plane waves* (including angular/spectral samples
    of sunlight). It does not describe Gaussian or finite-aperture beams.

    The reference is propagated analytically to the observation plane. The
    scattered field is (object exit - air-only exit), propagated by the
    existing finite-aperture Fresnel integral. Subtraction occurs coherently.
    The air-only exit uses the SAME discrete angular-spectrum stepping as the
    object, so an all-air object has exactly zero scattered field.

    Remaining approximations: finite transverse scattering window, periodic
    internal FFT, scalar forward-only split-step, paraxial Fresnel observation.
    """
    if distance_m <= 0:
        raise ValueError('Reference/scattered observation requires distance_m > 0')
    if exit_fields.shape != entrance_fields.shape:
        raise ValueError('Entrance and exit fields must have matching shapes')
    B, N, _ = entrance_fields.shape
    if N < 2:
        raise ValueError('Transverse grid must have at least 2 pixels')
    rdtype, device = entrance_fields.real.dtype, entrance_fields.device
    k = 2 * torch.pi / wavelengths
    sx, sy = torch.sin(theta_x), torch.sin(theta_y)
    sz2 = 1 - sx.square() - sy.square()
    if bool(torch.any(sz2 <= 0)):
        raise ValueError('Plane-wave incidence requires positive longitudinal direction')
    sz = torch.sqrt(sz2)

    # Propagate the reference through the computational volume using exactly
    # the same discrete air propagator and number of z steps as the object.
    nz = int(round(float(volume_depth_m) / float(voxel_size)))
    if not torch.isclose(torch.tensor(nz * voxel_size), torch.tensor(float(volume_depth_m)), rtol=1e-5, atol=1e-12):
        raise ValueError('volume_depth_m must be an integer number of voxel steps')
    H = make_transfer_function_batch(wavelengths, voxel_size, N, voxel_size, 1.0)
    air_exit = propagate(entrance_fields, H ** nz)
    scattered_exit = exit_fields - air_exit

    scattered_observation, metadata = propagate_to_detector_fresnel(
        scattered_exit, wavelengths, voxel_size, distance_m,
        detector_pixels=observation_pixels,
        detector_width_m=observation_width_m,
    )
    # Restore the free-space global phase omitted by the standalone Fresnel
    # routine. It is essential for interference with the analytic reference.
    scattered_observation = scattered_observation * torch.exp(
        1j * (2 * torch.pi / wavelengths)[:, None, None] * distance_m
    )
    M = scattered_observation.shape[-1]
    width = metadata['detector_width_m']
    xy = (torch.arange(M, device=device, dtype=rdtype) - (M - 1) / 2) * (width / M)

    # Recover the incident plane-wave complex amplitude at the entrance grid
    # center. The incident field generator must use centered physical axes.
    x0 = (torch.arange(N, device=device, dtype=rdtype) - (N - 1) / 2) * voxel_size
    center = N // 2
    phase_at_center = k * (sx * x0[center] + sy * x0[center])
    amplitude = entrance_fields[:, center, center] * torch.exp(-1j * phase_at_center)
    # Reference z=0 is the entrance plane; exit is nz steps downstream.
    reference_phase = (
        k[:, None, None] *
        (sx[:, None, None] * xy[None, None, :] +
         sy[:, None, None] * xy[None, :, None] +
         sz[:, None, None] * (volume_depth_m + distance_m))
    )
    reference_observation = amplitude[:, None, None] * torch.exp(1j * reference_phase)
    total_observation = reference_observation + scattered_observation
    metadata = dict(metadata)
    metadata['model'] = 'analytic plane-wave reference + finite-window scattered Fresnel'
    metadata['reference_scattered'] = True
    return total_observation, metadata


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
    Estimate local forward wavevector from complex field.

    Uses

        grad(phi)
        =
        Im(conj(E) grad(E)) / |E|^2

    while avoiding singular gradients where kz approaches zero.
    """

    # ==================================================
    # x derivative
    # ==================================================

    dE_dx = torch.zeros_like(
        fields
    )

    dE_dx[..., :, 1:-1] = (
        fields[..., :, 2:]
        - fields[..., :, :-2]
    ) / (
        2.0
        * voxel_size
    )

    dE_dx[..., :, 0] = (
        fields[..., :, 1]
        - fields[..., :, 0]
    ) / voxel_size

    dE_dx[..., :, -1] = (
        fields[..., :, -1]
        - fields[..., :, -2]
    ) / voxel_size

    # ==================================================
    # y derivative
    # ==================================================

    dE_dy = torch.zeros_like(
        fields
    )

    dE_dy[..., 1:-1, :] = (
        fields[..., 2:, :]
        - fields[..., :-2, :]
    ) / (
        2.0
        * voxel_size
    )

    dE_dy[..., 0, :] = (
        fields[..., 1, :]
        - fields[..., 0, :]
    ) / voxel_size

    dE_dy[..., -1, :] = (
        fields[..., -1, :]
        - fields[..., -2, :]
    ) / voxel_size

    # ==================================================
    # Local intensity
    # ==================================================

    power = (
        torch.abs(fields) ** 2
    )

    eps = torch.finfo(
        fields.real.dtype
    ).eps

    # ==================================================
    # Transverse local wavevector
    #
    # kx = dphi/dx
    # ky = dphi/dy
    # ==================================================

    kx = (
        torch.imag(
            torch.conj(fields)
            * dE_dx
        )
        / (
            power
            + eps
        )
    )

    ky = (
        torch.imag(
            torch.conj(fields)
            * dE_dy
        )
        / (
            power
            + eps
        )
    )

    # ==================================================
    # Total local wavevector magnitude
    #
    # |k| = 2*pi*n/lambda
    # ==================================================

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

    # ==================================================
    # Only real forward-propagating kz contributes
    # to our local forward-direction estimate.
    #
    # Avoid sqrt(0) in backward pass.
    # ==================================================

    nonpropagating = (
        kz2 <= 0.0
    )

    kz = safe_sqrt_nonnegative(
        kz2,
        zero_mask=nonpropagating,
    )

    # ==================================================
    # Normalize direction
    # ==================================================

    norm_squared = (
        kx**2
        + ky**2
        + kz**2
    )

    norm = safe_sqrt_nonnegative(
        norm_squared
    )

    norm = (
        norm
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
    Apply approximate Fresnel power transmission
    at an air-to-material interface.

    Parameters
    ----------
    fields : complex tensor [B, Ny, Nx]
        Incident optical fields.

    theta_x, theta_y : tensors [B]
        Incident illumination angles.

    entry_mask : bool tensor [Ny, Nx]
        Locations where light enters the material.

    surface_normals : tensor [3, Ny, Nx]
        Outward surface normals at the entrance.

    n_inside : tensor [Ny, Nx]
        Bulk material refractive index at the boundary.
        For fused silica, approximately 1.458.

    Returns
    -------
    complex tensor [B, Ny, Nx]
        Field after approximate Fresnel transmission.
    """

    directions = illumination_directions(
        theta_x,
        theta_y,
    )

    # ----------------------------------------------
    # Incident direction dot outward normal
    # ----------------------------------------------

    dot_product = (
        directions[:, 0, None, None]
        * surface_normals[0]
        +
        directions[:, 1, None, None]
        * surface_normals[1]
        +
        directions[:, 2, None, None]
        * surface_normals[2]
    )

    # At the entrance, the beam should travel
    # against the outward surface normal.
    front_facing = dot_product < 0.0

    cos_i = torch.clamp(
        -dot_product,
        min=0.0,
        max=1.0,
    )

    # ----------------------------------------------
    # Fresnel transmission
    # ----------------------------------------------

    T = fresnel_unpolarized_transmission(
        n1=1.0,
        n2=n_inside[None],
        cos_theta_i=cos_i,
    )

    amplitude = safe_sqrt_nonnegative(
        T,
        zero_mask=(T <= 0.0),
    )

    # ----------------------------------------------
    # Apply only at valid entry locations
    # ----------------------------------------------

    valid_entry = (
        entry_mask[None]
        & front_facing
    )

    return torch.where(
        valid_entry,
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
    Apply approximate Fresnel power transmission
    at a material-to-air interface.

    Parameters
    ----------
    fields : complex tensor [B, Ny, Nx]
        Optical fields inside the material.

    wavelengths : tensor [B]
        Vacuum wavelengths in meters.

    exit_mask : bool tensor [Ny, Nx]
        Locations where light exits the material.

    surface_normals : tensor [3, Ny, Nx]
        Outward surface normals at the exit.

    n_inside : tensor [Ny, Nx]
        Bulk material refractive index at the boundary.

    voxel_size : float
        Transverse sampling pitch in meters.

    Returns
    -------
    complex tensor [B, Ny, Nx]
        Field after approximate Fresnel transmission.
    """

    # ----------------------------------------------
    # Estimate local propagation direction
    # ----------------------------------------------

    k_hat = local_wavevector_direction(
        fields=fields,
        wavelengths=wavelengths,
        refractive_index_map=n_inside,
        voxel_size=voxel_size,
    )

    # ----------------------------------------------
    # Compare with outward surface normals
    # ----------------------------------------------

    dot_product = torch.sum(
        k_hat * surface_normals[None],
        dim=1,
    )

    # At the exit, light must travel toward
    # the outward surface normal.
    outward_facing = dot_product > 0.0

    cos_i = torch.clamp(
        dot_product,
        min=0.0,
        max=1.0,
    )

    # ----------------------------------------------
    # Fresnel transmission, including TIR
    # ----------------------------------------------

    T = fresnel_unpolarized_transmission(
        n1=n_inside[None],
        n2=1.0,
        cos_theta_i=cos_i,
    )

    amplitude = safe_sqrt_nonnegative(
        T,
        zero_mask=(T <= 0.0),
    )

    # ----------------------------------------------
    # Apply at valid exit locations
    # ----------------------------------------------

    valid_exit = (
        exit_mask[None]
        & outward_facing
    )

    return torch.where(
        valid_exit,
        fields * amplitude,
        fields,
    )


# =====================================================
# One illumination batch
# =====================================================

def propagate_batch_through_volume(
    n_volume,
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
    return_exit_fields=False,
    detector_pixels=None,
    detector_width_m=None,
    reference_scattered=True,
    propagation_scheme="legacy",
    normal_mode="sdf",
    sphere_volume=None,
    boundary_material_index=None,
    axial_substeps=1,
    start_layer=0,
    stop_layer=None,
    return_at_layer=False,
    layer_offset=0,
):
    """
    Propagate an illumination batch through a 3D
    refractive-index volume.

    Supports:
        - Original split-step propagation
        - Symmetric Strang splitting
        - Axial propagation substeps
        - Analytical sphere interface normals
        - Bulk-index Fresnel transmission

    Parameters
    ----------
    n_volume : torch.Tensor
        Refractive-index distribution [Nz, Ny, Nx].

    entry_masks, exit_masks : torch.Tensor
        Boolean boundary masks [Nz, Ny, Nx].

    surface_normals : torch.Tensor or None
        Surface normals [3, Nz, Ny, Nx].

    fields : torch.Tensor
        Complex incident fields [B, Ny, Nx].

    wavelengths : torch.Tensor
        Vacuum wavelengths [B].

    theta_x, theta_y : torch.Tensor
        Incident angles [B].

    weights : torch.Tensor
        Incoherent illumination weights [B].

    voxel_size : float
        Spatial sampling pitch in meters.

    distance_after_volume : float
        Distance from the computational volume
        exit to the detector.

    propagation_scheme : str
        "legacy" or "strang".

    normal_mode : str
        "sdf" or "analytic_sphere".

    sphere_volume : Sphere or None
        Required for analytical sphere normals.

    boundary_material_index : float or None
        Bulk refractive index for Fresnel transmission.

    axial_substeps : int
        Number of propagation substeps per axial voxel.

    Returns
    -------
    torch.Tensor
        Detector irradiance [M, M], or complex exit
        fields [B, Ny, Nx] if return_exit_fields=True.
    """

    if propagation_scheme not in ("legacy", "strang"):
        raise ValueError(
            "propagation_scheme must be 'legacy' or 'strang'."
        )

    if normal_mode not in ("sdf", "analytic_sphere", "flat"):
        raise ValueError(
            "normal_mode must be 'sdf', 'analytic_sphere', or 'flat'."
        )

    if not isinstance(axial_substeps, int) or axial_substeps < 1:
        raise ValueError(
            "axial_substeps must be a positive integer."
        )

    if propagation_scheme == "legacy" and axial_substeps != 1:
        raise ValueError(
            "axial_substeps > 1 requires "
            "propagation_scheme='strang'."
        )

    if normal_mode == "analytic_sphere" and sphere_volume is None:
        raise ValueError(
            "sphere_volume is required for "
            "analytical sphere normals."
        )

    if (
        (entry_masks.any() or exit_masks.any())
        and boundary_material_index is None
    ):
        raise ValueError(
            "boundary_material_index is required when "
            "Fresnel boundary operations are enabled."
        )

    # ==================================================
    # Validate axial propagation interval
    # ==================================================

    local_layers = n_volume.shape[0]

    global_start = layer_offset
    global_end = layer_offset + local_layers

    if stop_layer is None:
        stop_layer = global_end

    if not (
        global_start <= start_layer <= stop_layer <= global_end
    ):
        raise ValueError(
            "Requested propagation interval is outside "
            "the available refractive-index layers."
        )

    if start_layer != 0 and reference_scattered:
        raise ValueError(
            "Partial propagation requires "
            "reference_scattered=False"
        )
    
    entrance_fields = (
        fields
        if reference_scattered and not return_exit_fields
        else None
    )

    Ny, Nx = fields.shape[-2:]

    # ==================================================
    # Construct propagation transfer functions
    # ==================================================

    if propagation_scheme == "legacy":

        H_air_step = make_transfer_function_batch(
            wavelengths=wavelengths,
            voxel_size=voxel_size,
            Ny=Ny,
            Nx=Nx,
            z=voxel_size,
            refractive_index=1.0,
        )

        H_air_half_step = None

    else:

        H_air_step = None

        H_air_half_step = make_transfer_function_batch(
            wavelengths=wavelengths,
            voxel_size=voxel_size,
            Ny=Ny,
            Nx=Nx,
            z=voxel_size / (2.0 * axial_substeps),
            refractive_index=1.0,
        )

    # ==================================================
    # Analytical sphere normals
    #
    # These depend only on transverse position.
    # Compute them once per illumination batch.
    # ==================================================

    if normal_mode == "analytic_sphere":
    
        analytical_entry_normals = (
            analytical_sphere_interface_normals(
                volume=sphere_volume,
                entry=True,
            )
        )

        analytical_exit_normals = (
            analytical_sphere_interface_normals(
                volume=sphere_volume,
                entry=False,
            )
        )

    elif normal_mode == "flat":

        analytical_entry_normals = (
            flat_interface_normals(
                fields,
                entry=True,
            )
        )

        analytical_exit_normals = (
            flat_interface_normals(
                fields,
                entry=False,
            )
        )

    else:
        analytical_entry_normals = None
        analytical_exit_normals = None
        
    # ==================================================
    # Axial propagation
    # ==================================================

    for layer in range(start_layer, stop_layer):
    
        local_layer = layer - layer_offset

        n_layer = n_volume[local_layer]

        entry_mask_layer = entry_masks[layer]
        exit_mask_layer = exit_masks[layer]

        # ----------------------------------------------
        # Select surface normals
        # ----------------------------------------------

        if normal_mode in ("analytic_sphere", "flat"):

            entry_normals_layer = analytical_entry_normals
            exit_normals_layer = analytical_exit_normals

        else:

            if surface_normals is None:
                entry_normals_layer = None
                exit_normals_layer = None

            else:

                entry_normals_layer = surface_normals[
                    :, layer, :, :
                ]

                exit_normals_layer = entry_normals_layer

        # ----------------------------------------------
        # Bulk material refractive index
        #
        # Fractional occupancy values should not be
        # interpreted as physical bulk indices for
        # the Fresnel interface calculation.
        # ----------------------------------------------

        if boundary_material_index is not None:

            n_boundary = torch.full_like(
                n_layer,
                float(boundary_material_index),
            )

        else:

            n_boundary = n_layer

        # ==================================================
        # Entrance interface
        # ==================================================

        if bool(entry_mask_layer.any()):

            if entry_normals_layer is None:
                raise RuntimeError(
                    "Entry normals are unavailable."
                )

            fields = apply_entry_fresnel(
                fields=fields,
                theta_x=theta_x,
                theta_y=theta_y,
                entry_mask=entry_mask_layer,
                surface_normals=entry_normals_layer,
                n_inside=n_boundary,
            )

        # ==================================================
        # Refractive-index phase modulation
        # ==================================================

        phase = phase_delay_from_index_map_batch(
            n_layer=n_layer,
            wavelengths=wavelengths,
            voxel_size=voxel_size,
            background_index=1.0,
        )

        # ==================================================
        # Propagation
        # ==================================================

        if propagation_scheme == "legacy":

            fields = fields * torch.exp(
                1j * phase
            )

            fields = propagate(
                fields,
                H_air_step,
            )

        else:

            phase_substep = phase / axial_substeps

            phase_factor = torch.exp(
                1j * phase_substep
            )

            for _ in range(axial_substeps):

                fields = propagate(
                    fields,
                    H_air_half_step,
                )

                fields = fields * phase_factor

                fields = propagate(
                    fields,
                    H_air_half_step,
                )

        # ==================================================
        # Exit interface
        # ==================================================

        if bool(exit_mask_layer.any()):

            if exit_normals_layer is None:
                raise RuntimeError(
                    "Exit normals are unavailable."
                )

            fields = apply_exit_fresnel(
                fields=fields,
                wavelengths=wavelengths,
                exit_mask=exit_mask_layer,
                surface_normals=exit_normals_layer,
                n_inside=n_boundary,
                voxel_size=voxel_size,
            )

    if return_at_layer:
        return fields
    
    # ==================================================
    # Return complex exit fields if requested
    # ==================================================

    if return_exit_fields:
        return fields

    # ==================================================
    # Propagate to detector
    # ==================================================

    if distance_after_volume == 0:

        detector_fields = fields

    elif reference_scattered:

        detector_fields, _ = (
            propagate_reference_plus_scattered(
                exit_fields=fields,
                entrance_fields=entrance_fields,
                wavelengths=wavelengths,
                theta_x=theta_x,
                theta_y=theta_y,
                voxel_size=voxel_size,
                volume_depth_m=(
                    n_volume.shape[0] * voxel_size
                ),
                distance_m=distance_after_volume,
                observation_pixels=detector_pixels,
                observation_width_m=detector_width_m,
            )
        )

    else:

        detector_fields, _ = (
            propagate_to_detector_fresnel(
                exit_fields=fields,
                wavelengths=wavelengths,
                input_pitch_m=voxel_size,
                distance_m=distance_after_volume,
                detector_pixels=detector_pixels,
                detector_width_m=detector_width_m,
            )
        )

    # ==================================================
    # Incoherent weighted intensity
    # ==================================================

    return torch.sum(
        detector_fields.abs().square()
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
        geometry_mode="voxel",
        normal_mode="sdf",
        propagation_scheme="legacy",
        axial_substeps=1,
    ):
        """
        Differentiable split-step optical propagation solver.

        Parameters
        ----------
        use_checkpoint : bool
            Enable gradient checkpointing.

        use_fresnel : bool
            Enable approximate Fresnel boundary transmission.

        geometry_mode : str
            "voxel":
                Use the original volume occupancy mask.

            "fractional_sphere":
                Use analytical axial fractional occupancy
                for spherical geometry.

        normal_mode : str
            "sdf":
                Use signed-distance-derived surface normals.

            "analytic_sphere":
                Use exact sphere surface normals.

        propagation_scheme : str
            "legacy":
                Original phase-screen propagation.

            "strang":
                Symmetric split-step propagation.

        axial_substeps : int
            Number of numerical substeps per axial voxel.
            Must be 1 for legacy propagation.
        """

        if geometry_mode not in (
            "voxel",
            "fractional_sphere",
        ):
            raise ValueError(
                "geometry_mode must be "
                "'voxel' or 'fractional_sphere'."
            )

        if normal_mode not in (
            "sdf",
            "analytic_sphere",
            "flat",
        ):
            raise ValueError(
                "normal_mode must be "
                "'sdf', 'analytic_sphere', or 'flat'."
            )

        if propagation_scheme not in (
            "legacy",
            "strang",
        ):
            raise ValueError(
                "propagation_scheme must be "
                "'legacy' or 'strang'."
            )

        if (
            not isinstance(axial_substeps, int)
            or axial_substeps < 1
        ):
            raise ValueError(
                "axial_substeps must be a positive integer."
            )

        if (
            propagation_scheme == "legacy"
            and axial_substeps != 1
        ):
            raise ValueError(
                "axial_substeps > 1 requires "
                "propagation_scheme='strang'."
            )

        self.use_checkpoint = use_checkpoint
        self.use_fresnel = use_fresnel

        self.geometry_mode = geometry_mode
        self.normal_mode = normal_mode

        self.propagation_scheme = propagation_scheme
        self.axial_substeps = axial_substeps

        self._geometry_cache = {}

    # ==================================================
    # Geometry cache management
    # ==================================================

    def clear_geometry_cache(self):
        """
        Explicitly clear all cached geometry.

        Call after changing geometry parameters or
        replacing a volume's occupancy mask.
        """
        self._geometry_cache.clear()

    # ==================================================
    # Build and cache fixed geometry
    # ==================================================

    def _get_geometry(
        self,
        volume,
        voxel_size,
    ):
        """
        Build and cache geometry-dependent quantities.

        Cached quantities are independent of trainable
        delta_n_raw.

        Supports:
            - Original voxel occupancy
            - Analytical fractional sphere occupancy
            - Signed-distance surface normals
            - Analytical sphere surface normals
        """

        key = (
            id(volume),
            float(voxel_size),
            str(volume.device),
            str(volume.dtype),
            tuple(volume.grid_shape),
            tuple(volume.object_shape),
            tuple(float(v) for v in volume.object_size),
            float(volume.base_index),
            self.geometry_mode,
            self.normal_mode,
            bool(self.use_fresnel),
            volume.object_mask.data_ptr(),
            volume.object_mask._version,
        )

        if key not in self._geometry_cache:

            # ----------------------------------------------
            # Select occupancy representation
            # ----------------------------------------------

            if self.geometry_mode == "fractional_sphere":

                object_mask = (
                    analytical_sphere_fractional_mask(
                        volume
                    )
                )

                grid_mask = torch.zeros(
                    volume.grid_shape,
                    dtype=volume.dtype,
                    device=volume.device,
                )

                grid_mask[
                    volume.object_slices
                ] = object_mask

                occupancy_threshold = 0.0

            else:

                object_mask = volume.object_mask

                grid_mask = embed_mask_in_grid(
                    volume
                )

                occupancy_threshold = 0.5

            # ----------------------------------------------
            # Entry and exit masks
            # ----------------------------------------------

            if self.use_fresnel:

                (
                    entry_masks,
                    exit_masks,
                ) = build_boundary_masks(
                    grid_mask=grid_mask,
                    occupancy_threshold=occupancy_threshold,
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

            # ----------------------------------------------
            # Surface normals
            # ----------------------------------------------

            if (
                self.use_fresnel
                and self.normal_mode == "sdf"
            ):

                (
                    surface_normals,
                    signed_distance,
                    smoothed_signed_distance,
                ) = build_surface_normal_volume(
                    grid_mask=grid_mask,
                    voxel_size=voxel_size,
                    smoothing_sigma_voxels=1.0,
                )

            else:

                # Analytical normals are calculated
                # separately in the propagation function.
                surface_normals = None
                signed_distance = None
                smoothed_signed_distance = None

            # ----------------------------------------------
            # Store geometry
            # ----------------------------------------------

            self._geometry_cache[key] = {
                "grid_mask": grid_mask,
                "object_mask": object_mask,
                "entry_masks": entry_masks,
                "exit_masks": exit_masks,
                "surface_normals": surface_normals,
                "signed_distance": signed_distance,
                "smoothed_signed_distance": (
                    smoothed_signed_distance
                ),
            }

        return self._geometry_cache[key]


    @torch.no_grad()
    def cache_entrance(
        self,
        volume,
        voxel_size,
        illumination,
        z_start,
        num_samples=1,
        resample=False,
    ):
        """
        Compute the fixed entrance field once.

        Returns fields at the boundary immediately before
        the trainable axial slice.

        Supports a fixed set of illumination samples.
        """

        if not (0 <= z_start <= volume.object_shape[0]):
            raise ValueError("z_start is outside the object")

        wavelengths, theta_x, theta_y, weights = (
            illumination.sample(
                num_samples=num_samples,
                resample=resample,
            )
        )

        fields = illumination.generate_fields(
            volume=volume,
            wavelengths=wavelengths,
            theta_x=theta_x,
            theta_y=theta_y,
        )

        # The axial loop runs on the full propagation grid.
        # Convert object-local z_start to the grid index.
        grid_z_start = (
            volume.object_slices[0].start + z_start
        )

        geometry = self._get_geometry(
            volume=volume,
            voxel_size=voxel_size,
        )

        zero_delta_n = torch.zeros(
            volume.object_shape,
            device=volume.device,
            dtype=volume.dtype,
        )

        n_volume = build_refractive_index_volume(
            volume=volume,
            delta_n_raw=zero_delta_n,
            background_index=1.0,
            grid_mask=geometry["grid_mask"],
            object_mask=geometry["object_mask"],
        )

        if self.use_fresnel:
            entry_masks = geometry["entry_masks"]
            exit_masks = geometry["exit_masks"]
            surface_normals = geometry["surface_normals"]
        else:
            entry_masks = torch.zeros_like(
                geometry["grid_mask"],
                dtype=torch.bool,
            )
            exit_masks = torch.zeros_like(entry_masks)

            surface_normals = torch.zeros(
                (3, *volume.grid_shape),
                device=volume.device,
                dtype=volume.dtype,
            )

        cached_fields = propagate_batch_through_volume(
            n_volume=n_volume,
            entry_masks=entry_masks,
            exit_masks=exit_masks,
            surface_normals=surface_normals,
            fields=fields,
            wavelengths=wavelengths,
            theta_x=theta_x,
            theta_y=theta_y,
            weights=weights,
            voxel_size=voxel_size,
            distance_after_volume=0.0,
            reference_scattered=False,
            start_layer=0,
            stop_layer=grid_z_start,
            propagation_scheme=self.propagation_scheme,
            normal_mode=self.normal_mode,
            sphere_volume=(
                volume
                if self.normal_mode == "analytic_sphere"
                else None
            ),
            boundary_material_index=(
                volume.base_index
                if self.use_fresnel
                else None
            ),
            axial_substeps=self.axial_substeps,
            return_at_layer=True,
        )

        return {
            "fields": cached_fields.detach(),
            "wavelengths": wavelengths.detach(),
            "theta_x": theta_x.detach(),
            "theta_y": theta_y.detach(),
            "weights": weights.detach(),
            "grid_z_start": grid_z_start,
            "object_z_start": z_start,
        }

    def forward_from_cache(
        self,
        cached,
        delta_n_slice,
        volume,
        voxel_size,
        distance_after_volume,
        detector_pixels,
        detector_width_m,
    ):
        """
        Resume propagation from a cached entrance field.

        The cached entrance is fixed.
        Gradients flow through delta_n_slice and the
        remaining propagation to the detector.
        """

        z_start = cached["object_z_start"]
        z_end = z_start + delta_n_slice.shape[0]

        slice_depth = delta_n_slice.shape[0]

        nz, ny, nx = volume.object_shape

        if (
            delta_n_slice.ndim != 3
            or tuple(delta_n_slice.shape[1:]) != (ny, nx)
            or z_end > nz
        ):
            raise ValueError("Invalid compact delta-n shape")

        # Construct the full physical index map.
        # ==================================================
        # Global cache boundary
        # ==================================================

        grid_z_start = cached["grid_z_start"]

        object_grid_start = volume.object_slices[0].start

        expected_grid_start = object_grid_start + z_start

        if grid_z_start != expected_grid_start:
            raise ValueError(
                "Cached boundary does not match "
                "the trainable slice boundary."
            )

        # ==================================================
        # Fixed geometry
        # ==================================================

        geometry = self._get_geometry(
            volume=volume,
            voxel_size=voxel_size,
        )

        grid_mask = geometry["grid_mask"]
        object_mask = geometry["object_mask"]

        entry_masks = geometry["entry_masks"]
        exit_masks = geometry["exit_masks"]
        surface_normals = geometry["surface_normals"]

        # ==================================================
        # Build ONLY the remaining refractive-index layers
        # ==================================================

        remaining_grid_mask = grid_mask[grid_z_start:]

        n_remaining = (
            1.0
            + remaining_grid_mask
            * (volume.base_index - 1.0)
        )

        # The trainable slice occupies a known region
        # in the remaining propagation grid.
        #
        # Since the cache boundary coincides with z_start,
        # the trainable slice begins at local layer 0.

        slice_object_mask = object_mask[z_start:z_end]

        delta_n_physical = (
            delta_n_slice * slice_object_mask
        )

        # Embed the local [depth, Ny, Nx] slice into
        # the full transverse propagation grid.
        #
        # F.pad order for 3D tensors:
        # (x_left, x_right, y_left, y_right,
        #  z_front, z_back)

        object_y = volume.object_slices[1]
        object_x = volume.object_slices[2]

        pad_x_left = object_x.start
        pad_x_right = (
            volume.grid_shape[2] - object_x.stop
        )

        pad_y_left = object_y.start
        pad_y_right = (
            volume.grid_shape[1] - object_y.stop
        )

        remaining_layers = (
            volume.grid_shape[0] - grid_z_start
        )

        pad_z_after = remaining_layers - slice_depth

        if pad_z_after < 0:
            raise ValueError(
                "Trainable slice exceeds remaining grid."
            )

        delta_n_remaining = torch.nn.functional.pad(
            delta_n_physical,
            (
                pad_x_left,
                pad_x_right,
                pad_y_left,
                pad_y_right,
                0,
                pad_z_after,
            ),
        )

        n_volume = n_remaining + delta_n_remaining


        if n_volume.shape != (
            remaining_layers,
            volume.grid_shape[1],
            volume.grid_shape[2],
        ):
            raise RuntimeError(
                "Incorrect remaining index-volume shape."
            )

        fields = cached["fields"]

        wavelengths = cached["wavelengths"]
        theta_x = cached["theta_x"]
        theta_y = cached["theta_y"]
        weights = cached["weights"]

        if fields.device != delta_n_slice.device:
            raise ValueError("Cached field and delta-n device differ")

        # Existing split-step propagation from the cache boundary.
        def propagate_remaining(index_volume):
            return propagate_batch_through_volume(
                n_volume=index_volume,
                entry_masks=entry_masks,
                exit_masks=exit_masks,
                surface_normals=surface_normals,
                fields=fields,
                wavelengths=wavelengths,
                theta_x=theta_x,
                theta_y=theta_y,
                weights=weights,
                voxel_size=voxel_size,
                distance_after_volume=distance_after_volume,
                detector_pixels=detector_pixels,
                detector_width_m=detector_width_m,
                reference_scattered=False,
                                start_layer=cached["grid_z_start"],
                stop_layer=None,
                layer_offset=cached["grid_z_start"],
                propagation_scheme=self.propagation_scheme,
                normal_mode=self.normal_mode,
                sphere_volume=(
                    volume
                    if self.normal_mode == "analytic_sphere"
                    else None
                ),
                boundary_material_index=(
                    volume.base_index
                    if self.use_fresnel
                    else None
                ),
                axial_substeps=self.axial_substeps,
                return_at_layer=False,
            )

        if self.use_checkpoint and torch.is_grad_enabled():
            combined = checkpoint(
                propagate_remaining,
                n_volume,
                use_reentrant=False,
            )
        else:
            combined = propagate_remaining(n_volume)

        actual_width = float(detector_width_m)

        return {
            "combined": combined,
            "detector_width_m": actual_width,
            "detector_pixel_pitch_m": (
                actual_width / detector_pixels
            ),
            "detector_pixel_area_m2": (
                actual_width / detector_pixels
            ) ** 2,
            "exit_width_m": (
                volume.grid_shape[-1] * voxel_size
            ),
            "exit_height_m": (
                volume.grid_shape[-2] * voxel_size
            ),
            "reference_scattered": False,
            "wavelengths": wavelengths,
            "theta_x": theta_x,
            "theta_y": theta_y,
            "weights": weights,
        }

    # ==================================================
    # Forward optical simulation
    # ==================================================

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
        return_exit_fields=False,
        detector_pixels=None,
        detector_width_m=None,
        reference_scattered=True,
    ):
        """
        Propagate sampled illumination through a trainable
        refractive-index volume.

        Returns detector irradiance and illumination metadata,
        or complex exit fields when requested.
        """

        # ==================================================
        # Input validation
        # ==================================================

        if num_samples <= 0:
            raise ValueError(
                "num_samples must be greater than zero."
            )

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be greater than zero."
            )

        if distance_after_volume < 0:
            raise ValueError(
                "distance_after_volume must be non-negative."
            )

        if voxel_size <= 0:
            raise ValueError(
                "voxel_size must be greater than zero."
            )

        if delta_n_raw.device != volume.device:
            raise ValueError(
                "delta_n_raw and volume must be "
                "on the same device."
            )

        if (
            abs(
                float(voxel_size)
                - float(volume.voxel_size)
            ) > 1e-12
        ):
            raise ValueError(
                "voxel_size must match volume.voxel_size."
            )

        if (
            self.geometry_mode == "fractional_sphere"
            or self.normal_mode == "analytic_sphere"
        ):
            if type(volume).__name__.lower() != "sphere":
                raise TypeError(
                    "Fractional sphere geometry and analytical "
                    "sphere normals require a Sphere volume."
                )

        # ==================================================
        # Fixed geometry
        # ==================================================

        geometry = self._get_geometry(
            volume=volume,
            voxel_size=voxel_size,
        )

        grid_mask = geometry["grid_mask"]

        # ==================================================
        # Refractive-index volume
        #
        # Must be rebuilt every forward pass because
        # delta_n_raw is trainable.
        # ==================================================

        n_volume = build_refractive_index_volume(
            volume=volume,
            delta_n_raw=delta_n_raw,
            background_index=1.0,
            grid_mask=grid_mask,
            object_mask=geometry["object_mask"],
        )

        # ==================================================
        # Fresnel geometry
        # ==================================================

        entry_masks = geometry["entry_masks"]
        exit_masks = geometry["exit_masks"]

        surface_normals = geometry["surface_normals"]

        # ==================================================
        # Reference/scattered compatibility
        # ==================================================

        if (
            reference_scattered
            and not return_exit_fields
            and distance_after_volume > 0
        ):

            illumination_name = (
                type(illumination).__name__.lower()
            )

            if (
                "gaussian" in illumination_name
                or "pointsource" in illumination_name
            ):
                raise ValueError(
                    "reference_scattered=True assumes "
                    "incident plane waves. Use "
                    "reference_scattered=False for "
                    "Gaussian or finite beams."
                )

        # ==================================================
        # Sample illumination
        # ==================================================

        (
            wavelengths,
            theta_x,
            theta_y,
            weights,
        ) = illumination.sample(
            num_samples=num_samples,
            resample=resample,
        )

        # ==================================================
        # Validate illumination tensors
        # ==================================================

        if wavelengths.numel() != num_samples:
            raise RuntimeError(
                "Incorrect number of wavelength samples."
            )

        if theta_x.numel() != num_samples:
            raise RuntimeError(
                "Incorrect number of theta_x samples."
            )

        if theta_y.numel() != num_samples:
            raise RuntimeError(
                "Incorrect number of theta_y samples."
            )

        if weights.numel() != num_samples:
            raise RuntimeError(
                "Incorrect number of illumination weights."
            )

        # ==================================================
        # Integrate illumination in batches
        # ==================================================

        total = None

        exit_field_batches = (
            [] if return_exit_fields else None
        )

        for start in range(
            0,
            num_samples,
            batch_size,
        ):

            end = min(
                start + batch_size,
                num_samples,
            )

            wl = wavelengths[start:end]
            tx = theta_x[start:end]
            ty = theta_y[start:end]
            w = weights[start:end]

            # ----------------------------------------------
            # Generate incident fields
            # ----------------------------------------------

            fields = illumination.generate_fields(
                volume=volume,
                wavelengths=wl,
                theta_x=tx,
                theta_y=ty,
            )

            # ----------------------------------------------
            # Shared propagation arguments
            # ----------------------------------------------

            def propagate_batch(
                nv,
                f,
                wl_,
                tx_,
                ty_,
                w_,
            ):
                return propagate_batch_through_volume(
                    n_volume=nv,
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
                    return_exit_fields=return_exit_fields,
                    detector_pixels=detector_pixels,
                    detector_width_m=detector_width_m,
                    reference_scattered=reference_scattered,
                    propagation_scheme=self.propagation_scheme,
                    normal_mode=self.normal_mode,
                    sphere_volume=(
                        volume
                        if self.normal_mode == "analytic_sphere"
                        else None
                    ),
                    boundary_material_index=(
                        volume.base_index
                        if self.use_fresnel
                        else None
                    ),
                    axial_substeps=self.axial_substeps,
                )

            # ----------------------------------------------
            # Checkpointed or direct propagation
            # ----------------------------------------------

            if (
                self.use_checkpoint
                and torch.is_grad_enabled()
            ):

                batch_result = checkpoint(
                    propagate_batch,
                    n_volume,
                    fields,
                    wl,
                    tx,
                    ty,
                    w,
                    use_reentrant=False,
                )

            else:

                batch_result = propagate_batch(
                    n_volume,
                    fields,
                    wl,
                    tx,
                    ty,
                    w,
                )

            # ----------------------------------------------
            # Complex exit fields
            # ----------------------------------------------

            if return_exit_fields:

                exit_field_batches.append(
                    batch_result
                )

                continue

            # ----------------------------------------------
            # Accumulate weighted detector irradiance
            # ----------------------------------------------

            if total is None:

                total = batch_result

            else:

                total = total + batch_result

        # ==================================================
        # Exit-field output
        # ==================================================

        if return_exit_fields:

            return {
                "fields": torch.cat(
                    exit_field_batches,
                    dim=0,
                ),
                "wavelengths": wavelengths,
                "theta_x": theta_x,
                "theta_y": theta_y,
                "weights": weights,
            }

        # ==================================================
        # Detector metadata
        # ==================================================

        if distance_after_volume > 0:

            min_wl = float(
                wavelengths.detach().min().item()
            )

            actual_width = (
                min_wl
                * distance_after_volume
                / voxel_size
                if detector_width_m is None
                else float(detector_width_m)
            )

        else:

            actual_width = (
                volume.grid_shape[-1] * voxel_size
            )

        detector_pitch = (
            actual_width / total.shape[-1]
        )

        return {
            "detector_width_m": actual_width,
            "detector_pixel_pitch_m": detector_pitch,
            "detector_pixel_area_m2": (
                detector_pitch**2
            ),
            "exit_width_m": (
                volume.grid_shape[-1] * voxel_size
            ),
            "exit_height_m": (
                volume.grid_shape[-2] * voxel_size
            ),
            "combined": total,
            "reference_scattered": bool(
                reference_scattered
                and distance_after_volume > 0
            ),
            "wavelengths": wavelengths,
            "theta_x": theta_x,
            "theta_y": theta_y,
            "weights": weights,
        }