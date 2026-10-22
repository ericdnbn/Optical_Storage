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
):
    """
    Embed the trainable refractive-index perturbation into
    the full computational propagation grid.

    delta_n_raw must have exactly the same shape as
    volume.object_mask.
    """

    if tuple(
        delta_n_raw.shape
    ) != tuple(
        volume.object_shape
    ):
        raise ValueError(
            "delta_n_raw shape must match "
            f"volume.object_shape. Got "
            f"{tuple(delta_n_raw.shape)} vs "
            f"{volume.object_shape}."
        )

    grid_delta_n = torch.zeros(
        volume.grid_shape,
        dtype=volume.dtype,
        device=volume.device,
    )

    grid_delta_n[
        volume.object_slices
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
    """Differentiable single-FFT-equivalent Fresnel diffraction integral.

    The exit field is interpreted as samples of a *finite, square,
    illuminated aperture* of width N * input_pitch_m; field outside it
    is zero. The detector is a separate, explicitly sampled plane.

    For each wavelength, evaluates the paraxial Fresnel integral at
    arbitrary detector coordinates by separable matrix products:

      U(X,Y) = exp(ikz)/(i lambda z) exp(ik(X²+Y²)/(2z))
               * dx² sum_xy U(x,y) exp(ik(x²+y²)/(2z))
                              exp(-i2pi(xX+yY)/(lambda z)).

    This avoids the *same-grid periodic wraparound* of the previous
    detector propagation. It does NOT cure undersampling of the exit
    field, finite-aperture truncation, or inadequacy of scalar/paraxial
    optics. A finite detector may collect less than the exit power.

    If detector_width_m is omitted, use the smallest-wavelength
    non-aliased Fourier period lambda_min * z / dx. This is a numerical
    default, NOT a physical detector specification; pass a real width
    explicitly for scientific runs. The width must not exceed this
    period, or the discretized exit field aliases in the detector.

    Returns: (complex fields [B,M,M], metadata dict).
    """
    if exit_fields.ndim != 3 or exit_fields.shape[-1] != exit_fields.shape[-2]:
        raise ValueError('exit_fields must have shape [B,N,N]')
    if wavelengths.ndim != 1 or wavelengths.numel() != exit_fields.shape[0]:
        raise ValueError('wavelengths must have shape [B]')
    if distance_m <= 0 or input_pitch_m <= 0:
        raise ValueError('distance_m and input_pitch_m must be positive')
    N = exit_fields.shape[-1]
    M = N if detector_pixels is None else int(detector_pixels)
    if M < 2:
        raise ValueError('detector_pixels must be >= 2')
    wl_min = float(wavelengths.detach().min().item())
    max_width = wl_min * float(distance_m) / float(input_pitch_m)
    width = max_width if detector_width_m is None else float(detector_width_m)
    if not 0 < width <= max_width * (1 + 1e-8):
        raise ValueError(
            f'detector_width_m must be in (0, {max_width:.6g}] m for this '
            'sampled Fresnel propagator. Refine the exit grid to support '
            'a larger non-aliased detector field of view.'
        )
    # Use the same centered, pixel-centered coordinates on both planes.
    rdtype = exit_fields.real.dtype
    device = exit_fields.device
    x = (torch.arange(N, device=device, dtype=rdtype) - (N-1)/2) * input_pitch_m
    X = (torch.arange(M, device=device, dtype=rdtype) - (M-1)/2) * (width/M)
    k = (2 * torch.pi / wavelengths).to(dtype=rdtype)
    # [B,M,N] and [B,N,M] Fourier kernels
    kernel = torch.exp(
        (-1j * (k / distance_m)[:, None, None]) * X[None, :, None] * x[None, None, :]
    )
    chirp_in = torch.exp(
        (0.5j * (k / distance_m)[:, None, None]) *
        (x[None, :, None]**2 + x[None, None, :]**2)
    )
    f = exit_fields * chirp_in
    f = torch.matmul(kernel, f)
    f = torch.matmul(f, kernel.transpose(-1, -2))
    chirp_out = torch.exp(
        (0.5j * (k / distance_m)[:, None, None]) *
        (X[None, :, None]**2 + X[None, None, :]**2)
    )
    # Global exp(ikz) omitted: it cancels from intensity and its
    # parameter derivatives; keep the physical 1/(lambda*z) amplitude.
    f = f * chirp_out * ((input_pitch_m**2) / (1j * wavelengths[:, None, None] * distance_m))
    return f, {
        'detector_width_m': width,
        'detector_pixel_pitch_m': width / M,
        'detector_pixels': M,
        'exit_pixel_pitch_m': float(input_pitch_m),
        'exit_width_m': N * float(input_pitch_m),
        'detector_distance_m': float(distance_m),
        'sampling_width_limit_m': max_width,
        'model': 'finite-aperture scaled Fresnel (paraxial)',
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
    Air -> material Fresnel transmission.

    Uses the known incident illumination direction and the
    local outward surface normal derived from the volume
    geometry.

    Parameters
    ----------
    fields : complex tensor [B, Ny, Nx]

    theta_x : tensor [B]

    theta_y : tensor [B]

    entry_mask : bool tensor [Ny, Nx]

    surface_normals : tensor [3, Ny, Nx]
        Local outward material surface normals for the
        current z layer.

    n_inside : tensor [Ny, Nx]
        Local refractive-index map.
    """

    directions = illumination_directions(
        theta_x,
        theta_y,
    )

    nx = (
        surface_normals[0]
    )

    ny = (
        surface_normals[1]
    )

    nz = (
        surface_normals[2]
    )

    # ==================================================
    # Incidence angle
    #
    # cos(theta_i) = |k_hat dot n_hat|
    #
    # Absolute value is used because the outward normal
    # at the entrance points opposite the incoming ray.
    # ==================================================

    cos_i = torch.abs(
        directions[
            :, 0, None, None
        ] * nx
        +
        directions[
            :, 1, None, None
        ] * ny
        +
        directions[
            :, 2, None, None
        ] * nz
    )

    # ==================================================
    # Material index only matters at boundary pixels.
    # ==================================================

    boundary_index = torch.where(
        entry_mask,
        n_inside,
        torch.ones_like(
            n_inside
        ),
    )

    T = fresnel_unpolarized_transmission(
        n1=1.0,
        n2=boundary_index[None],
        cos_theta_i=cos_i,
    )

    zero_transmission = (
        T <= 0.0
    )

    amplitude = safe_sqrt_nonnegative(
        T,
        zero_mask=zero_transmission,
    )

    return torch.where(
        entry_mask[None],
        fields
        * amplitude,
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
    Material -> air Fresnel transmission.

    Uses the local propagated optical wavevector and the
    local outward surface normal derived from arbitrary
    volume geometry.

    Parameters
    ----------
    fields : complex tensor [B, Ny, Nx]

    wavelengths : tensor [B]

    exit_mask : bool tensor [Ny, Nx]

    surface_normals : tensor [3, Ny, Nx]
        Local outward material surface normals for the
        current z layer.

    n_inside : tensor [Ny, Nx]

    voxel_size : float
    """

    boundary_index = torch.where(
        exit_mask,
        n_inside,
        torch.ones_like(
            n_inside
        ),
    )

    # ==================================================
    # Current local wave direction after propagation
    # through the material.
    # ==================================================

    k_hat = local_wavevector_direction(
        fields=fields,
        wavelengths=wavelengths,
        refractive_index_map=boundary_index,
        voxel_size=voxel_size,
    )

    normals = (
        surface_normals[None]
    )

    cos_i = torch.abs(
        torch.sum(
            k_hat
            * normals,
            dim=1,
        )
    )

    T = fresnel_unpolarized_transmission(
        n1=boundary_index[None],
        n2=1.0,
        cos_theta_i=cos_i,
    )

    zero_transmission = (
        T <= 0.0
    )

    amplitude = safe_sqrt_nonnegative(
        T,
        zero_mask=zero_transmission,
    )

    return torch.where(
        exit_mask[None],
        fields
        * amplitude,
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
):
    """
    Propagate one illumination batch through an arbitrary
    voxelized refractive-index volume.

    Geometry is represented by:

        n_volume
        entry_masks
        exit_masks
        surface_normals

    No assumption is made about whether the object is a
    sphere, cube, cylinder, or imported CAD geometry.

    Parameters
    ----------
    n_volume : tensor [Nz, Ny, Nx]

    entry_masks : bool tensor [Nz, Ny, Nx]

    exit_masks : bool tensor [Nz, Ny, Nx]

    surface_normals : tensor [3, Nz, Ny, Nx]

    fields : complex tensor [B, Ny, Nx]

    wavelengths : tensor [B]

    theta_x : tensor [B]

    theta_y : tensor [B]

    weights : tensor [B]

    voxel_size : float

    distance_after_volume : float
    """

    entrance_fields = fields if reference_scattered and not return_exit_fields else None

    N = (
        fields.shape[-1]
    )

    # ==================================================
    # Air propagation between consecutive z slices.
    #
    # Because wavelength and dz remain constant within
    # this illumination batch, calculate this once.
    # ==================================================

    H_air_step = (
        make_transfer_function_batch(
            wavelengths=wavelengths,
            voxel_size=voxel_size,
            N=N,
            z=voxel_size,
            refractive_index=1.0,
        )
    )

    # ==================================================
    # March forward through arbitrary geometry
    # ==================================================

    for layer in range(
        n_volume.shape[0]
    ):

        n_layer = (
            n_volume[layer]
        )

        normals_layer = (
            surface_normals[
                :,
                layer,
                :,
                :
            ]
        )

        # ----------------------------------------------
        # Air -> material boundaries
        # ----------------------------------------------

        if (
            entry_masks[
                layer
            ].any()
        ):

            fields = (
                apply_entry_fresnel(
                    fields=fields,
                    theta_x=theta_x,
                    theta_y=theta_y,
                    entry_mask=entry_masks[
                        layer
                    ],
                    surface_normals=normals_layer,
                    n_inside=n_layer,
                )
            )

        # ----------------------------------------------
        # Spatial refractive-index phase
        # ----------------------------------------------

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
                1j
                * phase
            )
        )

        # ----------------------------------------------
        # Forward propagation one dz
        # ----------------------------------------------

        fields = propagate(
            fields,
            H_air_step,
        )

        # ----------------------------------------------
        # Material -> air boundaries
        # ----------------------------------------------

        if (
            exit_masks[
                layer
            ].any()
        ):

            fields = (
                apply_exit_fresnel(
                    fields=fields,
                    wavelengths=wavelengths,
                    exit_mask=exit_masks[
                        layer
                    ],
                    surface_normals=normals_layer,
                    n_inside=n_layer,
                    voxel_size=voxel_size,
                )
            )
    # Return complex fields after the final volume slice
    # and Fresnel boundary operations, before long-distance
    # propagation to the detector.
    if return_exit_fields:
        return fields

    # Detector plane has its own coordinates and physical pixel area.
    if distance_after_volume == 0:
        detector_fields = fields
    elif reference_scattered:
        detector_fields, _ = propagate_reference_plus_scattered(
            exit_fields=fields,
            entrance_fields=entrance_fields,
            wavelengths=wavelengths,
            theta_x=theta_x,
            theta_y=theta_y,
            voxel_size=voxel_size,
            volume_depth_m=n_volume.shape[0] * voxel_size,
            distance_m=distance_after_volume,
            observation_pixels=detector_pixels,
            observation_width_m=detector_width_m,
        )
    else:
        detector_fields, _ = propagate_to_detector_fresnel(
            exit_fields=fields,
            wavelengths=wavelengths,
            input_pitch_m=voxel_size,
            distance_m=distance_after_volume,
            detector_pixels=detector_pixels,
            detector_width_m=detector_width_m,
        )
    return torch.sum(
        detector_fields.abs().square() * weights[:, None, None], dim=0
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

        self._geometry_cache = {}


    def _get_geometry(
        self,
        volume,
        voxel_size,
    ):
        """
        Build and cache geometry-dependent quantities.

        The cached geometry depends only on the physical object's
        occupancy mask and voxel spacing, not on trainable delta_n.

        Works for arbitrary Volume subclasses.
        """

        key = (
            id(volume),
            float(voxel_size),
            str(volume.device),
            tuple(volume.grid_shape),
            tuple(volume.object_shape),
        )

        if key not in self._geometry_cache:

            # ==================================================
            # Full material occupancy map
            # ==================================================

            grid_mask = (
                embed_mask_in_grid(
                    volume
                )
            )

            # ==================================================
            # Forward z boundary crossings
            # ==================================================

            (
                entry_masks,
                exit_masks,
            ) = build_boundary_masks(
                grid_mask
            )

            # ==================================================
            # Generic surface geometry
            #
            # surface_normals:
            #
            #     [3, Nz, Ny, Nx]
            #
            # signed_distance:
            #
            #     [Nz, Ny, Nx]
            # ==================================================

            (
                surface_normals,
                signed_distance,
                smoothed_signed_distance,
            ) = build_surface_normal_volume(
                grid_mask=grid_mask,
                voxel_size=voxel_size,
                smoothing_sigma_voxels=1.0,
            )

            self._geometry_cache[key] = {
                "grid_mask": grid_mask,
                "entry_masks": entry_masks,
                "exit_masks": exit_masks,
                "surface_normals": surface_normals,
                "signed_distance": signed_distance,
                "smoothed_signed_distance": smoothed_signed_distance,
            }

        return (
            self._geometry_cache[
                key
            ]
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
        return_exit_fields=False,
        detector_pixels=None,
        detector_width_m=None,
        reference_scattered=True,
    ):
        """
        Propagate sampled illumination through a trainable
        refractive-index sphere using the split-step solver.

        Parameters
        ----------
        delta_n_raw : torch.Tensor
            Trainable refractive-index perturbation inside the volume.

        voxel_size : float
            Spatial voxel size in meters.

        illumination : Illumination
            Illumination object supporting:
                sample()
                generate_fields()

        volume : Volume
            Optical volume.

        distance_after_volume : float
            Propagation distance from the end of the computational
            volume to the detector plane.

        num_samples : int
            Total number of illumination samples.

        batch_size : int
            Number of illumination samples propagated simultaneously.

        resample : bool
            If True, draw a new illumination sample set.
            If False, reuse the illumination cache.

        Returns
        -------
        dict
            combined
            wavelengths
            theta_x
            theta_y
            weights
        """

        # ==================================================
        # Validate solver inputs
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
                "delta_n_raw and volume must be on the same device."
            )

        # ==================================================
        # Construct current physical refractive-index volume
        #
        # This MUST be rebuilt every forward pass because
        # delta_n_raw changes during optimization.
        # ==================================================

        n_volume = build_refractive_index_volume(
            volume=volume,
            delta_n_raw=delta_n_raw,
            background_index=1.0,
        )

        # ==================================================
        # Static sphere geometry
        #
        # Mask and surface geometry do NOT depend on
        # delta_n_raw, so retrieve them from the cache.
        # ==================================================

        # ==================================================
        # Static geometry
        #
        # Geometry depends on object shape but NOT trainable
        # delta_n, so it can be cached.
        # ==================================================

        geometry = self._get_geometry(
            volume=volume,
            voxel_size=voxel_size,
        )

        grid_mask = geometry[
            "grid_mask"
        ]

        if self.use_fresnel:

            entry_masks = geometry[
                "entry_masks"
            ]

            exit_masks = geometry[
                "exit_masks"
            ]

            surface_normals = geometry[
                "surface_normals"
            ]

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

        # ==================================================
        # Sample illumination distribution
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
        # Sanity check illumination tensors
        # ==================================================

        if wavelengths.numel() != num_samples:
            raise RuntimeError(
                "Illumination sampler returned the wrong number "
                "of wavelength samples."
            )

        if theta_x.numel() != num_samples:
            raise RuntimeError(
                "Illumination sampler returned the wrong number "
                "of theta_x samples."
            )

        if theta_y.numel() != num_samples:
            raise RuntimeError(
                "Illumination sampler returned the wrong number "
                "of theta_y samples."
            )

        if weights.numel() != num_samples:
            raise RuntimeError(
                "Illumination sampler returned the wrong number "
                "of sample weights."
            )

        # ==================================================
        # Integrate incoherent illumination in batches
        # ==================================================

        total = None
        exit_field_batches = [] if return_exit_fields else None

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

            # ----------------------------------------------
            # Generate incident complex fields
            #
            # Shape:
            #     [B, Ny, Nx]
            # ----------------------------------------------

            fields = illumination.generate_fields(
                volume=volume,
                wavelengths=wl,
                theta_x=tx,
                theta_y=ty,
            )

            # ----------------------------------------------
            # Propagate this illumination batch
            # ----------------------------------------------

            if (
                self.use_checkpoint
                and torch.is_grad_enabled()
            ):

                batch_image = checkpoint(
                    lambda nv, f, wl_, tx_, ty_, w_: (
                        propagate_batch_through_volume(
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
                        return_exit_fields=return_exit_fields,
                        detector_pixels=detector_pixels,
                        detector_width_m=detector_width_m,
                        reference_scattered=reference_scattered,
                    )
                )

            if return_exit_fields:
                exit_field_batches.append(batch_image)
                continue

            # ----------------------------------------------
            # Each batch already contains its globally
            # weighted intensity contribution.
            # ----------------------------------------------

            if total is None:

                total = batch_image

            else:

                total = (
                    total
                    + batch_image
                )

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

        if distance_after_volume > 0:
            min_wl = float(wavelengths.detach().min().item())
            actual_width = (
                min_wl * distance_after_volume / voxel_size
                if detector_width_m is None else float(detector_width_m)
            )
        else:
            actual_width = volume.grid_shape[-1] * voxel_size
        return {
            "detector_width_m": actual_width,
            "detector_pixel_pitch_m": actual_width / total.shape[-1],
            "detector_pixel_area_m2": (actual_width / total.shape[-1])**2,
            "exit_width_m": volume.grid_shape[-1] * voxel_size,
            "combined": total,
            "reference_scattered": bool(reference_scattered and distance_after_volume > 0),
            "wavelengths": wavelengths,
            "theta_x": theta_x,
            "theta_y": theta_y,
            "weights": weights,
        }