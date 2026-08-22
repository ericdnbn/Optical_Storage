import torch

from torch.utils.checkpoint import checkpoint


# =====================================================
# Angular Spectrum Propagation
# =====================================================

def make_transfer_function(
    wavelength,
    voxel_size,
    N,
    z,
    refractive_index=1.0,
    device=None,
    dtype=torch.float64,
):
    """
    Create an Angular Spectrum transfer function for propagation
    through a homogeneous background medium.

    Uses the physically consistent longitudinal wavevector:

        kz = sqrt(
            (n * k0)^2
            - kx^2
            - ky^2
        )

    where:

        k0 = 2*pi / wavelength

    Parameters
    ----------
    wavelength : float or scalar torch.Tensor
        Vacuum wavelength in meters.

    voxel_size : float
        Transverse sampling pitch in meters.

    N : int
        Grid size.

    z : float
        Propagation distance in meters.

    refractive_index : float
        Homogeneous background refractive index.

    device : torch.device or str, optional
        Device for generated tensors.

    dtype : torch.dtype
        Real-valued floating-point dtype.

    Returns
    -------
    H : torch.Tensor
        Complex Angular Spectrum transfer function.
        Shape = (N, N).
    """

    if device is None:

        if torch.is_tensor(wavelength):
            device = wavelength.device

        else:
            device = "cpu"

    wavelength = torch.as_tensor(
        wavelength,
        dtype=dtype,
        device=device,
    )

    # --------------------------------------------------
    # Wave number in medium
    # --------------------------------------------------

    k0 = (
        2.0
        * torch.pi
        / wavelength
    )

    k = (
        refractive_index
        * k0
    )

    # --------------------------------------------------
    # Spatial frequencies
    # --------------------------------------------------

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

    # cycles/m -> radians/m

    kx = (
        2.0
        * torch.pi
        * FX
    )

    ky = (
        2.0
        * torch.pi
        * FY
    )

    # --------------------------------------------------
    # Longitudinal wavevector
    # --------------------------------------------------

    kz_squared = (
        k**2
        - kx**2
        - ky**2
    )

    # Complex square root correctly represents
    # propagating and evanescent components.

    complex_dtype = (
        torch.complex128
        if dtype == torch.float64
        else torch.complex64
    )

    kz = torch.sqrt(
        kz_squared.to(complex_dtype)
    )

    # --------------------------------------------------
    # Transfer function
    # --------------------------------------------------

    H = torch.exp(
        1j
        * kz
        * z
    )

    return H


def make_transfer_function_batch(
    wavelengths,
    voxel_size,
    N,
    z,
    refractive_index=1.0,
    device=None,
    dtype=torch.float64,
):
    """
    Batched version of make_transfer_function().

    Parameters
    ----------
    wavelengths : torch.Tensor
        Vacuum wavelengths.
        Shape = (B,).

    voxel_size : float
        Transverse sampling pitch.

    N : int
        Grid size.

    z : float
        Propagation distance.

    refractive_index : float
        Homogeneous background refractive index.

    Returns
    -------
    H : torch.Tensor
        Shape = (B, N, N).
    """

    if device is None:
        device = wavelengths.device

    wavelengths = wavelengths.to(
        device=device,
        dtype=dtype,
    )

    wavelength_batch = (
        wavelengths[:, None, None]
    )

    # --------------------------------------------------
    # Medium wave number
    # --------------------------------------------------

    k0 = (
        2.0
        * torch.pi
        / wavelength_batch
    )

    k = (
        refractive_index
        * k0
    )

    # --------------------------------------------------
    # Spatial frequency grid
    # --------------------------------------------------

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
    )[None, :, :]

    ky = (
        2.0
        * torch.pi
        * FY
    )[None, :, :]

    # --------------------------------------------------
    # Longitudinal wavevector
    # --------------------------------------------------

    kz_squared = (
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
        kz_squared.to(complex_dtype)
    )

    H = torch.exp(
        1j
        * kz
        * z
    )

    return H


# =====================================================
# Homogeneous Propagation
# =====================================================

def propagate(
    field,
    H,
):
    """
    Propagate a complex optical field using an Angular Spectrum
    transfer function.

    Works with:

        field shape = (N, N)

    or:

        field shape = (B, N, N)

    FFTs are always performed over the final two spatial axes.
    """

    spectrum = torch.fft.fft2(
        field,
        dim=(-2, -1),
    )

    propagated = torch.fft.ifft2(
        spectrum * H,
        dim=(-2, -1),
    )

    return propagated


def propagate_air(
    field,
    distance,
    wavelength,
    voxel_size,
):
    """
    Propagate one field through homogeneous air.
    """

    H = make_transfer_function(
        wavelength=wavelength,
        voxel_size=voxel_size,
        N=field.shape[-1],
        z=distance,
        refractive_index=1.0,
        device=field.device,
        dtype=field.real.dtype,
    )

    return propagate(
        field,
        H,
    )


def propagate_air_batch(
    fields,
    distance,
    wavelengths,
    voxel_size,
):
    """
    Propagate a batch of fields through homogeneous air.

    Parameters
    ----------
    fields : torch.Tensor
        Shape = (B, N, N).

    wavelengths : torch.Tensor
        Shape = (B,).
    """

    H = make_transfer_function_batch(
        wavelengths=wavelengths,
        voxel_size=voxel_size,
        N=fields.shape[-1],
        z=distance,
        refractive_index=1.0,
        device=fields.device,
        dtype=fields.real.dtype,
    )

    return propagate(
        fields,
        H,
    )


# =====================================================
# Optional Homogeneous-Medium Functions
# =====================================================
#
# These remain useful for debugging homogeneous slabs,
# but are NOT used by the new sphere forward model.
# =====================================================

def propagate_medium(
    field,
    distance,
    wavelength,
    voxel_size,
    refractive_index,
):
    """
    Propagate one field through a homogeneous medium.
    """

    H = make_transfer_function(
        wavelength=wavelength,
        voxel_size=voxel_size,
        N=field.shape[-1],
        z=distance,
        refractive_index=refractive_index,
        device=field.device,
        dtype=field.real.dtype,
    )

    return propagate(
        field,
        H,
    )


def propagate_medium_batch(
    fields,
    distance,
    wavelengths,
    voxel_size,
    refractive_index,
):
    """
    Propagate a batch through a homogeneous medium.

    Not used by the new spatial-index sphere forward model.
    """

    H = make_transfer_function_batch(
        wavelengths=wavelengths,
        voxel_size=voxel_size,
        N=fields.shape[-1],
        z=distance,
        refractive_index=refractive_index,
        device=fields.device,
        dtype=fields.real.dtype,
    )

    return propagate(
        fields,
        H,
    )


# =====================================================
# Interface Functions
# =====================================================
#
# These are retained for slab/debugging applications.
#
# The new sphere forward model does NOT globally apply these,
# because a sphere does not have a single flat air/glass
# interface across the entire x-y plane.
# =====================================================

def transmit_interface(
    field,
    n1,
    n2,
):
    """
    Apply the normal-incidence power transmission coefficient
    under the scalar convention:

        irradiance = |field|^2

    Parameters
    ----------
    field : complex tensor
    n1 : float
        Initial refractive index.
    n2 : float
        Final refractive index.
    """

    T = (
        4.0
        * n1
        * n2
        / (n1 + n2) ** 2
    )

    amplitude_transmission = torch.sqrt(
        torch.as_tensor(
            T,
            dtype=field.real.dtype,
            device=field.device,
        )
    )

    return (
        field
        * amplitude_transmission
    )


def reflect_interface(
    field,
    n1,
    n2,
):
    """
    Normal-incidence reflected field amplitude.

    Retained for diagnostics only.
    """

    R = (
        (n1 - n2)
        / (n1 + n2)
    ) ** 2

    amplitude_reflection = torch.sqrt(
        torch.as_tensor(
            R,
            dtype=field.real.dtype,
            device=field.device,
        )
    )

    return (
        field
        * amplitude_reflection
    )


# =====================================================
# Volume Geometry
# =====================================================

def embed_volume_in_grid(
    volume,
    delta_n_raw,
):
    """
    Embed trainable delta_n into the full padded simulation grid.

    Trainable delta_n exists only inside volume.object_mask.

    Outside the physical object:

        delta_n = 0
    """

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


def embed_mask_in_grid(
    volume,
):
    """
    Embed the physical object's binary mask into the full
    padded simulation grid.

    Returns
    -------
    grid_mask : tensor
        Shape = volume.grid_shape.

        1 -> physical fused-silica volume
        0 -> surrounding air
    """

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


def build_refractive_index_volume(
    volume,
    delta_n_raw,
    background_index=1.0,
):
    """
    Build the complete physical refractive-index volume.

    Outside object:
        n = background_index

    Inside object:
        n = volume.base_index + delta_n_raw

    For an object in air:

        background_index = 1.0

    Therefore:

        n(x,y,z) =
            1
            + mask * (n_glass - 1)
            + delta_n_grid

    Parameters
    ----------
    volume : Volume
        Optical volume object.

    delta_n_raw : torch.Tensor
        Trainable refractive-index perturbation inside the object.

    background_index : float
        Refractive index outside the object.

    Returns
    -------
    n_volume : torch.Tensor
        Full physical refractive-index volume.
        Shape = volume.grid_shape.
    """

    grid_mask = embed_mask_in_grid(
        volume,
    )

    grid_delta_n = embed_volume_in_grid(
        volume,
        delta_n_raw,
    )

    n_volume = (
        background_index
        + grid_mask
        * (
            volume.base_index
            - background_index
        )
        + grid_delta_n
    )

    return n_volume


# =====================================================
# Spatial Index Phase Screens
# =====================================================

def phase_delay_from_index_map(
    n_layer,
    wavelength,
    voxel_size,
    background_index=1.0,
):
    """
    Calculate the additional phase accumulated by a spatially
    varying refractive-index layer relative to the homogeneous
    background propagation medium.

    Phase:

        phi(x,y)
            = k0
            * [n(x,y) - n_background]
            * dz

    Parameters
    ----------
    n_layer : torch.Tensor
        Shape = (N, N).

    wavelength : float or scalar tensor
        Vacuum wavelength.

    voxel_size : float
        Axial step size.

    background_index : float
        Refractive index represented by the propagation operator.

    Returns
    -------
    phase_delay : torch.Tensor
        Shape = (N, N).
    """

    relative_index = (
        n_layer
        - background_index
    )

    phase_delay = (
        2.0
        * torch.pi
        / wavelength
        * relative_index
        * voxel_size
    )

    return phase_delay


def phase_delay_from_index_map_batch(
    n_layer,
    wavelengths,
    voxel_size,
    background_index=1.0,
):
    """
    Batched version of phase_delay_from_index_map().

    Parameters
    ----------
    n_layer : torch.Tensor
        Shape = (N, N).

    wavelengths : torch.Tensor
        Shape = (B,).

    Returns
    -------
    phase_delay : torch.Tensor
        Shape = (B, N, N).
    """

    relative_index = (
        n_layer
        - background_index
    )

    wavelength_batch = (
        wavelengths[:, None, None]
    )

    phase_delay = (
        2.0
        * torch.pi
        * relative_index[None, :, :]
        * voxel_size
        / wavelength_batch
    )

    return phase_delay


# =====================================================
# Single-Source Spatial-Index Propagation
# =====================================================

def propagate_through_index_volume(
    field,
    wavelength,
    n_volume,
    voxel_size,
    background_index=1.0,
):
    """
    Propagate one optical field through a spatially varying
    refractive-index volume using split-step propagation.

    Each step:

        1. Apply local refractive-index phase screen.
        2. Propagate through one voxel of homogeneous background.

    Parameters
    ----------
    field : torch.Tensor
        Shape = (N, N).

    wavelength : float or scalar tensor

    n_volume : torch.Tensor
        Shape = (Nz, N, N).

    voxel_size : float

    background_index : float
        Usually 1.0 for air.

    Returns
    -------
    field : torch.Tensor
        Output field after the entire volume.
    """

    for layer in range(
        n_volume.shape[0]
    ):

        # ----------------------------------------------
        # Spatial refractive-index phase
        # ----------------------------------------------

        phase_delay = (
            phase_delay_from_index_map(
                n_layer=n_volume[layer],
                wavelength=wavelength,
                voxel_size=voxel_size,
                background_index=background_index,
            )
        )

        field = (
            field
            * torch.exp(
                1j
                * phase_delay
            )
        )

        # ----------------------------------------------
        # Homogeneous background propagation
        # ----------------------------------------------

        H = make_transfer_function(
            wavelength=wavelength,
            voxel_size=voxel_size,
            N=field.shape[-1],
            z=voxel_size,
            refractive_index=background_index,
            device=field.device,
            dtype=field.real.dtype,
        )

        field = propagate(
            field,
            H,
        )

    return field


# =====================================================
# Batched Spatial-Index Propagation
# =====================================================

def propagate_through_index_volume_batch(
    fields,
    wavelengths,
    n_volume,
    voxel_size,
    background_index=1.0,
):
    """
    Propagate a batch of illumination fields through a spatially
    varying refractive-index volume.

    Parameters
    ----------
    fields : torch.Tensor
        Shape = (B, N, N).

    wavelengths : torch.Tensor
        Shape = (B,).

    n_volume : torch.Tensor
        Shape = (Nz, N, N).

    voxel_size : float

    background_index : float
        Usually 1.0.

    Returns
    -------
    fields : torch.Tensor
        Shape = (B, N, N).
    """

    # --------------------------------------------------
    # Background transfer functions only depend on
    # wavelength and dz, not on layer.
    #
    # Calculate once per illumination batch rather
    # than once per z-layer.
    # --------------------------------------------------

    H_background = make_transfer_function_batch(
        wavelengths=wavelengths,
        voxel_size=voxel_size,
        N=fields.shape[-1],
        z=voxel_size,
        refractive_index=background_index,
        device=fields.device,
        dtype=fields.real.dtype,
    )

    for layer in range(
        n_volume.shape[0]
    ):

        # ----------------------------------------------
        # Local material phase
        # ----------------------------------------------

        phase_delay = (
            phase_delay_from_index_map_batch(
                n_layer=n_volume[layer],
                wavelengths=wavelengths,
                voxel_size=voxel_size,
                background_index=background_index,
            )
        )

        fields = (
            fields
            * torch.exp(
                1j
                * phase_delay
            )
        )

        # ----------------------------------------------
        # Homogeneous background propagation
        # ----------------------------------------------

        fields = propagate(
            fields,
            H_background,
        )

    return fields


# =====================================================
# Single-Source Forward Model
# =====================================================

def forward_model(
    delta_n_raw,
    voxel_size,
    illumination,
    volume,
    distance_after_volume,
):
    """
    Sequential reference forward model.

    Intended primarily for debugging and verification.

    IMPORTANT
    ---------
    This expects illumination.generate_sources(volume) to exist.

    The QMC Sunlight implementation may instead use the batched
    forward model exclusively.

    Physics
    -------
    Outside volume:
        air

    Inside volume:
        base_index + trainable delta_n

    Propagation background:
        air
    """

    # --------------------------------------------------
    # Build full material index volume
    # --------------------------------------------------

    n_volume = build_refractive_index_volume(
        volume=volume,
        delta_n_raw=delta_n_raw,
        background_index=1.0,
    )

    # --------------------------------------------------
    # Generate sources
    # --------------------------------------------------

    sources = illumination.generate_sources(
        volume
    )

    images = []
    weights = []

    total_intensity = None

    # --------------------------------------------------
    # Propagate every incoherent source independently
    # --------------------------------------------------

    for source in sources:

        field = source["field"]

        wavelength = source["wavelength"]

        weight = source["weight"]

        # ----------------------------------------------
        # Through air + spatial glass volume
        # ----------------------------------------------

        field = propagate_through_index_volume(
            field=field,
            wavelength=wavelength,
            n_volume=n_volume,
            voxel_size=voxel_size,
            background_index=1.0,
        )

        # ----------------------------------------------
        # Air after object
        # ----------------------------------------------

        field = propagate_air(
            field=field,
            distance=distance_after_volume,
            wavelength=wavelength,
            voxel_size=voxel_size,
        )

        # ----------------------------------------------
        # Physical irradiance
        # ----------------------------------------------

        intensity = (
            torch.abs(field) ** 2
        )

        images.append(
            intensity
        )

        weights.append(
            weight
        )

        if total_intensity is None:

            total_intensity = (
                weight
                * intensity
            )

        else:

            total_intensity = (
                total_intensity
                + weight
                * intensity
            )

    return {
        "images": images,
        "combined": total_intensity,
        "weights": weights,
    }


# =====================================================
# One Illumination Batch
# =====================================================

def propagate_illumination_batch(
    n_volume,
    fields,
    wavelengths,
    weights,
    voxel_size,
    distance_after_volume,
):
    """
    Propagate one QMC illumination batch through the spatial
    refractive-index volume.

    Parameters
    ----------
    n_volume : torch.Tensor
        Shape = (Nz, N, N).

    fields : torch.Tensor
        Shape = (B, N, N).

    wavelengths : torch.Tensor
        Shape = (B,).

    weights : torch.Tensor
        Shape = (B,).

    voxel_size : float

    distance_after_volume : float

    Returns
    -------
    batch_combined : torch.Tensor
        Weighted detector irradiance contribution.
        Shape = (N, N).
    """

    # --------------------------------------------------
    # Through spatial index volume
    # --------------------------------------------------

    fields = (
        propagate_through_index_volume_batch(
            fields=fields,
            wavelengths=wavelengths,
            n_volume=n_volume,
            voxel_size=voxel_size,
            background_index=1.0,
        )
    )

    # --------------------------------------------------
    # Air after object
    # --------------------------------------------------

    fields = propagate_air_batch(
        fields=fields,
        distance=distance_after_volume,
        wavelengths=wavelengths,
        voxel_size=voxel_size,
    )

    # --------------------------------------------------
    # Irradiance
    # --------------------------------------------------

    intensities = (
        torch.abs(fields) ** 2
    )

    # --------------------------------------------------
    # Incoherent weighted integration
    # --------------------------------------------------

    batch_combined = torch.sum(
        intensities
        * weights[:, None, None],
        dim=0,
    )

    return batch_combined


# =====================================================
# Batched QMC Forward Model
# =====================================================

def forward_model_batch(
    delta_n_raw,
    voxel_size,
    illumination,
    volume,
    distance_after_volume,
    num_samples,
    batch_size,
    resample=True,
    use_checkpoint=True,
):
    """
    Batched sunlight forward model.

    The complete QMC source set is divided into illumination
    batches for GPU processing.

    Parameters
    ----------
    delta_n_raw : torch.Tensor
        Trainable refractive-index perturbation.

    voxel_size : float
        Simulation voxel size.

    illumination : Sunlight
        QMC sunlight illumination object.

    volume : Volume
        Physical optical volume.

    distance_after_volume : float
        Air propagation distance after the volume.

    num_samples : int
        Total QMC illumination samples.

    batch_size : int
        Number of illumination fields propagated simultaneously.

    resample : bool
        True:
            draw new QMC samples.

        False:
            reuse cached QMC samples.

    use_checkpoint : bool
        Use gradient checkpointing during training.

    Returns
    -------
    dict

        combined :
            Detector irradiance in W/m².

        wavelengths :
            QMC wavelength samples.

        theta_x :
            QMC x-angle samples.

        theta_y :
            QMC y-angle samples.

        weights :
            QMC weights.
    """

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be greater than zero."
        )

    if num_samples <= 0:
        raise ValueError(
            "num_samples must be greater than zero."
        )

    # --------------------------------------------------
    # Build the complete physical refractive-index volume
    #
    # Outside:
    #     n = 1
    #
    # Inside sphere:
    #     n = base_index + delta_n_raw
    # --------------------------------------------------

    n_volume = build_refractive_index_volume(
        volume=volume,
        delta_n_raw=delta_n_raw,
        background_index=1.0,
    )

    # --------------------------------------------------
    # Draw QMC solar conditions
    # --------------------------------------------------

    (
        wavelengths,
        theta_x,
        theta_y,
        weights,
    ) = illumination.sample(
        num_samples=num_samples,
        resample=resample,
    )

    total_intensity = None

    # --------------------------------------------------
    # Illumination batches
    # --------------------------------------------------

    for start in range(
        0,
        num_samples,
        batch_size,
    ):

        end = min(
            start + batch_size,
            num_samples,
        )

        batch_wavelengths = (
            wavelengths[start:end]
        )

        batch_theta_x = (
            theta_x[start:end]
        )

        batch_theta_y = (
            theta_y[start:end]
        )

        batch_weights = (
            weights[start:end]
        )

        # ----------------------------------------------
        # Generate incident solar fields
        #
        # Shape:
        #     [B, N, N]
        # ----------------------------------------------

        batch_fields = (
            illumination.generate_fields(
                volume=volume,
                wavelengths=batch_wavelengths,
                theta_x=batch_theta_x,
                theta_y=batch_theta_y,
            )
        )

        # ----------------------------------------------
        # Propagate illumination batch
        # ----------------------------------------------

        if (
            use_checkpoint
            and torch.is_grad_enabled()
        ):

            batch_intensity = checkpoint(
                lambda nv, f, wl, w: (
                    propagate_illumination_batch(
                        n_volume=nv,
                        fields=f,
                        wavelengths=wl,
                        weights=w,
                        voxel_size=voxel_size,
                        distance_after_volume=distance_after_volume,
                    )
                ),
                n_volume,
                batch_fields,
                batch_wavelengths,
                batch_weights,
                use_reentrant=False,
            )

        else:

            batch_intensity = (
                propagate_illumination_batch(
                    n_volume=n_volume,
                    fields=batch_fields,
                    wavelengths=batch_wavelengths,
                    weights=batch_weights,
                    voxel_size=voxel_size,
                    distance_after_volume=distance_after_volume,
                )
            )

        # ----------------------------------------------
        # Add incoherent batch contribution
        # ----------------------------------------------

        if total_intensity is None:

            total_intensity = (
                batch_intensity
            )

        else:

            total_intensity = (
                total_intensity
                + batch_intensity
            )

    return {
        "combined": total_intensity,
        "wavelengths": wavelengths,
        "theta_x": theta_x,
        "theta_y": theta_y,
        "weights": weights,
    }