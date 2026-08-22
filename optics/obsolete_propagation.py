import torch

from torch.utils.checkpoint import checkpoint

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
    Angular Spectrum transfer function for propagation
    through a homogeneous medium.

    Parameters
    ----------
    wavelength : float or scalar tensor
        Vacuum wavelength in meters.

    voxel_size : float
        Transverse spatial sampling pitch in meters.

    N : int
        Grid size.

    z : float
        Propagation distance in meters.

    refractive_index : float
        Refractive index of propagation medium.

    Returns
    -------
    H : complex tensor
        Shape [N, N].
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

    # Vacuum wave number
    k0 = (
        2.0
        * torch.pi
        / wavelength
    )

    # Wave number in medium
    k = (
        refractive_index
        * k0
    )

    # Spatial frequencies [cycles / meter]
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

    # Convert cycles/m -> radians/m
    kx = 2.0 * torch.pi * FX
    ky = 2.0 * torch.pi * FY

    # Longitudinal wavevector
    kz_squared = (
        k**2
        - kx**2
        - ky**2
    )

    # Complex square root correctly handles
    # propagating and evanescent components.
    kz = torch.sqrt(
        kz_squared.to(torch.complex128)
    )

    H = torch.exp(
        1j
        * kz
        * z
    )

    return H



def propagate(
    field,
    H
):
    """
    Propagates a complex optical field using
    Angular Spectrum propagation.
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


def propagate_medium(
    field,
    distance,
    wavelength,
    voxel_size,
    refractive_index,
):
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


def transmit_interface(
    field,
    n1,
    n2,
):
    T = (
        4.0
        * n1
        * n2
        / (n1 + n2) ** 2
    )

    return (
        field
        * torch.sqrt(
            torch.as_tensor(
                T,
                dtype=field.real.dtype,
                device=field.device,
            )
        )
    )


def reflect_interface(
    field,
    n1,
    n2,
):
    r = (
        n1 - n2
    ) / (
        n1 + n2
    )

    return field * r


def embed_volume_in_grid(volume, delta_n_raw):
    grid_delta_n = torch.zeros(
        volume.grid_shape,
        dtype=volume.dtype,
        device=volume.device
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
        x0:x1
    ] = delta_n_raw * volume.object_mask

    return grid_delta_n


def embed_base_index_in_grid(volume):
    grid_base_index = torch.zeros(
        volume.grid_shape,
        dtype=volume.dtype,
        device=volume.device
    )

    z0 = volume.padding_voxels
    z1 = z0 + volume.object_voxels

    y0 = volume.padding_voxels
    y1 = y0 + volume.object_voxels

    x0 = volume.padding_voxels
    x1 = x0 + volume.object_voxels

    grid_base_index[
        z0:z1,
        y0:y1,
        x0:x1
    ] = volume.base_index * volume.object_mask

    return grid_base_index


def phase_delay_from_refractive_index(grid_delta_n, layer, wavelength, voxel_size):

#def phase_delay_from_refractive_index(grid_delta_n, grid_base_index, layer, wavelength, voxel_size):
    
    #refractive_index = (grid_base_index[layer] + grid_delta_n[layer])

    refractive_index = grid_delta_n[layer]

    phase_delay = (
        2
        * torch.pi
        / wavelength
    ) * refractive_index * voxel_size

    return phase_delay



def forward_model(
    delta_n_raw,
    voxel_size,
    illumination,
    volume,
    distance_after_volume
):
    """
    Simulate propagation through a stack of phase layers.

    Parameters
    ----------
    delta_n_raw : tensor
        Trainable phase stack.
        Shape = (num_layers, N, N)

    voxel_size : float
        Simulation voxel size (meters)

    illumination : object
        Object storing illumination attributes 

    volume : object
        Object storing volume attributes

    wavelength : float
        Optical wavelength (meters)


    distance_after_volume : float
        Distance from last layer to observation surface.

    Returns
    -------
    intensity : tensor
        Normalized projected intensity.
    """

    # --------------------------------------------------
    # Embed refractive index
    # --------------------------------------------------

    grid_delta_n = embed_volume_in_grid(
        volume,
        delta_n_raw,
    )

    #grid_base_index = embed_base_index_in_grid(
    #    volume,
    #)

    # --------------------------------------------------
    # Generate illumination sources
    # --------------------------------------------------

    sources = illumination.generate_sources(volume)

    images = []

    weights = []

    total_intensity = None

    # --------------------------------------------------
    # Propagate each source independently
    # --------------------------------------------------

    for source in sources:

        field = source["field"]

        wavelength = source["wavelength"]

        weight = source["weight"]


        # -----------------------------
        # Air -> Glass interface
        # -----------------------------

        field = transmit_interface(
            field,
            1.0,
            volume.base_index,
        )

        # -----------------------------
        # Through volume
        # -----------------------------

        for layer in range(volume.grid_shape[0]):

            phase_delay = phase_delay_from_refractive_index(
                grid_delta_n,
                #grid_base_index,
                layer,
                wavelength,
                voxel_size,
            )

            field *= torch.exp(1j * phase_delay)

            field = propagate_medium(
                field=field,
                distance=voxel_size,
                wavelength=wavelength,
                voxel_size=voxel_size,
                refractive_index=volume.base_index,
            )

        # -----------------------------
        # Glass -> Air interface
        # -----------------------------

        field = transmit_interface(
            field,
            volume.base_index,
            1.0,
        )

        # -----------------------------
        # Air after glass
        # -----------------------------

        field = propagate_air(
            field=field,
            distance=distance_after_volume,
            wavelength=wavelength,
            voxel_size=voxel_size,
        )

        intensity = torch.abs(field) ** 2

        images.append(intensity)

        weights.append(weight)

        if total_intensity is None:

            total_intensity = weight * intensity

        else:

            total_intensity += weight * intensity


    #total_intensity = total_intensity / total_intensity.max()
    # --------------------------------------------------
    # Return
    # --------------------------------------------------

    return {
        "images": images,
        "combined": total_intensity,
        "weights": weights
    }


# BATCH METHOD FUNCTIONS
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
    Batched Angular Spectrum transfer functions.

    Parameters
    ----------
    wavelengths : tensor
        Vacuum wavelengths.
        Shape [B].

    voxel_size : float
        Transverse spatial sampling pitch.

    N : int
        Grid size.

    z : float
        Propagation distance.

    refractive_index : float
        Homogeneous medium refractive index.

    Returns
    -------
    H : complex tensor
        Shape [B, N, N].
    """

    if device is None:
        device = wavelengths.device

    wavelengths = wavelengths.to(
        device=device,
        dtype=dtype,
    )

    # [B] -> [B, 1, 1]
    wavelength_batch = (
        wavelengths[:, None, None]
    )

    # Vacuum wave number
    k0 = (
        2.0
        * torch.pi
        / wavelength_batch
    )

    # Medium wave number
    k = (
        refractive_index
        * k0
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

    # [1, N, N]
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

    # Broadcast:
    #
    # k  -> [B,1,1]
    # kx -> [1,N,N]
    #
    # result -> [B,N,N]
    kz_squared = (
        k**2
        - kx**2
        - ky**2
    )

    kz = torch.sqrt(
        kz_squared.to(torch.complex128)
    )

    H = torch.exp(
        1j
        * kz
        * z
    )

    return H


def phase_delay_from_refractive_index_batch(
    grid_delta_n,
    layer,
    wavelengths,
    voxel_size,
):
    """
    Batched phase delay.

    Parameters
    ----------
    grid_delta_n : tensor
        Shape [Nz, N, N]

    layer : int

    wavelengths : tensor
        Shape [B]

    voxel_size : float

    Returns
    -------
    phase_delay : tensor
        Shape [B, N, N]
    """

    delta_n_layer = grid_delta_n[layer]

    # [B, 1, 1]
    wavelengths = wavelengths[:, None, None]

    phase_delay = (
        2.0
        * torch.pi
        * delta_n_layer[None, :, :]
        * voxel_size
        / wavelengths
    )

    return phase_delay


def propagate_medium_batch(
    fields,
    distance,
    wavelengths,
    voxel_size,
    refractive_index,
):
    """
    Propagate B optical fields simultaneously.

    fields
        [B, N, N]

    wavelengths
        [B]
    """

    N = fields.shape[-1]

    H = make_transfer_function_batch(
        wavelengths=wavelengths,
        voxel_size=voxel_size,
        N=N,
        z=distance,
        refractive_index=refractive_index,
        device=fields.device,
        dtype=fields.real.dtype,
    )

    spectrum = torch.fft.fft2(
        fields,
        dim=(-2, -1),
    )

    propagated = torch.fft.ifft2(
        spectrum * H,
        dim=(-2, -1),
    )

    return propagated


def propagate_air_batch(
    fields,
    distance,
    wavelengths,
    voxel_size,
):
    return propagate_medium_batch(
        fields=fields,
        distance=distance,
        wavelengths=wavelengths,
        voxel_size=voxel_size,
        refractive_index=1.0,
    )


def propagate_illumination_batch(
    grid_delta_n,
    fields,
    wavelengths,
    weights,
    voxel_size,
    volume,
    distance_after_volume,
):
    """
    Propagate one batch of sunlight samples through the volume.

    Returns the weighted detector irradiance contribution
    of this batch.

    Returns
    -------
    batch_combined : tensor [N, N]
        Weighted contribution to total sunlight irradiance.
    """

    # --------------------------------------------------
    # Air -> glass
    # --------------------------------------------------

    fields = transmit_interface(
        fields,
        1.0,
        volume.base_index,
    )

    # --------------------------------------------------
    # Through the 3D volume
    # --------------------------------------------------

    for layer in range(
        volume.grid_shape[0]
    ):

        phase_delay = (
            phase_delay_from_refractive_index_batch(
                grid_delta_n=grid_delta_n,
                layer=layer,
                wavelengths=wavelengths,
                voxel_size=voxel_size,
            )
        )

        fields = (
            fields
            * torch.exp(
                1j * phase_delay
            )
        )

        fields = propagate_medium_batch(
            fields=fields,
            distance=voxel_size,
            wavelengths=wavelengths,
            voxel_size=voxel_size,
            refractive_index=volume.base_index,
        )

    # --------------------------------------------------
    # Glass -> air
    # --------------------------------------------------

    fields = transmit_interface(
        fields,
        volume.base_index,
        1.0,
    )

    # --------------------------------------------------
    # Final propagation
    # --------------------------------------------------

    fields = propagate_air_batch(
        fields=fields,
        distance=distance_after_volume,
        wavelengths=wavelengths,
        voxel_size=voxel_size,
    )

    # --------------------------------------------------
    # Irradiance
    #
    # [B, N, N]
    # --------------------------------------------------

    intensities = (
        torch.abs(fields) ** 2
    )

    # --------------------------------------------------
    # Weight each QMC sample
    #
    # [B] -> [B,1,1]
    # --------------------------------------------------

    batch_combined = torch.sum(
        intensities
        * weights[:, None, None],
        dim=0,
    )

    return batch_combined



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
    Simulate QMC sunlight through the optical volume using
    illumination batching.

    Parameters
    ----------
    num_samples : int
        Total number of QMC illumination conditions.

    batch_size : int
        Number of illumination fields propagated simultaneously.

    resample : bool
        True during training.
        False for fixed-sample evaluation.

    use_checkpoint : bool
        Use gradient checkpointing to reduce training VRAM.

    Returns
    -------
    dict
        combined :
            Total detector irradiance [W/m²].

        wavelengths :
            Sampled wavelengths.

        theta_x, theta_y :
            Sampled solar-disk angles.

        weights :
            QMC weights.
    """

    # --------------------------------------------------
    # Embed glass structure once
    # --------------------------------------------------

    grid_delta_n = embed_volume_in_grid(
        volume,
        delta_n_raw,
    )

    # --------------------------------------------------
    # Draw QMC illumination parameters
    #
    # Each shape = [num_samples]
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
    # Process illumination in batches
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
        # Generate [B,N,N] incident fields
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
        # Propagate batch
        # ----------------------------------------------

        if (
            use_checkpoint
            and torch.is_grad_enabled()
        ):

            batch_intensity = checkpoint(
                lambda gd, f, wl, w: (
                    propagate_illumination_batch(
                        grid_delta_n=gd,
                        fields=f,
                        wavelengths=wl,
                        weights=w,
                        voxel_size=voxel_size,
                        volume=volume,
                        distance_after_volume=distance_after_volume,
                    )
                ),
                grid_delta_n,
                batch_fields,
                batch_wavelengths,
                batch_weights,
                use_reentrant=False,
            )

        else:

            batch_intensity = propagate_illumination_batch(
                grid_delta_n=grid_delta_n,
                fields=batch_fields,
                wavelengths=batch_wavelengths,
                weights=batch_weights,
                voxel_size=voxel_size,
                volume=volume,
                distance_after_volume=distance_after_volume,
            )

        # ----------------------------------------------
        # Accumulate incoherent sunlight irradiance
        # ----------------------------------------------

        if total_intensity is None:
            total_intensity = batch_intensity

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