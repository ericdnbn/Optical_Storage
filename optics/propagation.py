import torch

def make_transfer_function(
    wavelength,
    voxel_size,
    N,
    z,
    refractive_index=1.0
):
    """
    Creates the Angular Spectrum transfer function for
    propagation over distance z.

    Parameters
    ----------
    wavelength : float
        Optical wavelength in meters.

    voxel_size : float
        Physical size of one simulation voxel.

    N : int
        Grid size (N x N).

    z : float
        Propagation distance in meters.

    Returns
    -------
    H : complex tensor
        Angular spectrum transfer function.
    """

    # Wave number
    k = 2 * torch.pi * refractive_index / wavelength

    # Spatial frequency coordinates
    fx = torch.fft.fftfreq(
        N,
        d=voxel_size
    )

    fy = torch.fft.fftfreq(
        N,
        d=voxel_size
    )

    # 2D frequency grid
    FX, FY = torch.meshgrid(
        fx,
        fy,
        indexing="ij"
    )

    # Quantity inside the square root
    inside = (
        1
        - (wavelength * FX) ** 2
        - (wavelength * FY) ** 2
    )

    # Prevent negative values from numerical error
    inside = torch.clamp(
        inside,
        min=0
    )

    # Angular Spectrum transfer function
    H = torch.exp(
        1j
        * k
        * z
        * torch.sqrt(inside)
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

    spectrum = torch.fft.fft2(field)

    propagated = torch.fft.ifft2(
        spectrum * H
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
        N=field.shape[0],
        z=distance,
        refractive_index=1.0,
    )

    return propagate(field, H)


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
        N=field.shape[0],
        z=distance,
        refractive_index=refractive_index,
    )

    return propagate(field, H)


def transmit_interface(
    field,
    n1,
    n2,
):
    t = (
        2 * n1
        / (n1 + n2)
    )

    return field * t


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


def phase_delay_from_refractive_index(grid_delta_n, grid_base_index, layer, wavelength, voxel_size):
    
    refractive_index = (grid_base_index[layer] + grid_delta_n[layer])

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
    distance_before_volume,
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

    distance_before_volume: float
        Distance from the light source to the front edge of the volume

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

    grid_base_index = embed_base_index_in_grid(
        volume,
    )

    # --------------------------------------------------
    # Generate illumination sources
    # --------------------------------------------------

    sources = illumination.generate_sources(volume)

    total_intensity = None

    # --------------------------------------------------
    # Propagate each source independently
    # --------------------------------------------------

    for source in sources:

        field = source["field"]

        wavelength = source["wavelength"]

        weight = source["weight"]

        # -----------------------------
        # Air before glass
        # -----------------------------

        field = propagate_air(
            field=field,
            distance=distance_before_volume,
            wavelength=wavelength,
            voxel_size=voxel_size,
        )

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
                grid_base_index,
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

        if total_intensity is None:

            total_intensity = weight * intensity

        else:

            total_intensity += weight * intensity


    total_intensity = total_intensity / total_intensity.max()
    # --------------------------------------------------
    # Return
    # --------------------------------------------------

    return total_intensity