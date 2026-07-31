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
    E_in,
    delta_n_raw,
    volume,
    wavelength,
    voxel_size,
    distance_before_volume,
    distance_after_volume
):
    """
    Simulate propagation through a stack of phase layers.

    Parameters
    ----------
    E_in : complex tensor
        Incoming optical field.

    delta_n_raw : tensor
        Trainable phase stack.
        Shape = (num_layers, N, N)

    volume : object
        Object storing the geometry of the volume    

    wavelength : float
        Optical wavelength (meters)

    pixel_size : float
        Simulation pixel size (meters)

    layer_spacing : float
        Distance between adjacent phase layers (meters)

    screen_distance : float
        Distance from last layer to observation screen.

    Returns
    -------
    intensity : tensor
        Normalized projected intensity.
    """

    N = volume.grid_voxels

    # Start with incoming illumination
    field = propagate_air(
                field=E_in,
                distance=distance_before_volume,
                wavelength=wavelength,
                voxel_size=voxel_size,
            )
    
    field = transmit_interface(
                field,
                n1=1.0,
                n2=volume.base_index,
            )

    # Embed volume in the grid
    grid_delta_n = embed_volume_in_grid(volume=volume, delta_n_raw=delta_n_raw)

    # Embed index in the grid
    grid_base_index = embed_base_index_in_grid(volume=volume)

    # Pass through every layer
    for layer in range(volume.grid_shape[0]):

        phase_delay = phase_delay_from_refractive_index(grid_delta_n=grid_delta_n, grid_base_index=grid_base_index, layer=layer, wavelength=wavelength, voxel_size=voxel_size)

        #phase = phase * volume.mask[layer]

        field = field * torch.exp(1j * phase_delay)

        field = propagate_medium(
                    field,
                    distance=voxel_size,
                    wavelength=wavelength,
                    voxel_size=voxel_size,
                    refractive_index=volume.base_index,
                )

    field = transmit_interface(
                field,
                n1=volume.base_index,
                n2=1.0,
            )
    
    # Final propagation to screen
    field = propagate_air(
                field=field,
                distance=distance_after_volume,
                wavelength=wavelength,
                voxel_size=voxel_size,
            )

    return field