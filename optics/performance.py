import json
from pathlib import Path

import numpy as np
import torch

from optics.propagation import forward_model
from optics.loss import optics_mse, optics_cosine
from optics.observation import intensity, resize_image, observe


def performance_map(
    E_in,
    delta_n_raw,
    volume,
    target,
    wavelength,
    voxel_size,
    distances,
    image_shape
    ):
    """
    Evaluate a trained phase volume over multiple projection distances.

    Parameters
    ----------
    phase_raw : Tensor
        Optimized phase volume.

    E_in : Tensor
        Input optical field.

    target : Tensor
        Target image.

    wavelength : float

    voxel_size : float

    layer_spacing : float

    distances : iterable
        Screen distances (meters).

    output_path : Path or None
        Optional json output file.

    Returns
    -------
    list(dict)
    """

    N = target.shape[0]

    results = []

    for distance in distances:

        field = forward_model(
            E_in=E_in,
            delta_n_raw=delta_n_raw,
            volume=volume,
            wavelength=wavelength,
            voxel_size=voxel_size,
            screen_distance=distance,
        )

        intensity = observe(
            field,
            output_shape=image_shape
        )

        mse = optics_mse(
            intensity,
            target
        )

        cosine = optics_cosine(
            intensity,
            target,
            dim=0
        )

        # -------------------------------------
        # Relative brightness
        # -------------------------------------

        peak = float(intensity.max())

        average = float(intensity.mean())

        total_power = float(intensity.sum())

        # -------------------------------------
        # Physical image size
        #
        # Δx = λ z / (N Δf)
        #
        # where Δf = 1/(N pixel_size)
        #
        # simplifies to
        #
        # Δx = λ z / (N * (1/(N*pixel)))
        #     = λ z / pixel_size
        #
        # Total width = Δx * N
        # -------------------------------------

        output_voxel_size = (
            wavelength
            * distance
            / (N * voxel_size)
        )

        width = output_voxel_size * N

        height = width

        results.append(
            {
                "distance_m": float(distance),

                "image_width_m": float(width),

                "image_height_m": float(height),

                "output_voxel_size_m": float(output_voxel_size),

                "peak_intensity": peak,

                "average_intensity": average,

                "relative_total_power": total_power,

                "mse": float(mse),

                "cosine": float(cosine),
            }
        )

    return results