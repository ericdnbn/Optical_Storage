import json
from pathlib import Path

import numpy as np
import torch

from optics.propagation import forward_model
from optics.loss import optics_mse, optics_cosine
from optics.observation import intensity, resize_image, observe


def performance_map(
    delta_n_raw,
    voxel_size,
    illumination,
    volume,
    target,
    distance_before_volume,
    distances,
    image_shape
    ):
    """
    Evaluate a trained phase volume over multiple projection distances.

    Parameters
    ----------
    delta_n_raw : Tensor
        Optimized phase volume.

    voxel_size : float

    illumination : Object
        Illumination object

    volume : Object
        Volume object

    target : Tensor
        Target image.

    distance_before_volume : float
        Distance from illumination source to volume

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

        total_intensity = forward_model(
            delta_n_raw=delta_n_raw,
            voxel_size=voxel_size,
            illumination=illumination,
            volume=volume,
            distance_before_volume=distance_before_volume,
            distance_after_volume=distance
        )

        intensity = observe(
            detector_irradiance=total_intensity,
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
            illumination.effective_wavelength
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