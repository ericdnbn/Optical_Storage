import json
from pathlib import Path

import numpy as np
import torch

from optics.obsolete_propagation import forward_model, forward_model_batch
from optics.loss import optics_mse, optics_cosine
from optics.observation import resize_image, observe


def performance_map(
    solver,
    delta_n_raw,
    voxel_size,
    illumination,
    volume,
    target,
    distances,
    image_shape,
    num_samples,
    batch_size,
):
    """
    Evaluate a trained phase volume over multiple projection distances.

    Parameters
    ----------
    solver : Object
        Object that owns forward propagation

    delta_n_raw : Tensor
        Optimized phase volume.

    voxel_size : float

    illumination : Object
        Illumination object

    volume : Object
        Volume object

    target : Tensor
        Target image.

    distances : iterable
        Screen distances (meters).

    image_shape : 

    num_samples :

    batch_size :

    Returns
    -------
    list(dict)
    """

    N = target.shape[0]

    results = []

    for distance in distances:

        result = solver.forward(
            delta_n_raw=delta_n_raw,
            voxel_size=voxel_size,
            illumination=illumination,
            volume=volume,
            distance_after_volume=distance,

            num_samples=num_samples,
            batch_size=batch_size,

            # Critical:
            # same 8192 samples for every distance
            resample=False,

            use_checkpoint=False,
        )
    
        combined = observe(
            detector_irradiance=result['combined'],
            output_shape=image_shape
        )

        mse = optics_mse(
            combined,
            target
        )

        cosine = optics_cosine(
            combined,
            target,
            dim=0
        )

        # -------------------------------------
        # Relative brightness
        # -------------------------------------

        peak = float(combined.max())

        average = float(combined.mean())

        total_power = float(combined.sum())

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