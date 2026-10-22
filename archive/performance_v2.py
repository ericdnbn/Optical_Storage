"""Distance sweep using the *actual* detector coordinates from SplitStepSolver.

The caller supplies a detector width at a reference distance. The default
sweep holds angular field of view fixed, so width scales with distance.
No independent diffraction-width formula or irradiance resizing is used.
"""
import torch
from optics.loss import optics_mse, optics_cosine


def performance_map(solver, delta_n_raw, voxel_size, illumination, volume,
                    target, distances, image_shape, num_samples, batch_size,
                    detector_width_m=None, reference_distance_m=None,
                    target_power_w=None):
    if detector_width_m is None or reference_distance_m is None:
        raise ValueError('Explicit detector_width_m and reference_distance_m are required')
    if detector_width_m <= 0 or reference_distance_m <= 0:
        raise ValueError('Detector width and reference distance must be positive')
    if len(image_shape) != 2 or image_shape[0] != image_shape[1]:
        raise ValueError('Current solver requires a square detector')
    if tuple(target.shape) != tuple(image_shape):
        raise ValueError('Target and detector resolution must match')

    # Same desired image *shape* at each distance; re-express irradiance in
    # W/m² on that distance's detector area, with fixed integrated target power.
    if target_power_w is None:
        target_power_w = float(target.sum().detach()) * (detector_width_m / image_shape[0])**2
    target_shape = target.detach()
    if not torch.isfinite(target_shape).all() or target_shape.sum() <= 0:
        raise ValueError('Target must have finite, positive total irradiance')

    illumination.clear_cache()
    results = []
    for distance in distances:
        distance = float(distance)
        width = detector_width_m * distance / reference_distance_m
        pixel_area = (width / image_shape[0])**2
        distance_target = target_shape / target_shape.sum() * (target_power_w / pixel_area)
        output = solver.forward(
            delta_n_raw=delta_n_raw, voxel_size=voxel_size,
            illumination=illumination, volume=volume,
            distance_after_volume=distance, num_samples=num_samples,
            batch_size=batch_size, resample=False,
            detector_pixels=image_shape[0], detector_width_m=width,
        )
        image = output['combined']
        if tuple(image.shape) != tuple(target.shape):
            raise RuntimeError('Detector/target mismatch; no resizing is permitted')
        area = float(output['detector_pixel_area_m2'])
        results.append({
            'distance_m': distance,
            'image_width_m': float(output['detector_width_m']),
            'image_height_m': float(output['detector_width_m']),
            'output_voxel_size_m': float(output['detector_pixel_pitch_m']),
            'peak_intensity': float(image.max()),
            'average_intensity': float(image.mean()),
            'relative_total_power': float(image.sum()) * area,  # legacy field; now watts
            'detector_power_w': float(image.sum()) * area,
            'target_power_w': float(target_power_w),
            'mse': float(optics_mse(intensity=image, target=distance_target)),
            'cosine': float(optics_cosine(intensity=image, target=distance_target, dim=0)),
        })
    return results
