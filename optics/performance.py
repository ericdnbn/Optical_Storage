"""Physical observation-plane performance diagnostics for optical inverse design.

Unlike the historical performance.py, this module never infers image width
from an effective wavelength or treats the sum of irradiance samples as watts.
It uses the ObservationRegion selected for each propagation distance.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from optics.observation import (
    ObservationRegion,
    discover_observation_region,
    evaluate_observation_region,
)

def observation_power(intensity, region):
    """
    Integrate physical irradiance over the observation region.

    Irradiance: W/m²
    Pixel area: m²
    Result: W
    """
    return intensity.sum() * region.pixel_area_m2


def _compare(prediction, target):
    if target is None:
        return {"mse": None, "cosine_loss": None}
    target = torch.as_tensor(target, device=prediction.device, dtype=prediction.dtype)
    if target.shape != prediction.shape:
        raise ValueError("target must match the region's image shape; do not resize silently")
    if not bool(torch.isfinite(target).all()):
        raise ValueError("target must be finite")
    mse = (prediction - target).square().mean()
    a, b = prediction.flatten(), target.flatten()
    if float(a.norm()) == 0 or float(b.norm()) == 0:
        cosine = None
    else:
        cosine = float((1 - F.cosine_similarity(a[None], b[None])).item())
    return {"mse": float(mse.item()), "cosine_loss": cosine}


def performance_map(
    solver,
    delta_n_raw,
    voxel_size,
    illumination,
    volume,
    target=None,
    distances=(),
    image_shape=None,
    num_samples=64,
    batch_size=4,
    *,
    regions=None,
    target_factory=None,
    discovery_samples=None,
    discovery_pixels=128,
    final_pixels=256,
    strict=True,
    discovery_kwargs=None,
    reference_scattered=True,
    save_images=False,
):
    """Evaluate irradiance at multiple distances on physically defined regions.

    regions: optional mapping {distance_m: ObservationRegion} of previously
        discovered/frozen regions; preferred for reproducible comparisons.
    target_factory: optional callable (region, distance_m) -> 2D W/m² tensor.
        Prefer this when each distance has its own automatically discovered FOV.
    target: optional fixed 2D W/m² target; valid only when its shape and
        physical coordinate grid match the region at every distance. A fixed
        tensor has no embedded coordinates, so it is REJECTED when discovered
        region widths differ across distances.
    image_shape: legacy argument, must be None or square and match final_pixels.
    strict: reject a discovered region that fails preliminary checks; note
        that current ObservationRegion.converged remains False until separate
        air-padding convergence has been demonstrated.

    Returns list of dictionaries with physical widths, irradiance (W/m²),
    integrated observation power (W), and optional target-comparison metrics.
    """
    distances = [float(d) for d in distances]
    if not distances or any(d <= 0 for d in distances):
        raise ValueError("distances must contain positive propagation distances")
    if target is not None and target_factory is not None:
        raise ValueError("Use either target or target_factory, not both")
    if image_shape is not None:
        if len(image_shape) != 2 or image_shape[0] != image_shape[1]:
            raise ValueError("Only square observation regions are supported")
        final_pixels = int(image_shape[0])
    if regions is None:
        regions = {}
    discovery_kwargs = {} if discovery_kwargs is None else dict(discovery_kwargs)
    output = []
    widths = []
    # Freeze the illumination sample cache. The caller should initialize it
    # once, and the illumination implementation must support resample=False.
    for distance in distances:
        region = regions.get(distance)
        if region is None:
            region = discover_observation_region(
                solver=solver, delta_n_raw=delta_n_raw,
                voxel_size=voxel_size, illumination=illumination,
                volume=volume, distance_after_volume=distance,
                num_samples=discovery_samples or num_samples,
                batch_size=batch_size, discovery_pixels=discovery_pixels,
                final_pixels=final_pixels, strict=strict,
                **discovery_kwargs,
            )
        if not isinstance(region, ObservationRegion):
            raise TypeError("regions must contain ObservationRegion objects")
        if abs(region.distance_m - distance) > max(1e-10, distance * 1e-8):
            raise ValueError("region.distance_m does not match the requested distance")
        if strict and not region.diagnostics.get('preliminary_checks_passed', False):
            raise ValueError(f"Observation region at {distance} m failed preliminary checks")
        widths.append(region.width_m)
        with torch.no_grad():
            result = evaluate_observation_region(
                solver, region,
                delta_n_raw=delta_n_raw, voxel_size=voxel_size,
                illumination=illumination, volume=volume,
                distance_after_volume=distance,
                num_samples=num_samples, batch_size=batch_size,
                resample=False,
                reference_scattered=reference_scattered,
            )
        intensity = result['combined']
        if intensity.shape != (region.pixels, region.pixels):
            raise RuntimeError("Forward model output shape differs from region")
        current_target = target_factory(region, distance) if target_factory else target
        metrics = _compare(intensity, current_target)
        row = {
            'distance_m': distance,
            'image_width_m': region.width_m,
            'image_height_m': region.width_m,
            'output_voxel_size_m': region.pixel_pitch_m,
            'pixel_area_m2': region.pixel_area_m2,
            'peak_irradiance_w_m2': float(intensity.max().item()),
            'mean_irradiance_w_m2': float(intensity.mean().item()),
            'observation_power_w': float(observation_power(intensity, region).item()),
            'scattered_power_fraction': region.scattered_power_fraction,
            'exit_boundary_fraction': region.exit_boundary_fraction,
            'resolution_relative_error': region.resolution_relative_error,
            'preliminary_checks_passed': region.diagnostics.get('preliminary_checks_passed', False),
            'padding_convergence_tested': region.diagnostics.get('padding_convergence_tested', False),
            'region': region.as_dict(),
            **metrics,
        }
        if current_target is not None:
            t = torch.as_tensor(current_target, device=intensity.device, dtype=intensity.dtype)
            row['target_power_w'] = float(observation_power(t, region).item())
        if save_images:
            row["image"] = intensity.detach().cpu()
        output.append(row)
    if target is not None and len(widths) > 1:
        if max(widths) - min(widths) > max(widths) * 1e-8:
            raise ValueError(
                "A fixed target tensor cannot represent the same physical target "
                "across differing observation widths. Supply target_factory(region, distance)."
            )
    return output



def performance_map_finite_laser(
    solver,
    delta_n_raw,
    voxel_size,
    illumination,
    volume,
    distances,
    target_factory=None,
    *,
    num_samples=1,
    batch_size=1,
    discovery_pixels=128,
    final_pixels=256,
    power_fraction=0.99,
    margin=1.2,
    strict=True,
    save_images=False,
):
    """
    Full-field, distance-adaptive finite-beam performance diagnostics.

    Appends to the EXISTING performance.py;
    does not change performance_map().

    image_width_m is the adaptive viewing region,
    NOT a measured stripe width.

    stripe_width_x_m and stripe_width_y_m are
    intensity RMS-based widths.
    """

    import math
    import torch
    import torch.nn.functional as F

    if num_samples != 1 or batch_size != 1:
        raise ValueError(
            "FiniteGaussianLaser requires one coherent sample"
        )

    if not 0 < power_fraction < 1 or margin < 1:
        raise ValueError(
            "Require 0 < power_fraction < 1 and margin >= 1"
        )

    if discovery_pixels < 16 or final_pixels < 16:
        raise ValueError("At least 16 pixels required")

    wavelength = float(illumination.wavelength)

    rows = []

    for distance in [float(d) for d in distances]:

        if not math.isfinite(distance) or distance <= 0:
            raise ValueError(
                "All distances must be positive and finite"
            )

        # Exit-field sampling limits the alias-free search window.
        max_width = wavelength * distance / voxel_size
        search_width = 0.98 * max_width

        common = dict(
            delta_n_raw=delta_n_raw,
            voxel_size=voxel_size,
            illumination=illumination,
            volume=volume,
            distance_after_volume=distance,
            num_samples=1,
            batch_size=1,
            resample=False,
            reference_scattered=False,
        )

        # -----------------------------------------------
        # Discover observation region
        # -----------------------------------------------

        with torch.no_grad():

            scout = solver.forward(
                **common,
                detector_pixels=discovery_pixels,
                detector_width_m=search_width,
            )["combined"]

        if (
            not torch.isfinite(scout).all()
            or (scout < 0).any()
        ):
            raise ValueError(
                f"Nonphysical scout irradiance at z={distance:g}"
            )

        total = float(scout.sum())

        if total <= 0:
            raise ValueError(
                f"No light detected at z={distance:g}"
            )

        n = discovery_pixels

        k = max(
            1,
            int(math.ceil(0.08 * n))
        )

        edge_mask = torch.ones_like(
            scout,
            dtype=torch.bool,
        )

        if 2 * k < n:
            edge_mask[k:-k, k:-k] = False

        edge_fraction = (
            float(scout[edge_mask].sum()) / total
        )

        # Smallest centered square containing
        # power_fraction of the scout power.

        cumulative = scout.cumsum(0).cumsum(1)

        lo, hi = 1, n

        while lo < hi:

            side = (lo + hi) // 2

            a = (n - side) // 2
            b = a + side - 1

            enclosed = cumulative[b, b]

            if a > 0:
                enclosed = (
                    enclosed
                    - cumulative[a - 1, b]
                    - cumulative[b, a - 1]
                    + cumulative[a - 1, a - 1]
                )

            if float(enclosed) / total >= power_fraction:
                hi = side
            else:
                lo = side + 1

        width = min(
            search_width,
            max(
                search_width * 16 / n,
                search_width * lo / n * margin,
            )
        )

        # -----------------------------------------------
        # Evaluate image at discovered width
        # -----------------------------------------------

        with torch.no_grad():

            image = solver.forward(
                **common,
                detector_pixels=final_pixels,
                detector_width_m=width,
            )["combined"]

        pitch = width / final_pixels
        pixel_area = pitch**2

        yy, xx = torch.meshgrid(
            (
                torch.arange(
                    final_pixels,
                    device=image.device,
                    dtype=image.dtype,
                )
                - (final_pixels - 1) / 2
            ) * pitch,
            (
                torch.arange(
                    final_pixels,
                    device=image.device,
                    dtype=image.dtype,
                )
                - (final_pixels - 1) / 2
            ) * pitch,
            indexing="ij",
        )

        # -----------------------------------------------
        # Measure actual light distribution
        # -----------------------------------------------

        s = image.sum().clamp_min(1e-30)

        mx = (image * xx).sum() / s
        my = (image * yy).sum() / s

        sigma_x = (
            (image * (xx - mx)**2).sum() / s
        ).sqrt()

        sigma_y = (
            (image * (yy - my)**2).sum() / s
        ).sqrt()

        # -----------------------------------------------
        # Compare against reference target
        # -----------------------------------------------

        target = (
            None
            if target_factory is None
            else target_factory(
                width,
                final_pixels,
                distance,
            )
        )

        if target is not None:

            target = torch.as_tensor(
                target,
                device=image.device,
                dtype=image.dtype,
            )

            if target.shape != image.shape:
                raise ValueError(
                    "target_factory must return "
                    "the detector image shape"
                )

            mse = float(
                (image - target).square().mean()
            )

            cos = float(
                1 - F.cosine_similarity(
                    image.flatten()[None],
                    target.flatten()[None],
                ).squeeze()
            )

        else:
            mse, cos = None, None

        # -----------------------------------------------
        # Record diagnostics
        # -----------------------------------------------

        row = {
            "distance_m": distance,

            # Viewing region, NOT physical stripe width
            "image_width_m": width,

            # Actual intensity-weighted extents
            "stripe_width_x_m": float(2 * sigma_x),
            "stripe_width_y_m": float(2 * sigma_y),

            "stripe_aspect_ratio": float(
                sigma_y / sigma_x.clamp_min(1e-30)
            ),

            "search_width_m": search_width,

            "search_edge_power_fraction": edge_fraction,

            "observation_power_w": float(
                image.sum() * pixel_area
            ),

            "peak_irradiance_w_m2": float(
                image.max()
            ),

            "mse": mse,
            "cosine_loss": cos,

            "preliminary_checks_passed": (
                edge_fraction <= 0.01
            ),
        }

        if save_images:
            row["image"] = image.detach().cpu()

        if strict and edge_fraction > 0.01:
            raise ValueError(
                f"At {distance:g} m, "
                f"{edge_fraction:.2%} of scout power "
                "is in the outer 8% border; "
                "field of view may be truncated. "
                "Increase exit-grid sampling/padding "
                "before trusting widths."
            )

        rows.append(row)

    return rows
