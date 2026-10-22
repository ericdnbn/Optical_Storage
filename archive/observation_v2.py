import torch
import torch.nn.functional as F


def resize_image(image, output_shape):
    """
    Resize an intensity image to the requested resolution.

    Parameters
    ----------
    image : torch.Tensor
        2D intensity image.

    output_shape : tuple
        (height, width)

    Returns
    -------
    torch.Tensor
    """

    image = image.unsqueeze(0).unsqueeze(0)

    image = F.interpolate(
        image,
        size=output_shape,
        mode="bilinear",
        align_corners=False
    )

    return image.squeeze(0).squeeze(0)


def observe(
    detector_irradiance,
    output_shape=None,
):
    """
    Simulate an observation sensor.

    Parameters
    ----------
    detector_input : tensor
        Optical intensity incident on the detector.

    output_shape : tuple or None
        Detector resolution.

    Returns
    -------
    image : tensor
        Detector image.
    """

    image = detector_irradiance

    if output_shape is not None:

        image = resize_image(
            image,
            output_shape,
        )

    return image

# =============================================================
# Automatic observation-plane geometry (unrestricted plane waves)
# =============================================================

from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class ObservationRegion:
    """Square observation plane; coordinates are pixel-centered, in meters.

    This is a NUMERICALLY DISCOVERED finite view of an unbounded field, not a
    physical camera or aperture. Use the same width/pixels for all training
    iterations and target construction.
    """
    width_m: float
    pixels: int
    distance_m: float
    sampling_width_limit_m: float
    scattered_power_fraction: float
    edge_power_fraction: float
    exit_boundary_fraction: float
    resolution_relative_error: float
    converged: bool
    diagnostics: dict

    @property
    def pixel_pitch_m(self):
        return self.width_m / self.pixels

    @property
    def pixel_area_m2(self):
        return self.pixel_pitch_m ** 2

    @property
    def area_m2(self):
        return self.width_m ** 2

    def coordinates(self, *, device='cpu', dtype=torch.float64):
        x = (torch.arange(self.pixels, device=device, dtype=dtype)
             - (self.pixels - 1) / 2) * self.pixel_pitch_m
        return torch.meshgrid(x, x, indexing='ij')  # Y, X

    def as_dict(self):
        return asdict(self)


def _border_power_fraction(image, border_fraction=0.08):
    n = image.shape[-1]
    k = max(1, int(math.ceil(n * border_fraction)))
    border = torch.ones_like(image, dtype=torch.bool)
    if 2 * k < n:
        border[k:-k, k:-k] = False
    total = image.sum().item()
    return float(image[border].sum().item() / total) if total > 0 else 0.0


def _center_crop_power_fraction(image, width_fraction):
    """Fraction of full-grid sampled scattered power in centered square."""
    n = image.shape[-1]
    keep = max(1, min(n, int(math.floor(n * width_fraction))))
    start = (n - keep) // 2
    total = image.sum().item()
    if total <= 0:
        return 1.0
    return float(image[start:start+keep, start:start+keep].sum().item() / total)


@torch.no_grad()
def discover_observation_region(
    solver,
    delta_n_raw,
    voxel_size,
    illumination,
    volume,
    distance_after_volume,
    num_samples,
    *,
    batch_size=8,
    discovery_pixels=256,
    final_pixels=256,
    power_fraction=0.99,
    margin=1.20,
    max_edge_fraction=0.01,
    max_exit_boundary_fraction=0.01,
    max_resolution_error=0.05,
    strict=True,
    resample=True,
):
    """Discover an observation width from object-induced scattered intensity.

    No arbitrary screen width is used. The widest alias-free Fresnel period
    supported by the sampled wavelengths is used as a SEARCH domain. The
    smallest centered square enclosing `power_fraction` of sampled scattered
    power is expanded by `margin`.

    Validation: sampled scattered power near the SEARCH-domain boundary,
    exit-plane scattered field near its periodic FFT boundary, and an
    independent finer observation-grid comparison. A failed check raises
    ValueError when strict=True; never silently certify truncated results.
    converged remains False until independent transverse-padding checks pass.

    IMPORTANT: a single transverse grid cannot establish true padding
    convergence; rerun this function with a physically larger air-padded
    volume and compare. No-object / zero-scattering returns a small
    diffraction-scale view and is explicitly marked as degenerate.

    This assumes illumination.generate_fields produces centered plane waves.
    """
    from .split_step import make_transfer_function_batch, propagate, propagate_to_detector_fresnel

    if distance_after_volume <= 0:
        raise ValueError('Observation-region discovery requires positive distance')
    if not (0 < power_fraction < 1) or margin < 1:
        raise ValueError('Require 0 < power_fraction < 1 and margin >= 1')
    if discovery_pixels < 16 or final_pixels < 16:
        raise ValueError('At least 16 pixels required')

    # Reuse the EXACT illumination samples for exit and entrance fields.
    exit_result = solver.forward(
        delta_n_raw=delta_n_raw, voxel_size=voxel_size,
        illumination=illumination, volume=volume,
        distance_after_volume=distance_after_volume,
        num_samples=num_samples, batch_size=batch_size,
        resample=resample, return_exit_fields=True,
    )
    wavelengths = exit_result['wavelengths']
    tx, ty, weights = (exit_result[k] for k in ('theta_x','theta_y','weights'))
    exits = exit_result['fields']
    n = exits.shape[-1]
    z_slices = volume.grid_shape[0]
    search_width = float(wavelengths.min().item()) * distance_after_volume / voxel_size
    # Avoid exactly hitting the discrete Fourier periodic boundary.
    search_width *= 0.98
    weighted = None
    boundary_energy = 0.0
    total_exit_energy = 0.0
    # Store exit scattering only for the later resolution test.
    scatter_batches = []
    for start in range(0, num_samples, batch_size):
        end = min(start + batch_size, num_samples)
        wl = wavelengths[start:end]
        incoming = illumination.generate_fields(
            volume=volume, wavelengths=wl,
            theta_x=tx[start:end], theta_y=ty[start:end],
        )
        h = make_transfer_function_batch(wl, voxel_size, n, voxel_size)
        reference_exit = propagate(incoming, h ** z_slices)
        scatter = exits[start:end] - reference_exit
        scatter_batches.append(scatter)
        scatter_intensity = scatter.abs().square()
        k = max(1, int(math.ceil(n * 0.08)))
        mask = torch.ones_like(scatter_intensity, dtype=torch.bool)
        if 2*k < n:
            mask[:, k:-k, k:-k] = False
        w = weights[start:end]
        boundary_energy += float((scatter_intensity * mask * w[:,None,None]).sum().item())
        total_exit_energy += float((scatter_intensity * w[:,None,None]).sum().item())
        f, _ = propagate_to_detector_fresnel(
            scatter, wl, voxel_size, distance_after_volume,
            detector_pixels=discovery_pixels, detector_width_m=search_width,
        )
        part = (f.abs().square() * w[:,None,None]).sum(dim=0)
        weighted = part if weighted is None else weighted + part
    exit_edge = boundary_energy / total_exit_energy if total_exit_energy > 0 else 0.0
    edge_fraction = _border_power_fraction(weighted)
    degenerate = float(weighted.sum().item()) <= 1e-28

    if degenerate:
        # No object-induced signal: there is no unique physical 'image width'.
        # Use a diffraction-scale numerical convention and flag it.
        object_diameter = volume.object_shape[-1] * voxel_size
        width = min(search_width, max(4 * wavelengths.max().item() * distance_after_volume / object_diameter,
                                      search_width / discovery_pixels * 16))
        enclosed = 1.0
    else:
        # Find the minimal centered square containing the desired fraction.
        low, high = 1, discovery_pixels
        cumulative = weighted.cumsum(0).cumsum(1)
        total = weighted.sum().item()
        while low < high:
            mid = (low + high) // 2
            a = (discovery_pixels - mid) // 2
            b = a + mid - 1
            val = cumulative[b,b]
            if a > 0:
                val = val - cumulative[a-1,b] - cumulative[b,a-1] + cumulative[a-1,a-1]
            if float(val.item()) / total >= power_fraction:
                high = mid
            else:
                low = mid + 1
        width = min(search_width, max(search_width / discovery_pixels * 16,
                                     (low / discovery_pixels) * search_width * margin))
        enclosed = _center_crop_power_fraction(weighted, width / search_width)

    # Compare two spatial samplings of the SAME physical width.
    # Direct propagation evaluates independent physical coordinates.
    # Use a common coarsened comparison to avoid interpolation-induced shifts.
    resolution_error = 0.0
    if not degenerate:
        compare_pixels = max(32, min(128, final_pixels))
        fine_pixels = 2 * compare_pixels
        coarse_total = fine_total = None
        for start in range(0, num_samples, batch_size):
            end = min(start + batch_size, num_samples)
            scatter = scatter_batches[start // batch_size]
            wl, w = wavelengths[start:end], weights[start:end]
            coarse, _ = propagate_to_detector_fresnel(
                scatter, wl, voxel_size, distance_after_volume,
                detector_pixels=compare_pixels, detector_width_m=width)
            fine, _ = propagate_to_detector_fresnel(
                scatter, wl, voxel_size, distance_after_volume,
                detector_pixels=fine_pixels, detector_width_m=width)
            ci = (coarse.abs().square() * w[:,None,None]).sum(0)
            fi = (fine.abs().square() * w[:,None,None]).sum(0)
            coarse_total = ci if coarse_total is None else coarse_total + ci
            fine_total = fi if fine_total is None else fine_total + fi
        # area-averaged fine samples approximate the same coarse pixels.
        fine_down = F.avg_pool2d(fine_total[None,None], kernel_size=2)[0,0]
        resolution_error = float((coarse_total - fine_down).square().mean().sqrt().item() /
                                 max(float(fine_down.square().mean().sqrt().item()), 1e-30))

    # An observation width hitting the alias limit without adequate containment
    # is NOT considered converged.
    good = (edge_fraction <= max_edge_fraction and
            exit_edge <= max_exit_boundary_fraction and
            resolution_error <= max_resolution_error and
            enclosed >= power_fraction - 0.005 and
            not degenerate)
    diagnostics = {
        'power_fraction_requested': power_fraction,
        'margin': margin,
        'search_width_m': search_width,
        'search_domain_edge_fraction': edge_fraction,
        'selected_region_enclosed_fraction': enclosed,
        'exit_grid_boundary_fraction': exit_edge,
        'resolution_relative_error': resolution_error,
        'degenerate_no_scattering': degenerate,
        'preliminary_checks_passed': bool(good),
        'padding_convergence_tested': False,
        'note': 'Single-grid checks only; repeat at larger transverse air padding to validate boundary convergence.',
    }
    result = ObservationRegion(
        width_m=float(width), pixels=int(final_pixels),
        distance_m=float(distance_after_volume),
        sampling_width_limit_m=float(search_width / 0.98),
        scattered_power_fraction=float(enclosed),
        edge_power_fraction=float(edge_fraction),
        exit_boundary_fraction=float(exit_edge),
        resolution_relative_error=float(resolution_error),
        converged=False, diagnostics=diagnostics,
    )
    if strict and not good:
        raise ValueError('Preliminary observation-region checks failed: ' + str(result.as_dict()))
    return result


def evaluate_observation_region(solver, region, **forward_kwargs):
    """Evaluate the existing solver on a discovered, fixed physical plane."""
    return solver.forward(
        **forward_kwargs,
        detector_pixels=region.pixels,
        detector_width_m=region.width_m,
        reference_scattered=True,
    )


# =============================================================
# Legacy detector.py compatibility: finite-aperture Fraunhofer
# =============================================================
# These functions are retained for independent far-field checks and
# existing notebooks. They are NOT the reference-plus-scattered-field
# prediction for unrestricted plane-wave illumination.




def far_field(
    exit_field,
    wavelength,
    distance,
    input_pitch,
    output_shape,
    detector_width,
    detector_height,
):
    """
    Fraunhofer propagation onto a detector with fixed physical
    coordinates.

    exit_field: (..., Ny, Nx), complex
    wavelength: scalar vacuum wavelength in meters
    distance: propagation distance in meters
    input_pitch: exit-plane sampling pitch in meters
    output_shape: (height, width)
    detector_width, detector_height: meters

    Returns irradiance in W/m^2, assuming |exit_field|^2
    represents incident irradiance in W/m^2.

    The constant global propagation phase is omitted because
    it does not affect intensity.
    """
    if distance <= 0 or input_pitch <= 0:
        raise ValueError("distance and input_pitch must be positive")
    if detector_width <= 0 or detector_height <= 0:
        raise ValueError("Detector dimensions must be positive")

    wavelength = torch.as_tensor(
        wavelength,
        dtype=exit_field.real.dtype,
        device=exit_field.device,
    )

    if wavelength.numel() != 1 or bool((wavelength <= 0).item()):
        raise ValueError("wavelength must be a positive scalar")

    ny, nx = exit_field.shape[-2:]
    height, width = output_shape

    if height <= 0 or width <= 0:
        raise ValueError("Invalid detector resolution")

    device = exit_field.device
    dtype = exit_field.real.dtype

    x = (
        torch.arange(nx, device=device, dtype=dtype)
        - (nx - 1) / 2
    ) * input_pitch

    y = (
        torch.arange(ny, device=device, dtype=dtype)
        - (ny - 1) / 2
    ) * input_pitch

    X = (
        torch.arange(width, device=device, dtype=dtype)
        - (width - 1) / 2
    ) * (detector_width / width)

    Y = (
        torch.arange(height, device=device, dtype=dtype)
        - (height - 1) / 2
    ) * (detector_height / height)

    phase_x = (
        -2j * math.pi
        * X[:, None] * x[None, :]
        / (wavelength * distance)
    )

    phase_y = (
        -2j * math.pi
        * Y[:, None] * y[None, :]
        / (wavelength * distance)
    )

    kernel_x = torch.exp(phase_x)
    kernel_y = torch.exp(phase_y)

    # Separable Fourier integral evaluated directly on the
    # physical detector grid. No periodic output wraparound.
    spectrum = torch.matmul(
        torch.matmul(kernel_y, exit_field),
        kernel_x.transpose(-2, -1),
    )

    amplitude = (
        spectrum
        * input_pitch**2
        / (wavelength * distance)
    )

    return amplitude.abs().square()


def detector_power(
    irradiance,
    detector_width,
    detector_height,
):
    """Integrated optical power captured by the detector."""
    height, width = irradiance.shape[-2:]

    pixel_area = (
        detector_width * detector_height
        / (height * width)
    )

    return irradiance.sum(dim=(-2, -1)) * pixel_area


def observation_power(irradiance, region):
    """Integrate a sampled irradiance image over an ObservationRegion (W)."""
    if irradiance.shape[-2:] != (region.pixels, region.pixels):
        raise ValueError("irradiance shape must match the observation region")
    return detector_power(irradiance, region.width_m, region.width_m)
