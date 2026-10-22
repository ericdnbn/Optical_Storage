
"""
TEST 24: VOXEL-RESOLUTION CONVERGENCE

Run:
    python -m tests.test_24_voxel_convergence

Uses the existing split_step propagation functions.
No changes to production code.

Tests:
    8 um
    4 um
    2 um

A zero-delta-n glass sphere is illuminated by a
normally incident, monochromatic plane wave.

The focal position is found from an axial intensity
scan, NOT phase unwrapping.

Fresnel operations are deliberately disabled to
isolate propagation accuracy.
"""

import gc
import math
import time

import torch

from optics.volume import Sphere
from optics.solvers import split_step as ss


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = "cpu"
DTYPE = torch.float64
COMPLEX_DTYPE = torch.complex128

DIAMETER = 500e-6
WAVELENGTH = 550e-9

VOXEL_SIZES = [
    8e-6,
    4e-6,
    2e-6,
]

# Air padding around the sphere.
# More padding reduces, but does not eliminate,
# FFT periodic-boundary artifacts.
PADDING_FRACTION = 0.25

# Distances measured from the rear sphere surface.
SCAN_START = 20e-6
SCAN_END = 400e-6
SCAN_POINTS = 77

# Use a small central region for focal intensity,
# rather than relying on one pixel.
CENTER_RADIUS_PIXELS = 1

# Keep the test from allocating autograd graphs.
torch.set_grad_enabled(False)


# ============================================================
# HELPERS
# ============================================================

def make_wavelength():
    return torch.tensor(
        [WAVELENGTH],
        device=DEVICE,
        dtype=DTYPE,
    )


def central_intensity(field, radius_pixels=1):
    """
    Mean irradiance over the central pixel neighborhood.
    field shape: [1, Ny, Nx]
    """
    intensity = field.abs().square()[0]

    ny, nx = intensity.shape

    cy = ny // 2
    cx = nx // 2

    r = radius_pixels

    return intensity[
        cy-r:cy+r+1,
        cx-r:cx+r+1,
    ].mean().item()


def field_power(field, pitch):
    return (
        field.abs().square().sum().item()
        * pitch**2
    )


def propagate_to_distance(
    field,
    wavelengths,
    pitch,
    distance,
):
    H = ss.make_transfer_function_batch(
        wavelengths=wavelengths,
        voxel_size=pitch,
        N=field.shape[-1],
        z=distance,
        refractive_index=1.0,
    )

    return ss.propagate(field, H)


def sphere_exit_field(sphere, pitch):
    """
    Reproduce the phase-screen + air-propagation
    portion of propagate_batch_through_volume().

    Entry/exit Fresnel operations are excluded.
    """
    delta_n = torch.zeros(
        sphere.object_shape,
        device=DEVICE,
        dtype=DTYPE,
    )

    n_volume = ss.build_refractive_index_volume(
        volume=sphere,
        delta_n_raw=delta_n,
        background_index=1.0,
    )

    wavelengths = make_wavelength()

    _, ny, nx = n_volume.shape

    field = torch.ones(
        (1, ny, nx),
        dtype=COMPLEX_DTYPE,
        device=DEVICE,
    )

    incident_power = field_power(field, pitch)

    H_step = ss.make_transfer_function_batch(
        wavelengths=wavelengths,
        voxel_size=pitch,
        N=nx,
        z=pitch,
        refractive_index=1.0,
    )

    for layer in range(n_volume.shape[0]):

        phase = ss.phase_delay_from_index_map_batch(
            n_layer=n_volume[layer],
            wavelengths=wavelengths,
            voxel_size=pitch,
            background_index=1.0,
        )

        field = field * torch.exp(1j * phase)

        field = ss.propagate(
            field,
            H_step,
        )

    exit_power = field_power(field, pitch)

    # The solver ends at the final computational layer,
    # which includes air padding after the sphere.
    mask = ss.embed_mask_in_grid(sphere).bool()

    occupied_layers = torch.where(
        mask.any(dim=(1, 2))
    )[0]

    last_occupied = int(occupied_layers[-1].item())

    # Approximate propagation distance between the
    # rear occupied voxel and the solver output plane.
    rear_padding_distance = (
        (n_volume.shape[0] - 1 - last_occupied)
        * pitch
    )

    return (
        field,
        wavelengths,
        incident_power,
        exit_power,
        rear_padding_distance,
    )


def scan_focus(field, wavelengths, pitch, rear_padding):
    """
    Scan physical distances beyond the sphere's rear
    surface, compensating for the solver's air padding.
    """
    physical_distances = torch.linspace(
        SCAN_START,
        SCAN_END,
        SCAN_POINTS,
        dtype=DTYPE,
    )

    intensities = []

    for physical_distance in physical_distances:

        propagation_distance = (
            physical_distance.item()
            - rear_padding
        )

        # Negative distances are valid angular-spectrum
        # backpropagation mathematically, but could
        # amplify evanescent components. Avoid them here.
        if propagation_distance < 0:
            intensities.append(float("nan"))
            continue

        propagated = propagate_to_distance(
            field,
            wavelengths,
            pitch,
            propagation_distance,
        )

        intensity = central_intensity(
            propagated,
            CENTER_RADIUS_PIXELS,
        )

        intensities.append(intensity)

    valid = [
        (i, value)
        for i, value in enumerate(intensities)
        if math.isfinite(value)
    ]

    if not valid:
        raise RuntimeError(
            "No valid focal scan positions. "
            "Increase SCAN_START or reduce padding."
        )

    best_index, best_intensity = max(
        valid,
        key=lambda pair: pair[1],
    )

    return {
        "distances": physical_distances,
        "intensities": intensities,
        "best_distance": physical_distances[
            best_index
        ].item(),
        "best_intensity": best_intensity,
        "best_index": best_index,
    }


# ============================================================
# ONE RESOLUTION
# ============================================================

def run_resolution(pitch):

    start_time = time.perf_counter()

    print("\n" + "=" * 70)
    print(f"VOXEL PITCH: {pitch * 1e6:.3f} um")
    print("=" * 70, flush=True)

    sphere = Sphere(
        diameter=DIAMETER,
        voxel_size=pitch,
        padding_fraction=PADDING_FRACTION,
        device=DEVICE,
        dtype=DTYPE,
    )

    nz, ny, nx = sphere.grid_shape

    print(f"Grid: {nz} x {ny} x {nx}")
    print(f"Total voxels: {nz * ny * nx:,}", flush=True)

    n_glass = float(sphere.base_index)

    # Paraxial ball-lens prediction.
    expected_efl = (
        n_glass * DIAMETER
        / (4.0 * (n_glass - 1.0))
    )

    expected_bfl = (
        expected_efl - DIAMETER / 2
    )

    print(
        f"Expected back focal length: "
        f"{expected_bfl * 1e6:.3f} um"
    )

    (
        exit_field,
        wavelengths,
        incident_power,
        exit_power,
        rear_padding,
    ) = sphere_exit_field(
        sphere,
        pitch,
    )

    print(
        f"Incident grid power: {incident_power:.9e} W"
    )
    print(
        f"Exit grid power:     {exit_power:.9e} W"
    )
    print(
        f"Power ratio:         "
        f"{exit_power / incident_power:.6f}"
    )
    print(
        f"Rear air padding:    "
        f"{rear_padding * 1e6:.3f} um"
    )

    print("Scanning axial focus...", flush=True)

    scan = scan_focus(
        exit_field,
        wavelengths,
        pitch,
        rear_padding,
    )

    best_distance = scan["best_distance"]
    best_intensity = scan["best_intensity"]

    # Incident plane wave has unit irradiance.
    peak_gain = best_intensity

    absolute_error = abs(
        best_distance - expected_bfl
    )

    relative_error = (
        absolute_error / expected_bfl
    )

    elapsed = time.perf_counter() - start_time

    print("\nFOCAL RESULT")
    print("-" * 70)

    print(
        f"Predicted focal distance: "
        f"{best_distance * 1e6:.3f} um"
    )
    print(
        f"Analytical BFL:          "
        f"{expected_bfl * 1e6:.3f} um"
    )
    print(
        f"Absolute focal error:    "
        f"{absolute_error * 1e6:.3f} um"
    )
    print(
        f"Relative focal error:    "
        f"{relative_error * 100:.2f}%"
    )
    print(
        f"Peak center irradiance:  "
        f"{best_intensity:.6f} W/m^2"
    )
    print(
        f"Peak irradiance gain:    "
        f"{peak_gain:.3f}x"
    )
    print(
        f"Runtime:                 "
        f"{elapsed:.2f} s"
    )

    if scan["best_index"] in (
        0,
        SCAN_POINTS - 1,
    ):
        print(
            "WARNING: Focus maximum occurs at the "
            "edge of the scanned range."
        )

    result = {
        "pitch_um": pitch * 1e6,
        "grid": nx,
        "focal_um": best_distance * 1e6,
        "expected_um": expected_bfl * 1e6,
        "error_pct": relative_error * 100,
        "gain": peak_gain,
        "runtime_s": elapsed,
        "scan": scan,
    }

    del sphere, exit_field
    gc.collect()

    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nTEST 24: VOXEL-RESOLUTION CONVERGENCE")
    print("=" * 70)

    print(
        f"Sphere diameter: {DIAMETER * 1e6:.1f} um"
    )
    print(
        f"Wavelength: {WAVELENGTH * 1e9:.1f} nm"
    )
    print(f"Device: {DEVICE}")
    print("Fresnel interfaces: disabled")
    print(
        f"Axial scan: "
        f"{SCAN_START * 1e6:.0f} to "
        f"{SCAN_END * 1e6:.0f} um"
    )

    results = []

    for pitch in VOXEL_SIZES:
        results.append(
            run_resolution(pitch)
        )

    print("\n" + "=" * 70)
    print("CONVERGENCE SUMMARY")
    print("=" * 70)

    print(
        f"{'Pitch':>8} "
        f"{'Grid':>8} "
        f"{'Focus um':>12} "
        f"{'Error %':>10} "
        f"{'Gain':>10} "
        f"{'Time s':>10}"
    )

    for result in results:
        print(
            f"{result['pitch_um']:8.2f} "
            f"{result['grid']:8d} "
            f"{result['focal_um']:12.3f} "
            f"{result['error_pct']:10.2f} "
            f"{result['gain']:10.3f} "
            f"{result['runtime_s']:10.2f}"
        )

    print("\nCONVERGENCE TREND")
    print("-" * 70)

    errors = [
        result["error_pct"]
        for result in results
    ]

    for i in range(1, len(errors)):
        previous = errors[i - 1]
        current = errors[i]

        print(
            f"{results[i-1]['pitch_um']:.1f} -> "
            f"{results[i]['pitch_um']:.1f} um: "
            f"error {previous:.2f}% -> "
            f"{current:.2f}%"
        )

    if errors[-1] < errors[0]:
        print(
            "\nOBSERVATION: Focal-position error "
            "decreases at finer resolution."
        )
    elif errors[-1] > errors[0]:
        print(
            "\nOBSERVATION: Focal-position error "
            "increases at finer resolution."
        )
    else:
        print(
            "\nOBSERVATION: No net change in "
            "focal-position error."
        )

    print(
        "\nNOTE: A decreasing error alone does not "
        "establish convergence. Check whether the "
        "focal position stabilizes at fine resolution."
    )

    print("\nTEST 24 COMPLETED")


if __name__ == "__main__":
    main()
