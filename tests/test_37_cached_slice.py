
"""
Test 37 — Cached entrance / trainable exit slice.

Checks:
1. Slice geometry and cache boundary.
2. Cached field is finite and detached.
3. Zero-delta-n cached/full equivalence.
4. Nonzero-delta-n cached/full equivalence.
5. Detector power consistency.
6. Differentiability through the cached solver.
7. Cached/full gradient equivalence.
8. Compact manufacturing model output.

This is a numerical-equivalence test, NOT a
resolution-convergence or Maxwell-accuracy test.

Run from the project root:

    python tests/test_37_cached_slice.py
"""

import math
import sys
from pathlib import Path

import torch


# =====================================================
# Project imports
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from optics.volume import Sphere
from optics.illumination import FiniteGaussianLaser
from optics.manufacturing import TypeISliceManufacturingModel
from optics.solvers.split_step import SplitStepSolver


# =====================================================
# Test utilities
# =====================================================

def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"

    print(f"{status} | {name} {detail}")

    if not condition:
        raise AssertionError(name)


def relative_error(a, b):
    numerator = torch.linalg.vector_norm(a - b)

    denominator = (
        torch.linalg.vector_norm(b)
        .clamp_min(1e-30)
    )

    return (numerator / denominator).item()


def compare(name, a, b, tolerance=1e-8):
    error = relative_error(a, b)

    print(
        f"{name}: "
        f"relative L2 error = {error:.6e}"
    )

    check(
        name,
        math.isfinite(error) and error < tolerance,
    )

    return error


def detector_power(image, width_m):
    pixels = image.shape[-1]

    pixel_area = (width_m / pixels) ** 2

    return (
        image.sum() * pixel_area
    ).item()


# =====================================================
# Main test
# =====================================================

def main():

    torch.set_default_dtype(torch.float64)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("TEST 37: CACHED SLICE PROPAGATION")
    print("=" * 60)

    print("Device:", device)

    # -------------------------------------------------
    # Coarse test geometry
    # -------------------------------------------------

    voxel_size = 25e-6

    sphere = Sphere(
        diameter=1e-3,
        voxel_size=voxel_size,
        padding_fraction=0.25,
        device=device,
    )

    nz, ny, nx = sphere.object_shape

    slice_depth = max(
        2,
        round(nz * 0.10),
    )

    exit_margin = max(
        1,
        round(nz * 0.05),
    )

    z_end = nz - exit_margin
    z_start = z_end - slice_depth

    print()
    print("Object shape:", sphere.object_shape)
    print("Grid shape:", sphere.grid_shape)
    print("Trainable slice:", z_start, z_end)
    print("Slice depth:", slice_depth)

    check(
        "Trainable slice within object",
        0 < z_start < z_end < nz,
    )

    # -------------------------------------------------
    # Illumination
    # -------------------------------------------------

    wavelength = 532e-9
    laser_power_w = 100e-6
    beam_waist_m = 0.35e-3

    peak_irradiance = (
        2.0 * laser_power_w
        / (math.pi * beam_waist_m**2)
    )

    illumination = FiniteGaussianLaser(
        wavelength_m=wavelength,
        waist_m=beam_waist_m,
        peak_irradiance_w_m2=peak_irradiance,
        device=device,
        dtype=torch.float64,
    )

    # -------------------------------------------------
    # Solver
    # -------------------------------------------------

    solver = SplitStepSolver(
        use_checkpoint=True,
        use_fresnel=True,
        geometry_mode="fractional_sphere",
        normal_mode="analytic_sphere",
        propagation_scheme="strang",
        axial_substeps=2,
    )

    distance_after_volume = 1.5
    detector_width_m = 0.020
    detector_pixels = 48

    full_forward_args = dict(
        voxel_size=voxel_size,
        illumination=illumination,
        volume=sphere,
        distance_after_volume=distance_after_volume,
        num_samples=1,
        batch_size=1,
        resample=False,
        detector_pixels=detector_pixels,
        detector_width_m=detector_width_m,
        reference_scattered=False,
    )

    # =================================================
    # Test 1: Build entrance cache
    # =================================================

    print()
    print("=" * 60)
    print("TEST 1: ENTRANCE CACHE")
    print("=" * 60)

    cached = solver.cache_entrance(
        volume=sphere,
        voxel_size=voxel_size,
        illumination=illumination,
        z_start=z_start,
        num_samples=1,
        resample=False,
    )

    cached_fields = cached["fields"]

    print("Cached field shape:", cached_fields.shape)

    check(
        "Cached field detached",
        not cached_fields.requires_grad,
    )

    check(
        "Cached field finite",
        bool(torch.isfinite(cached_fields).all()),
    )

    expected_grid_start = (
        sphere.object_slices[0].start + z_start
    )

    check(
        "Correct cache boundary",
        cached["grid_z_start"] == expected_grid_start,
    )

    # =================================================
    # Test 2: Zero delta-n equivalence
    # =================================================

    print()
    print("=" * 60)
    print("TEST 2: ZERO DELTA-N")
    print("=" * 60)

    zero_slice = torch.zeros(
        (slice_depth, ny, nx),
        device=device,
        dtype=torch.float64,
    )

    zero_full = torch.zeros(
        sphere.object_shape,
        device=device,
        dtype=torch.float64,
    )

    with torch.no_grad():

        baseline_cached = solver.forward_from_cache(
            cached=cached,
            delta_n_slice=zero_slice,
            volume=sphere,
            voxel_size=voxel_size,
            distance_after_volume=distance_after_volume,
            detector_pixels=detector_pixels,
            detector_width_m=detector_width_m,
        )["combined"]

        baseline_full = solver.forward(
            delta_n_raw=zero_full,
            **full_forward_args,
        )["combined"]

    compare(
        "Zero-delta-n cached/full image",
        baseline_cached,
        baseline_full,
        tolerance=1e-8,
    )

    # =================================================
    # Test 3: Nonzero delta-n equivalence
    # =================================================

    print()
    print("=" * 60)
    print("TEST 3: NONZERO DELTA-N")
    print("=" * 60)

    yy = torch.linspace(
        -1.0, 1.0, ny, device=device
    )

    xx = torch.linspace(
        -1.0, 1.0, nx, device=device
    )

    Y, X = torch.meshgrid(
        yy, xx, indexing="ij"
    )

    # Deterministic, spatially varying delta-n.
    pattern = (
        0.001
        * (
            0.5
            + 0.5 * torch.cos(5.0 * X + 3.0 * Y)
        )
    )

    delta_n_slice = (
        pattern.unsqueeze(0)
        .expand(slice_depth, -1, -1)
        .clone()
    )

    delta_n_slice = (
        delta_n_slice
        * sphere.object_mask[z_start:z_end]
    )

    delta_n_full = torch.zeros(
        sphere.object_shape,
        device=device,
        dtype=torch.float64,
    )

    delta_n_full[z_start:z_end] = delta_n_slice

    with torch.no_grad():

        image_cached = solver.forward_from_cache(
            cached=cached,
            delta_n_slice=delta_n_slice,
            volume=sphere,
            voxel_size=voxel_size,
            distance_after_volume=distance_after_volume,
            detector_pixels=detector_pixels,
            detector_width_m=detector_width_m,
        )["combined"]

        image_full = solver.forward(
            delta_n_raw=delta_n_full,
            **full_forward_args,
        )["combined"]

    compare(
        "Nonzero-delta-n cached/full image",
        image_cached,
        image_full,
        tolerance=1e-8,
    )

    # -------------------------------------------------
    # Detector power comparison
    # -------------------------------------------------

    cached_power = detector_power(
        image_cached,
        detector_width_m,
    )

    full_power = detector_power(
        image_full,
        detector_width_m,
    )

    print()
    print(
        f"Cached detector power: "
        f"{cached_power * 1e6:.8f} µW"
    )

    print(
        f"Full detector power: "
        f"{full_power * 1e6:.8f} µW"
    )

    power_error = (
        abs(cached_power - full_power)
        / max(abs(full_power), 1e-30)
    )

    check(
        "Detector power equivalence",
        power_error < 1e-8,
        f"(relative error={power_error:.3e})",
    )

    # =================================================
    # Test 4: Cached gradient
    # =================================================

    print()
    print("=" * 60)
    print("TEST 4: GRADIENT PROPAGATION")
    print("=" * 60)

    compact_grad = (
        delta_n_slice.clone()
        .detach()
        .requires_grad_(True)
    )

    cached_image = solver.forward_from_cache(
        cached=cached,
        delta_n_slice=compact_grad,
        volume=sphere,
        voxel_size=voxel_size,
        distance_after_volume=distance_after_volume,
        detector_pixels=detector_pixels,
        detector_width_m=detector_width_m,
    )["combined"]

    objective_cached = cached_image.square().mean()

    gradient_cached, = torch.autograd.grad(
        objective_cached,
        compact_grad,
    )

    check(
        "Cached gradient finite",
        bool(torch.isfinite(gradient_cached).all()),
    )

    check(
        "Cached gradient nonzero",
        gradient_cached.norm().item() > 0,
    )

    # =================================================
    # Test 5: Compare full solver gradient
    # =================================================

    print()
    print("=" * 60)
    print("TEST 5: FULL/CACHED GRADIENT")
    print("=" * 60)

    full_grad = torch.zeros(
        sphere.object_shape,
        device=device,
        dtype=torch.float64,
    )

    full_grad[z_start:z_end] = (
        delta_n_slice.detach()
    )

    full_grad.requires_grad_(True)

    full_image = solver.forward(
        delta_n_raw=full_grad,
        **full_forward_args,
    )["combined"]

    objective_full = full_image.square().mean()

    gradient_full, = torch.autograd.grad(
        objective_full,
        full_grad,
    )

    compare(
        "Cached/full slice gradient",
        gradient_cached,
        gradient_full[z_start:z_end],
        tolerance=1e-6,
    )

    # =================================================
    # Test 6: Manufacturing model
    # =================================================

    print()
    print("=" * 60)
    print("TEST 6: COMPACT MANUFACTURING")
    print("=" * 60)

    manufacturing = TypeISliceManufacturingModel(
        volume=sphere,
        voxel_size=voxel_size,
        z_start=z_start,
        z_end=z_end,
        max_delta_n=0.003,
        sigma_xy=16e-6,
        sigma_z=24e-6,
        initial_strength=0.01,
        initialization="random",
        initial_std=0.5,
        seed=42,
    ).to(device)

    manufactured_slice = manufacturing()

    check(
        "Compact manufacturing shape",
        tuple(manufactured_slice.shape)
        == (slice_depth, ny, nx),
    )

    check(
        "Manufacturing lower bound",
        bool((manufactured_slice >= 0).all()),
    )

    check(
        "Manufacturing upper bound",
        bool((manufactured_slice <= 0.003 + 1e-12).all()),
    )

    full_manufactured = manufacturing.full_delta_n(
        manufactured_slice
    )

    check(
        "Full manufacturing embedding",
        tuple(full_manufactured.shape)
        == tuple(sphere.object_shape),
    )

    # =================================================
    # Summary
    # =================================================

    print()
    print("=" * 60)
    print("TEST 37: ALL CHECKS PASSED")
    print("=" * 60)

    print(
        "Cached propagation matches full propagation "
        "on the coarse test grid."
    )

    print(
        "This does not establish resolution convergence "
        "or physical accuracy against Meep."
    )


if __name__ == "__main__":
    main()
