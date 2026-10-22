
"""
Test 26 v4 — Meep convergence and split-step cross-validation.

Run from repository root:

    python -m tests.test_26_maxwell_cross_validation

Optional refinement:

    python -m tests.test_26_maxwell_cross_validation --fine

Stages
------
1. Validate the Meep air reference.
2. Run the glass sphere with incremental DFT convergence checks.
3. Compare converged Meep results with both split-step methods.

If either Meep simulation fails convergence, save diagnostics and
stop before proceeding.

The transverse domain is periodic, representing an array of spheres.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from optics.volume import Sphere
from optics.solvers.split_step import (
    SplitStepSolver,
    build_refractive_index_volume,
)
from optics.solvers.maxwell import MaxwellSolver

try:
    import meep as mp
except ImportError as exc:
    raise RuntimeError(
        "Meep is required in the active Python environment"
    ) from exc


# ============================================================
# Illumination
# ============================================================

class OnePlaneWave:
    """One normal-incidence scalar plane wave."""

    irradiance = 1.0

    def __init__(self, wavelength_m):
        self.wavelength_m = float(wavelength_m)

    def sample(self, num_samples, resample=True):
        if num_samples != 1:
            raise ValueError("Exactly one sample required")

        wavelengths = torch.tensor(
            [self.wavelength_m],
            dtype=torch.float64,
        )

        zeros = torch.zeros_like(wavelengths)
        weights = torch.ones_like(wavelengths)

        return wavelengths, zeros, zeros, weights

    def generate_fields(
        self,
        volume,
        wavelengths,
        theta_x,
        theta_y,
    ):
        return torch.ones(
            (
                len(wavelengths),
                volume.grid_shape[1],
                volume.grid_shape[2],
            ),
            dtype=torch.complex128,
            device=volume.device,
        )


# ============================================================
# Convergence metrics
# ============================================================

def relative_change(previous, current):
    """Relative L2 change using the latest estimate as denominator."""

    numerator = np.linalg.norm(current - previous)
    denominator = np.linalg.norm(current)

    return float(
        numerator / max(denominator, 1e-30)
    )


def complex_field_change(previous, current):
    """Combined relative change across Ex, Ey, Hx and Hy."""

    keys = ("Ex", "Ey", "Hx", "Hy")

    numerator = np.sqrt(
        sum(
            np.linalg.norm(
                current[k] - previous[k]
            ) ** 2
            for k in keys
        )
    )

    denominator = np.sqrt(
        sum(
            np.linalg.norm(current[k]) ** 2
            for k in keys
        )
    )

    return float(
        numerator / max(denominator, 1e-30)
    )


def normalized_intensity(flux):
    """Normalize the spatial pattern by its positive mean."""

    mean = float(np.mean(flux))

    if not np.isfinite(mean) or mean <= 0:
        raise RuntimeError(
            f"Invalid mean Poynting flux: {mean}"
        )

    return flux / mean


def save_diagnostics(path, result):
    """Save the latest fields, flux and convergence history."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    arrays = {
        "flux": result["flux"],
        "history_time": np.array([
            h["time"] for h in result["history"]
        ]),
        "history_complex_change": np.array([
            h["complex_change"] for h in result["history"]
        ]),
        "history_intensity_change": np.array([
            h["intensity_change"] for h in result["history"]
        ]),
    }

    for name, field in result["fields"].items():
        arrays[name] = field

    np.savez_compressed(path, **arrays)

    print(f"  Diagnostics saved: {path}", flush=True)


# ============================================================
# Meep with incremental convergence
# ============================================================

def run_meep_converged(
    solver,
    n_volume,
    dx_m,
    wavelength_m,
    *,
    include_object,
    run_after,
    checkpoint_interval,
    max_checkpoints,
    complex_tolerance,
    intensity_tolerance,
    consecutive_passes,
):
    """
    Run Meep and monitor DFT convergence.

    Each checkpoint advances the simulation by exactly
    checkpoint_interval Meep time units.

    Returns the latest fields and convergence history even
    when convergence is not achieved.
    """

    nz, ny, nx = n_volume.shape

    if nx != ny:
        raise ValueError(
            "Square transverse grids required"
        )

    dx_um = solver._to_meep_length(dx_m)
    wavelength_um = solver._to_meep_length(wavelength_m)

    frequency = 1.0 / wavelength_um

    sx = nx * dx_um
    sy = ny * dx_um
    oz = nz * dx_um

    sz = oz + 2 * (
        solver.air_padding_um + solver.pml_um
    )

    solver._check_size(sx, sy, sz)

    source_z = (
        -oz / 2 - solver.air_padding_um / 2
    )

    monitor_z = (
        oz / 2 + solver.air_padding_um / 2
    )

    geometry = []

    if include_object:
        geometry = [
            mp.Block(
                center=mp.Vector3(),
                size=mp.Vector3(sx, sy, oz),
                material=solver._material_grid(n_volume),
            )
        ]

    k_hat, s_pol, _ = solver._polarizations(
        0.0, 0.0
    )

    sources = solver._plane_wave_sources(
        frequency=frequency,
        k_hat=k_hat,
        polarization=s_pol,
        source_z=source_z,
        source_size_x=sx,
        source_size_y=sy,
    )

    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz),
        resolution=solver.resolution_per_um,
        geometry=geometry,
        sources=sources,
        boundary_layers=[
            mp.PML(
                thickness=solver.pml_um,
                direction=mp.Z,
            )
        ],
        default_material=mp.air,
        k_point=mp.Vector3(0, 0, 0),
        force_complex_fields=True,
        dimensions=3,
    )

    monitor = sim.add_dft_fields(
        [mp.Ex, mp.Ey, mp.Hx, mp.Hy],
        frequency,
        0,
        1,
        center=mp.Vector3(0, 0, monitor_z),
        size=mp.Vector3(sx, sy, 0),
    )

    def read_fields():
        result = {}

        components = {
            "Ex": mp.Ex,
            "Ey": mp.Ey,
            "Hx": mp.Hx,
            "Hy": mp.Hy,
        }

        for name, component in components.items():
            result[name] = np.asarray(
                sim.get_dft_array(
                    monitor,
                    component,
                    0,
                )
            ).copy()

        shapes = {
            value.shape
            for value in result.values()
        }

        if (
            len(shapes) != 1
            or len(next(iter(shapes))) != 2
        ):
            raise RuntimeError(
                f"Unexpected DFT field shapes: {shapes}"
            )

        return result

    # Initial simulation after source decay.
    sim.run(
        until_after_sources=run_after
    )

    previous_fields = read_fields()
    previous_flux = solver._poynting(previous_fields)

    history = []
    passes = 0
    converged = False

    label = "GLASS" if include_object else "AIR"

    for checkpoint in range(1, max_checkpoints + 1):

        # Meep's until is an additional duration.
        sim.run(
            until=checkpoint_interval
        )

        current_fields = read_fields()
        current_flux = solver._poynting(current_fields)

        field_change = complex_field_change(
            previous_fields,
            current_fields,
        )

        # Compare both absolute flux and spatial pattern.
        flux_change = relative_change(
            previous_flux,
            current_flux,
        )

        try:
            pattern_change = relative_change(
                normalized_intensity(previous_flux),
                normalized_intensity(current_flux),
            )
        except RuntimeError:
            pattern_change = float("inf")

        # Require both flux magnitude and spatial pattern
        # to be stable, in addition to the complex fields.
        intensity_change = max(
            flux_change,
            pattern_change,
        )

        entry = {
            "checkpoint": checkpoint,
            "time": float(sim.meep_time()),
            "complex_change": field_change,
            "flux_change": flux_change,
            "pattern_change": pattern_change,
            "intensity_change": intensity_change,
        }

        history.append(entry)

        print(
            f"  {label} checkpoint {checkpoint:02d} | "
            f"t={entry['time']:.3f} | "
            f"complex={field_change:.4%} | "
            f"flux={flux_change:.4%} | "
            f"pattern={pattern_change:.4%}",
            flush=True,
        )

        valid = (
            np.isfinite(field_change)
            and np.isfinite(intensity_change)
            and np.isfinite(current_flux).all()
        )

        passed = (
            valid
            and field_change <= complex_tolerance
            and intensity_change <= intensity_tolerance
        )

        if passed:
            passes += 1
        else:
            passes = 0

        previous_fields = current_fields
        previous_flux = current_flux

        if passes >= consecutive_passes:
            converged = True
            print(
                f"  {label} convergence achieved "
                f"after {checkpoint} checkpoints",
                flush=True,
            )
            break

    return {
        "converged": converged,
        "flux": previous_flux,
        "fields": previous_fields,
        "history": history,
        "source_z": source_z,
        "monitor_z": monitor_z,
        "final_time": float(sim.meep_time()),
    }


# ============================================================
# Radial comparison
# ============================================================

def radial_profile(
    image,
    width_um,
    bin_um,
    max_radius_um,
):
    ny, nx = image.shape

    y = (
        np.arange(ny) - (ny - 1) / 2
    ) * width_um / ny

    x = (
        np.arange(nx) - (nx - 1) / 2
    ) * width_um / nx

    Y, X = np.meshgrid(
        y,
        x,
        indexing="ij",
    )

    radius = np.hypot(X, Y)

    edges = np.arange(
        0,
        max_radius_um + bin_um * 1.01,
        bin_um,
    )

    counts, _ = np.histogram(
        radius,
        bins=edges,
    )

    sums, _ = np.histogram(
        radius,
        bins=edges,
        weights=image,
    )

    good = counts > 0

    return (
        (edges[:-1][good] + edges[1:][good]) / 2,
        sums[good] / counts[good],
    )


def compare_profiles(
    split,
    meep,
    width_um,
    diameter_um,
    bin_um,
):
    rmax = min(
        0.45 * diameter_um,
        0.45 * width_um,
    )

    r1, p1 = radial_profile(
        split,
        width_um,
        bin_um,
        rmax,
    )

    r2, p2 = radial_profile(
        meep,
        width_um,
        bin_um,
        rmax,
    )

    common = np.intersect1d(
        np.round(r1, 8),
        np.round(r2, 8),
    )

    if len(common) < 3:
        raise RuntimeError(
            "Insufficient common radial bins; "
            "reduce --bin-um"
        )

    a = np.array([
        p1[np.argmin(abs(r1 - r))]
        for r in common
    ])

    b = np.array([
        p2[np.argmin(abs(r2 - r))]
        for r in common
    ])

    return {
        "radial_relative_l2": float(
            np.linalg.norm(a - b)
            / max(np.linalg.norm(b), 1e-30)
        ),
        "radial_rmse": float(
            np.sqrt(np.mean((a - b) ** 2))
        ),
        "radius_um": common.tolist(),
        "split_radial": a.tolist(),
        "meep_radial": b.tolist(),
    }


# ============================================================
# Full validation case
# ============================================================

def run_case(args, dx_um, meep_resolution):

    start = time.perf_counter()

    dx_m = dx_um * 1e-6
    wavelength_m = args.wavelength_nm * 1e-9

    sphere = Sphere(
        diameter=args.diameter_um * 1e-6,
        voxel_size=dx_m,
        padding_fraction=args.padding,
        device="cpu",
        dtype=torch.float64,
    )

    dn = torch.zeros(
        sphere.object_shape,
        dtype=torch.float64,
    )

    index = build_refractive_index_volume(
        sphere,
        dn,
    )

    n_volume = index.detach().cpu().numpy()

    nz, ny, nx = n_volume.shape

    width_um = nx * dx_um

    cell_z_um = (
        nz * dx_um
        + 2 * (
            args.air_gap_um + args.pml_um
        )
    )

    estimated_cells = int(
        (nx * dx_um)
        * (ny * dx_um)
        * cell_z_um
        * meep_resolution**3
    )

    print(
        f"\nCASE: sphere={args.diameter_um:g} um, "
        f"dx={dx_um:g} um, "
        f"grid={n_volume.shape}, "
        f"Meep={meep_resolution}/um",
        flush=True,
    )

    print(
        f"Estimated Yee cells: {estimated_cells:,}",
        flush=True,
    )

    if estimated_cells > args.max_cells:
        raise RuntimeError(
            "Meep cell budget exceeded: "
            f"{estimated_cells:,} > {args.max_cells:,}"
        )

    solver = MaxwellSolver(
        resolution_per_um=meep_resolution,
        pml_um=args.pml_um,
        air_padding_um=args.air_gap_um,
        source_bandwidth_fraction=args.bandwidth_fraction,
        run_after_sources=args.run_after,
        max_estimated_cells=args.max_cells,
        reference_cv_tolerance=args.max_air_cv,
    )

    common_kwargs = {
        "solver": solver,
        "n_volume": n_volume,
        "dx_m": dx_m,
        "wavelength_m": wavelength_m,
        "run_after": args.run_after,
        "checkpoint_interval": args.checkpoint_interval,
        "max_checkpoints": args.max_checkpoints,
        "complex_tolerance": args.max_dft_change,
        "intensity_tolerance": args.max_intensity_change,
        "consecutive_passes": args.consecutive_passes,
    }

    case_prefix = (
        f"{args.output_prefix}"
        f"_dx{dx_um:g}_meep{meep_resolution}"
    )

    # --------------------------------------------------------
    # Stage 1: Air
    # --------------------------------------------------------

    print(
        "\nSTAGE 1: Meep AIR reference",
        flush=True,
    )

    air = run_meep_converged(
        include_object=False,
        **common_kwargs,
    )

    save_diagnostics(
        case_prefix + "_air.npz",
        air,
    )

    air_mean = float(
        np.mean(air["flux"])
    )

    air_cv = float(
        np.std(air["flux"])
        / max(abs(air_mean), 1e-30)
    )

    print(
        f"  AIR mean Sz={air_mean:.8g}; "
        f"CV={air_cv:.6%}",
        flush=True,
    )

    if (
        not air["converged"]
        or not np.isfinite(air_mean)
        or air_mean <= 0
        or not np.isfinite(air_cv)
        or air_cv > args.max_air_cv
    ):
        raise RuntimeError(
            "AIR reference failed validation. "
            "Glass simulation was NOT started. "
            "Diagnostics were saved."
        )

    print(
        "  PASS: air reference",
        flush=True,
    )

    # --------------------------------------------------------
    # Stage 2: Glass sphere
    # --------------------------------------------------------

    print(
        "\nSTAGE 2: Meep GLASS sphere",
        flush=True,
    )

    glass = run_meep_converged(
        include_object=True,
        **common_kwargs,
    )

    save_diagnostics(
        case_prefix + "_glass.npz",
        glass,
    )

    if not glass["converged"]:
        print(
            "\nGlass convergence history:",
            flush=True,
        )

        for h in glass["history"]:
            print(
                f"  t={h['time']:.2f}, "
                f"complex={h['complex_change']:.4%}, "
                f"intensity={h['intensity_change']:.4%}",
                flush=True,
            )

        raise RuntimeError(
            "Glass Meep DFT did not converge within "
            "the checkpoint budget. "
            "Latest fields and convergence history "
            "were saved. Split-step was NOT started."
        )

    if glass["flux"].shape != air["flux"].shape:
        raise RuntimeError(
            "Meep air/glass monitor shapes differ"
        )

    meep_normalized = (
        glass["flux"] / air_mean
    )

    if not np.isfinite(meep_normalized).all():
        raise RuntimeError(
            "Nonfinite normalized Maxwell flux"
        )

    # --------------------------------------------------------
    # Stage 3: Split-step
    # --------------------------------------------------------

    print(
        "\nSTAGE 3: Split-step comparisons",
        flush=True,
    )

    illumination = OnePlaneWave(
        wavelength_m
    )

    detector_distance_m = (
        args.air_gap_um * 0.5e-6
    )

    split_images = {}
    comparisons = {}

    for mode in ("legacy", "symmetric"):

        print(
            f"  Running split-step: {mode}",
            flush=True,
        )

        split_solver = SplitStepSolver(
            use_checkpoint=False,
            use_fresnel=args.use_fresnel,
            splitting=mode,
        )

        with torch.no_grad():
            result = split_solver.forward(
                delta_n_raw=dn,
                voxel_size=dx_m,
                illumination=illumination,
                volume=sphere,
                distance_after_volume=detector_distance_m,
                num_samples=1,
                batch_size=1,
                resample=False,
            )

        image = (
            result["combined"]
            .detach()
            .cpu()
            .numpy()
        )

        split_images[mode] = image

        comparisons[mode] = compare_profiles(
            image,
            meep_normalized,
            width_um,
            args.diameter_um,
            args.bin_um,
        )

        print(
            f"  {mode}: radial relative L2 = "
            f"{comparisons[mode]['radial_relative_l2']:.6f}",
            flush=True,
        )

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    elapsed = time.perf_counter() - start

    summary = {
        "dx_um": dx_um,
        "meep_resolution_per_um": meep_resolution,
        "grid": list(n_volume.shape),
        "meep_monitor_shape": list(
            meep_normalized.shape
        ),
        "air_cv": air_cv,
        "air_mean_flux": air_mean,
        "air_final_time": air["final_time"],
        "glass_final_time": glass["final_time"],
        "air_history": air["history"],
        "glass_history": glass["history"],
        "comparisons": comparisons,
        "elapsed_seconds": elapsed,
    }

    np.savez_compressed(
        case_prefix + "_comparison.npz",
        meep_air=air["flux"],
        meep_glass=glass["flux"],
        meep_normalized=meep_normalized,
        split_legacy=split_images["legacy"],
        split_symmetric=split_images["symmetric"],
    )

    print(
        f"\nCASE COMPLETE: {elapsed:.1f} seconds",
        flush=True,
    )

    return summary


# ============================================================
# Command-line entry point
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--diameter-um",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--wavelength-nm",
        type=float,
        default=550.0,
    )

    parser.add_argument(
        "--padding",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--air-gap-um",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--pml-um",
        type=float,
        default=0.6,
    )

    parser.add_argument(
        "--run-after",
        type=float,
        default=20.0,
    )

    parser.add_argument(
        "--checkpoint-interval",
        type=float,
        default=10.0,
    )

    parser.add_argument(
        "--max-checkpoints",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--consecutive-passes",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--bandwidth-fraction",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--max-air-cv",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--max-dft-change",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--max-intensity-change",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--max-cells",
        type=int,
        default=5_000_000,
    )

    parser.add_argument(
        "--bin-um",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--use-fresnel",
        action="store_true",
    )

    parser.add_argument(
        "--fine",
        action="store_true",
    )

    parser.add_argument(
        "--output-prefix",
        default="test_26_maxwell_v4",
    )

    args = parser.parse_args()

    positive = (
        args.diameter_um,
        args.wavelength_nm,
        args.air_gap_um,
        args.pml_um,
        args.run_after,
        args.checkpoint_interval,
        args.bin_um,
    )

    if min(positive) <= 0:
        parser.error(
            "Geometry, timing and bin parameters "
            "must be positive"
        )

    if (
        args.max_checkpoints < 1
        or args.consecutive_passes < 1
        or args.consecutive_passes > args.max_checkpoints
    ):
        parser.error(
            "Invalid checkpoint count or "
            "consecutive-pass requirement"
        )

    for tolerance in (
        args.max_air_cv,
        args.max_dft_change,
        args.max_intensity_change,
    ):
        if not 0 < tolerance < 1:
            parser.error(
                "Tolerances must be between zero and one"
            )

    torch.set_grad_enabled(False)

    torch.set_num_threads(
        min(8, torch.get_num_threads())
    )

    print(
        "TEST 26 v4 — INCREMENTAL MEEP CONVERGENCE",
        flush=True,
    )

    print(
        "Complex-field tolerance: "
        f"{args.max_dft_change:.2%}",
        flush=True,
    )

    print(
        "Intensity tolerance: "
        f"{args.max_intensity_change:.2%}",
        flush=True,
    )

    print(
        "Checkpoint interval: "
        f"{args.checkpoint_interval:g}",
        flush=True,
    )

    print(
        "Maximum checkpoints: "
        f"{args.max_checkpoints}",
        flush=True,
    )

    print(
        "Consecutive passing checkpoints: "
        f"{args.consecutive_passes}",
        flush=True,
    )

    configs = [(0.10, 20)]

    if args.fine:
        configs.extend([
            (0.05, 20),
            (0.05, 30),
        ])

    results = []

    for dx_um, resolution in configs:

        result = run_case(
            args,
            dx_um,
            resolution,
        )

        results.append(result)

        Path(
            args.output_prefix + ".json"
        ).write_text(
            json.dumps(
                {
                    "config": vars(args),
                    "cases": results,
                },
                indent=2,
            )
        )

    print(
        "\nPASS: all requested validation cases completed",
        flush=True,
    )

    print(
        f"Results saved: {args.output_prefix}.json",
        flush=True,
    )

    print(
        "Note: temporal convergence alone does not "
        "prove spatial-resolution convergence.",
        flush=True,
    )


if __name__ == "__main__":
    main()
