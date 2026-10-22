"""
TEST 27 — MEEP AIR-REFERENCE DIAGNOSTICS

Purpose
-------
Investigate why Test 26 produced a highly nonuniform Meep air reference
(CV approximately 0.69) despite using a nominally uniform plane wave.

This test does NOT use:
    - Sphere
    - MaterialGrid
    - MaxwellSolver
    - SplitStepSolver

It directly constructs Meep simulations in empty space.

Experiments
-----------
A. Periodic X/Y, full-width plane-wave source
B. Periodic X/Y, reduced-width source
C. PML X/Y/Z, reduced-width source

For each experiment:
    - Measure Ex, Ey, Hx, Hy complex DFT fields
    - Compute Sz = 0.5 * Re(Ex * conj(Hy) - Ey * conj(Hx))
    - Measure spatial uniformity
    - Compare center-region and full-plane statistics
    - Check convergence across multiple simulation durations
    - Save field maps and diagnostic plots

Run
---
python -m tests.test_27_meep_reference

Optional:
python -m tests.test_27_meep_reference --quick
python -m tests.test_27_meep_reference --resolution 30

Outputs
-------
test_27_meep_reference.json
test_27_meep_reference.png
test_27_meep_reference.npz
"""

import argparse
import json
import time

import matplotlib.pyplot as plt
import meep as mp
import numpy as np


def statistics(array):
    a = np.asarray(array, dtype=float)

    mean = float(np.mean(a))
    std = float(np.std(a))

    return {
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "mean": mean,
        "std": std,
        "cv": std / max(abs(mean), 1e-30),
        "center": float(a[a.shape[0] // 2, a.shape[1] // 2]),
        "corner": float(a[0, 0]),
        "negative_fraction": float(np.mean(a < 0)),
    }


def central_region(array, fraction=0.5):
    ny, nx = array.shape

    height = max(1, int(ny * fraction))
    width = max(1, int(nx * fraction))

    y0 = (ny - height) // 2
    x0 = (nx - width) // 2

    return array[y0:y0 + height, x0:x0 + width]


def get_fields(sim, monitor):
    ex = np.asarray(sim.get_dft_array(monitor, mp.Ex, 0))
    ey = np.asarray(sim.get_dft_array(monitor, mp.Ey, 0))
    hx = np.asarray(sim.get_dft_array(monitor, mp.Hx, 0))
    hy = np.asarray(sim.get_dft_array(monitor, mp.Hy, 0))

    return {
        "Ex": ex,
        "Ey": ey,
        "Hx": hx,
        "Hy": hy,
    }


def calculate_flux(fields):
    ex = fields["Ex"]
    ey = fields["Ey"]
    hx = fields["Hx"]
    hy = fields["Hy"]

    return 0.5 * np.real(
        ex * np.conj(hy) - ey * np.conj(hx)
    )


def relative_change(current, previous):
    return float(
        np.linalg.norm(current - previous)
        / max(np.linalg.norm(current), 1e-30)
    )


def run_experiment(
    name,
    *,
    resolution,
    periodic_xy,
    source_fraction,
    checkpoints,
    wavelength_um=0.55,
    width_um=4.0,
    object_grid_length_um=4.0,
    air_gap_um=1.0,
    pml_um=0.6,
    bandwidth_fraction=0.25,
):
    print(f"\n{'=' * 72}")
    print(f"EXPERIMENT: {name}")
    print(f"{'=' * 72}")

    frequency = 1.0 / wavelength_um

    if periodic_xy:
        cell_x = width_um
        cell_y = width_um

        boundary_layers = [
            mp.PML(pml_um, direction=mp.Z)
        ]
    else:
        cell_x = width_um + 2 * pml_um
        cell_y = width_um + 2 * pml_um

        boundary_layers = [
            mp.PML(pml_um)
        ]

    cell_z = (
        object_grid_length_um
        + 2 * air_gap_um
        + 2 * pml_um
    )

    source_z = (
        -object_grid_length_um / 2
        - air_gap_um / 2
    )

    monitor_z = (
        object_grid_length_um / 2
        + air_gap_um / 2
    )

    source_width = width_um * source_fraction

    print(f"Resolution: {resolution} pixels/um")
    print(f"Cell: {cell_x:.3f} x {cell_y:.3f} x {cell_z:.3f} um")
    print(f"Source width: {source_width:.3f} um")
    print(f"Source z: {source_z:.3f} um")
    print(f"Monitor z: {monitor_z:.3f} um")
    print(f"Periodic XY: {periodic_xy}")
    print(f"Checkpoints: {checkpoints}")

    sources = [
        mp.Source(
            src=mp.GaussianSource(
                frequency=frequency,
                fwidth=bandwidth_fraction * frequency,
            ),
            component=mp.Ex,
            center=mp.Vector3(0, 0, source_z),
            size=mp.Vector3(
                cell_x,
                cell_y,
                0,
            ),
        )
    ]

    simulation = mp.Simulation(
        cell_size=mp.Vector3(
            cell_x,
            cell_y,
            cell_z,
        ),
        resolution=resolution,
        boundary_layers=boundary_layers,
        geometry=[],
        sources=sources,
        default_material=mp.air,
        dimensions=3,
        force_complex_fields=True,
    )

    monitor = simulation.add_dft_fields(
        [
            mp.Ex,
            mp.Ey,
            mp.Hx,
            mp.Hy,
        ],
        frequency,
        0,
        1,
        center=mp.Vector3(
            0,
            0,
            monitor_z,
        ),
        size=mp.Vector3(
            width_um,
            width_um,
            0,
        ),
    )

    results = []
    previous_flux = None
    previous_ex = None

    final_fields = None
    final_flux = None

    start_time = time.perf_counter()

    for checkpoint in checkpoints:
        # First run to absolute time, then subsequent calls advance
        # by the difference from the preceding checkpoint.
        #
        # Meep's `until` is an incremental duration.
        current_time = float(simulation.meep_time())
        duration = checkpoint - current_time

        if duration <= 0:
            raise RuntimeError(
                f"Invalid checkpoint {checkpoint}, "
                f"current time is {current_time}"
            )

        print(
            f"\nAdvancing from {current_time:.2f} "
            f"to {checkpoint:.2f} Meep time units...",
            flush=True,
        )

        simulation.run(until=duration)

        fields = get_fields(simulation, monitor)
        flux = calculate_flux(fields)

        ex_amplitude = np.abs(fields["Ex"])
        hy_amplitude = np.abs(fields["Hy"])

        flux_center = central_region(flux)
        ex_center = central_region(ex_amplitude)
        hy_center = central_region(hy_amplitude)

        full_stats = statistics(flux)
        center_stats = statistics(flux_center)

        ex_stats = statistics(ex_amplitude)
        hy_stats = statistics(hy_amplitude)

        flux_change = (
            None if previous_flux is None
            else relative_change(flux, previous_flux)
        )

        ex_change = (
            None if previous_ex is None
            else relative_change(fields["Ex"], previous_ex)
        )

        record = {
            "time": float(checkpoint),
            "flux_full": full_stats,
            "flux_center": center_stats,
            "ex_amplitude": ex_stats,
            "hy_amplitude": hy_stats,
            "ex_center_cv": statistics(ex_center)["cv"],
            "hy_center_cv": statistics(hy_center)["cv"],
            "flux_relative_change": flux_change,
            "ex_complex_relative_change": ex_change,
        }

        results.append(record)

        print(
            f"  Flux mean:       {full_stats['mean']:.6g}"
        )
        print(
            f"  Flux CV (full):  {full_stats['cv']:.6g}"
        )
        print(
            f"  Flux CV (center):{center_stats['cv']:.6g}"
        )
        print(
            f"  |Ex| CV (full):  {ex_stats['cv']:.6g}"
        )
        print(
            f"  |Hy| CV (full):  {hy_stats['cv']:.6g}"
        )
        print(
            f"  Negative Sz:     {full_stats['negative_fraction']:.3%}"
        )

        if flux_change is not None:
            print(
                f"  Flux DFT change: {flux_change:.6g}"
            )

        if ex_change is not None:
            print(
                f"  Ex DFT change:   {ex_change:.6g}"
            )

        previous_flux = flux.copy()
        previous_ex = fields["Ex"].copy()

        final_fields = fields
        final_flux = flux

    elapsed = time.perf_counter() - start_time

    print(f"\nExperiment runtime: {elapsed:.1f} seconds")

    return {
        "name": name,
        "periodic_xy": periodic_xy,
        "source_fraction": source_fraction,
        "resolution": resolution,
        "elapsed_seconds": elapsed,
        "checkpoints": results,
    }, final_fields, final_flux


def plot_results(experiments, output_file):
    n = len(experiments)

    fig, axes = plt.subplots(
        n,
        3,
        figsize=(14, 4 * n),
        squeeze=False,
    )

    for row, (name, fields, flux) in enumerate(experiments):
        maps = [
            (np.abs(fields["Ex"]), "|Ex|"),
            (np.abs(fields["Hy"]), "|Hy|"),
            (flux, "Sz"),
        ]

        for col, (data, title) in enumerate(maps):
            ax = axes[row, col]

            im = ax.imshow(
                data,
                origin="lower",
                cmap="viridis",
            )

            ax.set_title(f"{name}\n{title}")
            ax.set_xlabel("X pixel")
            ax.set_ylabel("Y pixel")

            fig.colorbar(im, ax=ax, shrink=0.8)

    fig.tight_layout()
    fig.savefig(output_file, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--resolution",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run only the periodic full-width source control",
    )

    parser.add_argument(
        "--output-prefix",
        default="test_27_meep_reference",
    )

    args = parser.parse_args()

    # Absolute simulation-time checkpoints.
    checkpoints = [15.0, 30.0, 50.0]

    configurations = [
        {
            "name": "A_periodic_full_source",
            "periodic_xy": True,
            "source_fraction": 1.0,
        },
        {
            "name": "B_periodic_small_source",
            "periodic_xy": True,
            "source_fraction": 0.7,
        },
        {
            "name": "C_pml_small_source",
            "periodic_xy": False,
            "source_fraction": 0.7,
        },
    ]

    if args.quick:
        configurations = configurations[:1]

    records = []
    images = []
    arrays = {}

    for config in configurations:
        record, fields, flux = run_experiment(
            **config,
            resolution=args.resolution,
            checkpoints=checkpoints,
        )

        records.append(record)
        images.append(
            (config["name"], fields, flux)
        )

        prefix = config["name"]

        arrays[f"{prefix}_Ex"] = fields["Ex"]
        arrays[f"{prefix}_Ey"] = fields["Ey"]
        arrays[f"{prefix}_Hx"] = fields["Hx"]
        arrays[f"{prefix}_Hy"] = fields["Hy"]
        arrays[f"{prefix}_Sz"] = flux

    json_path = args.output_prefix + ".json"
    npz_path = args.output_prefix + ".npz"
    png_path = args.output_prefix + ".png"

    with open(json_path, "w") as f:
        json.dump(
            {
                "resolution": args.resolution,
                "experiments": records,
            },
            f,
            indent=2,
        )

    np.savez_compressed(npz_path, **arrays)

    plot_results(images, png_path)

    print("\n" + "=" * 72)
    print("TEST 27 COMPLETE")
    print("=" * 72)

    for record in records:
        final = record["checkpoints"][-1]

        print(
            f"{record['name']}: "
            f"full CV={final['flux_full']['cv']:.5f}, "
            f"center CV={final['flux_center']['cv']:.5f}, "
            f"DFT change={final['flux_relative_change']}"
        )

    print(f"\nSaved: {json_path}")
    print(f"Saved: {npz_path}")
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()