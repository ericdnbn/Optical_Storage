
#!/usr/bin/env python3
"""
Test 36 — 2D Meep vs forward-only scalar split-step interface benchmark.

Units:
    Length: micrometers
    Vacuum wavelength: 0.532 µm
    Meep speed of light: c = 1

Polarization:
    2D out-of-plane Ez (TE/s polarization).

Cases:
    1. Vacuum reference
    2. Planar air/glass interface
    3. Curved glass disk

Outputs:
    metrics.json
    comparison.png
    profiles.npz

Requires:
    meep
    numpy
    matplotlib

Example:
    python test_36_meep_interface_benchmark.py \
        --resolution 24 \
        --output test36_results

Increase resolution to 36 or 48 for a Meep-grid convergence check.

This is a 2D benchmark, not a full simulation of the
1 mm 3D sphere.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


# ============================================================
# Parameters
# ============================================================

def parameters(args):

    return dict(
        wavelength_um=args.wavelength,
        n_glass=args.index,
        cell_x_um=args.cell_x,
        cell_y_um=args.cell_y,
        pml_um=args.pml,
        source_x_um=args.source_x,
        monitor_x_um=args.monitor_x,
        waist_um=args.waist,
        disk_radius_um=args.disk_radius,
        resolution_px_per_um=args.resolution,
        until_meep=args.until,
    )


# ============================================================
# Analytical Fresnel Transmission
# ============================================================

def fresnel_te_power(n1, n2, cos_i):
    """
    Power transmission coefficient for s/TE polarization
    between two lossless dielectric media.
    """

    cos_i = np.asarray(cos_i, dtype=float)

    sin_t_sq = (
        (n1 / n2)**2
        * np.maximum(0.0, 1.0 - cos_i**2)
    )

    cos_t = np.sqrt(
        np.maximum(0.0, 1.0 - sin_t_sq)
    )

    denominator = n1 * cos_i + n2 * cos_t

    t_e = np.divide(
        2 * n1 * cos_i,
        denominator,
        out=np.zeros_like(cos_i),
        where=denominator > 0,
    )

    t_power = (
        np.divide(
            n2 * cos_t,
            n1 * cos_i,
            out=np.zeros_like(cos_i),
            where=n1 * cos_i > 1e-12,
        )
        * t_e**2
    )

    return np.where(
        sin_t_sq <= 1,
        t_power,
        0.0,
    )


# ============================================================
# Meep Simulation
# ============================================================

def meep_run(args, geometry_name):
    """
    Run a 2D Meep simulation.

    Returns:
        y coordinates
        complex Ez field at monitor
        forward Poynting flux
    """

    try:
        import meep as mp

    except ImportError as exc:

        raise RuntimeError(
            "Meep is not installed in this Python environment. "
            "Install its Python bindings in a compatible "
            "environment and rerun."
        ) from exc

    n = args.index

    glass = mp.Medium(index=n)

    # --------------------------------------------------------
    # Geometry
    # --------------------------------------------------------

    if geometry_name == "vacuum":

        geometry = []

    elif geometry_name == "planar":

        # x >= 0 is glass, including positive-x PML.

        geometry = [
            mp.Block(
                center=mp.Vector3(
                    args.cell_x / 4,
                    0,
                ),
                size=mp.Vector3(
                    args.cell_x / 2,
                    mp.inf,
                    mp.inf,
                ),
                material=glass,
            )
        ]

    elif geometry_name == "disk":

        geometry = [
            mp.Cylinder(
                radius=args.disk_radius,
                center=mp.Vector3(0, 0),
                material=glass,
            )
        ]

    else:

        raise ValueError(geometry_name)

    # --------------------------------------------------------
    # Source
    # --------------------------------------------------------

    frequency = 1 / args.wavelength

    span = (
        args.cell_y
        - 2 * args.pml
        - 0.15
    )

    if span <= 0:

        raise ValueError(
            "Monitor span is nonpositive; increase cell_y."
        )

    src = mp.Source(
        src=mp.ContinuousSource(
            frequency=frequency,
            width=0.18 * frequency,
        ),
        component=mp.Ez,
        center=mp.Vector3(
            args.source_x,
            0,
        ),
        size=mp.Vector3(
            0,
            span,
            0,
        ),
        amp_func=lambda p: np.exp(
            -(p.y / args.waist)**2
        ),
    )

    # --------------------------------------------------------
    # Simulation
    # --------------------------------------------------------

    sim = mp.Simulation(
        cell_size=mp.Vector3(
            args.cell_x,
            args.cell_y,
            0,
        ),
        boundary_layers=[
            mp.PML(args.pml)
        ],
        geometry=geometry,
        sources=[src],
        resolution=args.resolution,
        dimensions=2,
        eps_averaging=True,
        force_complex_fields=True,
    )

    # --------------------------------------------------------
    # Flux monitor
    # --------------------------------------------------------

    region = mp.FluxRegion(
        center=mp.Vector3(
            args.monitor_x,
            0,
        ),
        size=mp.Vector3(
            0,
            span,
            0,
        ),
        direction=mp.X,
    )

    flux_obj = sim.add_flux(
        frequency,
        0,
        1,
        region,
    )

    # --------------------------------------------------------
    # Complex field monitor
    # --------------------------------------------------------

    dft_obj = sim.add_dft_fields(
        [mp.Ez],
        frequency,
        0,
        1,
        center=mp.Vector3(
            args.monitor_x,
            0,
        ),
        size=mp.Vector3(
            0,
            span,
            0,
        ),
    )

    # --------------------------------------------------------
    # Run
    # --------------------------------------------------------

    sim.run(
        until=args.until
    )

    flux = float(
        mp.get_fluxes(flux_obj)[0]
    )

    field = np.asarray(
        sim.get_dft_array(
            dft_obj,
            mp.Ez,
            0,
        )
    ).squeeze()

    field = field.reshape(-1)

    y = np.linspace(
        -span / 2,
        span / 2,
        len(field),
    )

    sim.reset_meep()

    return y, field, flux


# ============================================================
# Forward-Only Split-Step Simulation
# ============================================================

def split_step_run(
    args,
    geometry_name,
    y_out,
):
    """
    Independent forward-only 2D scalar angular-spectrum
    propagation benchmark.

    x is propagation.
    y is transverse.

    Uses:
        - Air-reference propagation
        - Refractive-index phase screens
        - Symmetric Strang splitting
        - Fractional axial geometry
        - Approximate TE Fresnel amplitude factors

    This reproduces the conceptual assumptions of our
    PyTorch solver, not its complete 3D implementation.
    """

    dx = 1 / args.resolution

    nx = int(
        round(args.cell_x / dx)
    )

    ny = int(
        round(args.cell_y / dx)
    )

    x = (
        np.arange(nx)
        + 0.5
        - nx / 2
    ) * dx

    y = (
        np.arange(ny)
        + 0.5
        - ny / 2
    ) * dx

    if args.source_x >= args.monitor_x:

        raise ValueError(
            "source_x must precede monitor_x"
        )

    src_idx = int(
        np.argmin(
            abs(x - args.source_x)
        )
    )

    mon_idx = int(
        np.argmin(
            abs(x - args.monitor_x)
        )
    )

    if src_idx >= mon_idx:

        raise ValueError(
            "No propagation cells between source and monitor"
        )

    # --------------------------------------------------------
    # Incident Gaussian field
    # --------------------------------------------------------

    field = np.exp(
        -(y / args.waist)**2
    ).astype(np.complex128)

    # --------------------------------------------------------
    # Angular-spectrum transfer function
    # --------------------------------------------------------

    ky = (
        2
        * np.pi
        * np.fft.fftfreq(
            ny,
            d=dx,
        )
    )

    k0 = (
        2
        * np.pi
        / args.wavelength
    )

    kz = np.sqrt(
        (
            k0**2 - ky**2
        ).astype(np.complex128)
    )

    # Evanescent frequencies decay in +x.

    H_half = np.exp(
        1j * kz * dx / 2
    )

    # --------------------------------------------------------
    # Approximate transverse absorbing boundary
    # --------------------------------------------------------

    edge = (
        args.cell_y / 2
        - args.pml
    )

    distance_outside = np.maximum(
        abs(y) - edge,
        0,
    )

    damping = np.exp(
        -3.0
        * (
            distance_outside
            / max(args.pml, dx)
        )**2
    )

    # --------------------------------------------------------
    # Fractional geometry
    # --------------------------------------------------------

    def material_fraction(x_center):

        if geometry_name == "vacuum":

            return np.zeros_like(y)

        if geometry_name == "planar":

            return np.full_like(
                y,
                np.clip(
                    (x_center + dx / 2) / dx,
                    0,
                    1,
                ),
            )

        if geometry_name == "disk":

            chord = np.sqrt(
                np.maximum(
                    args.disk_radius**2 - y**2,
                    0,
                )
            )

            left = np.maximum(
                x_center - dx / 2,
                -chord,
            )

            right = np.minimum(
                x_center + dx / 2,
                chord,
            )

            return np.clip(
                (right - left) / dx,
                0,
                1,
            )

        raise ValueError(geometry_name)

    # --------------------------------------------------------
    # Approximate interface transmission
    # --------------------------------------------------------

    def boundary_T(x_center, is_entry):

        if geometry_name == "vacuum":

            return np.ones_like(y)

        if geometry_name == "planar":

            crossed = (
                abs(x_center) <= dx / 2
            )

            if is_entry and crossed:

                return np.full_like(
                    y,
                    fresnel_te_power(
                        1,
                        args.index,
                        1.0,
                    ),
                )

            return np.ones_like(y)

        if geometry_name == "disk":

            chord = np.sqrt(
                np.maximum(
                    args.disk_radius**2 - y**2,
                    0,
                )
            )

            # --------------------------------------------
            # Entry interface
            # --------------------------------------------

            if is_entry:

                crossed = (
                    (x_center - dx / 2 <= -chord)
                    & (x_center + dx / 2 > -chord)
                    & (chord > 0)
                )

                cos_i = (
                    chord / args.disk_radius
                )

                return np.where(
                    crossed,
                    fresnel_te_power(
                        1,
                        args.index,
                        cos_i,
                    ),
                    1.0,
                )

            # --------------------------------------------
            # Exit interface
            # --------------------------------------------

            crossed = (
                (x_center - dx / 2 <= chord)
                & (x_center + dx / 2 > chord)
                & (chord > 0)
            )

            # Approximate forward direction at exit.
            # The true local ray direction can differ.

            cos_i = (
                chord / args.disk_radius
            )

            return np.where(
                crossed,
                fresnel_te_power(
                    args.index,
                    1,
                    cos_i,
                ),
                1.0,
            )

        raise ValueError(geometry_name)

    # --------------------------------------------------------
    # Propagate source to monitor
    # --------------------------------------------------------

    for i in range(
        src_idx + 1,
        mon_idx + 1,
    ):

        frac = material_fraction(
            x[i]
        )

        # Entry transmission

        field *= np.sqrt(
            boundary_T(
                x[i],
                True,
            )
        )

        # First half-step

        field = np.fft.ifft(
            np.fft.fft(field)
            * H_half
        )

        # Index phase modulation

        field *= np.exp(
            1j
            * k0
            * (args.index - 1)
            * frac
            * dx
        )

        # Second half-step

        field = np.fft.ifft(
            np.fft.fft(field)
            * H_half
        )

        # Exit transmission

        field *= np.sqrt(
            boundary_T(
                x[i],
                False,
            )
        )

        # Approximate absorbing boundary

        field *= damping

    # --------------------------------------------------------
    # Interpolate onto Meep monitor coordinates
    # --------------------------------------------------------

    re = np.interp(
        y_out,
        y,
        field.real,
        left=0,
        right=0,
    )

    im = np.interp(
        y_out,
        y,
        field.imag,
        left=0,
        right=0,
    )

    return re + 1j * im


# ============================================================
# Comparison Metrics
# ============================================================

def metrics(
    y,
    meep_ref,
    meep_field,
    meep_ref_flux,
    meep_flux,
    split_ref,
    split_field,
    split_ref_power,
    split_power,
    output_index,
):
    """
    Compare normalized complex fields and irradiance
    profiles after removing arbitrary global phase.
    """

    m_ref_power = np.trapezoid(
        abs(meep_ref)**2,
        y,
    )

    s_ref_power = np.trapezoid(
        abs(split_ref)**2,
        y,
    )

    # Normalize each model to its vacuum reference.

    m_amp = (
        np.sqrt(output_index)
        * meep_field
        / np.sqrt(m_ref_power)
    )

    s_amp = (
        split_field
        / np.sqrt(s_ref_power)
    )

    # --------------------------------------------------------
    # Align global phase
    # --------------------------------------------------------

    overlap = np.vdot(
        s_amp,
        m_amp,
    )

    phase = np.angle(
        overlap
    )

    s_aligned = (
        s_amp
        * np.exp(1j * phase)
    )

    # --------------------------------------------------------
    # Complex-field error
    # --------------------------------------------------------

    denom = np.linalg.norm(
        m_amp
    )

    complex_error = float(
        np.linalg.norm(
            s_aligned - m_amp
        ) / denom
    )

    # --------------------------------------------------------
    # Irradiance-profile error
    # --------------------------------------------------------

    meep_i = abs(m_amp)**2

    split_i = abs(s_aligned)**2

    intensity_error = float(
        np.linalg.norm(
            split_i - meep_i
        )
        / np.linalg.norm(meep_i)
    )

    return {
        "meep_flux_transmission_vs_vacuum": float(
            meep_flux / meep_ref_flux
        ),
        "split_power_transmission_vs_vacuum": float(
            split_power / split_ref_power
        ),
        "relative_complex_field_error_after_global_phase_alignment": (
            complex_error
        ),
        "relative_irradiance_profile_error": (
            intensity_error
        ),
        "meep_flux": float(
            meep_flux
        ),
        "meep_vacuum_flux": float(
            meep_ref_flux
        ),
        "split_relative_power": float(
            split_power / split_ref_power
        ),
    }, m_amp, s_aligned


# ============================================================
# Main Benchmark
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--output",
        default="test36_results",
    )

    parser.add_argument(
        "--resolution",
        type=int,
        default=24,
        help="Meep pixels per micrometer",
    )

    parser.add_argument(
        "--until",
        type=float,
        default=100.0,
        help="Meep simulation time in um/c",
    )

    parser.add_argument(
        "--wavelength",
        type=float,
        default=0.532,
    )

    parser.add_argument(
        "--index",
        type=float,
        default=1.458,
    )

    parser.add_argument(
        "--cell-x",
        type=float,
        default=9.0,
    )

    parser.add_argument(
        "--cell-y",
        type=float,
        default=8.0,
    )

    parser.add_argument(
        "--pml",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--source-x",
        type=float,
        default=-3.0,
    )

    parser.add_argument(
        "--monitor-x",
        type=float,
        default=2.8,
    )

    parser.add_argument(
        "--waist",
        type=float,
        default=0.9,
    )

    parser.add_argument(
        "--disk-radius",
        type=float,
        default=1.5,
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Validate geometry
    # --------------------------------------------------------

    if (
        args.source_x
        <= -args.cell_x / 2 + args.pml
    ):

        parser.error(
            "source must be outside the negative-x PML"
        )

    if (
        args.monitor_x
        >= args.cell_x / 2 - args.pml
    ):

        parser.error(
            "monitor must be outside the positive-x PML"
        )

    if (
        args.disk_radius
        >= min(
            args.cell_y / 2 - args.pml,
            args.monitor_x,
        )
    ):

        parser.error(
            "disk must fit between transverse PML and monitor"
        )

    # ============================================================
    # Output Directory
    # ============================================================

    # test36.py lives in OpticalStorage/tests/
    project_root = Path(__file__).resolve().parent.parent

    # Results always go into OpticalStorage/results/
    results_root = project_root / "results"

    output = results_root / args.output

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Results directory: {output}")

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    # --------------------------------------------------------
    # Vacuum reference
    # --------------------------------------------------------

    print(
        "Test 36: vacuum reference, "
        "planar interface, 2D curved disk",
        flush=True,
    )

    y_ref, m_ref, flux_ref = meep_run(
        args,
        "vacuum",
    )

    s_ref = split_step_run(
        args,
        "vacuum",
        y_ref,
    )

    s_ref_power = float(
        np.trapezoid(
            abs(s_ref)**2,
            y_ref,
        )
    )

    if flux_ref <= 0:

        raise RuntimeError(
            "Vacuum reference forward flux is "
            "nonpositive; inspect source and monitor."
        )

    # --------------------------------------------------------
    # Analytical planar reference
    # --------------------------------------------------------

    all_metrics = {
        "parameters": parameters(args),
        "cases": {},
        "analytic_planar_normal_incidence_TE_power_T": float(
            fresnel_te_power(
                1,
                args.index,
                np.array(1.0),
            )
        ),
    }

    saved = {
        "y_um": y_ref,
        "meep_vacuum_Ez": m_ref,
        "split_vacuum": s_ref,
    }

    # --------------------------------------------------------
    # Comparison figure
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 8),
        constrained_layout=True,
    )

    # --------------------------------------------------------
    # Planar and curved cases
    # --------------------------------------------------------

    for row, case in enumerate(
        ("planar", "disk")
    ):

        print(
            f"Running {case} ...",
            flush=True,
        )

        y, m_field, m_flux = meep_run(
            args,
            case,
        )

        if (
            len(y) != len(y_ref)
            or not np.allclose(
                y,
                y_ref,
            )
        ):

            raise RuntimeError(
                "Meep monitor sample coordinates "
                "changed between cases"
            )

        s_field = split_step_run(
            args,
            case,
            y,
        )

        s_power = float(
            np.trapezoid(
                abs(s_field)**2,
                y,
            )
        )

        # Planar output is glass.
        # Disk output is air.

        n_out = (
            args.index
            if case == "planar"
            else 1.0
        )

        stats, m_amp, s_amp = metrics(
            y,
            m_ref,
            m_field,
            flux_ref,
            m_flux,
            s_ref,
            s_field,
            s_ref_power,
            s_power,
            n_out,
        )

        all_metrics["cases"][case] = stats

        saved[
            f"{case}_meep_Ez"
        ] = m_field

        saved[
            f"{case}_split_field"
        ] = s_field

        saved[
            f"{case}_meep_energy_amplitude"
        ] = m_amp

        saved[
            f"{case}_split_energy_amplitude_aligned"
        ] = s_amp

        # ----------------------------------------------------
        # Irradiance profiles
        # ----------------------------------------------------

        axes[row, 0].plot(
            y,
            abs(m_amp)**2,
            label="Meep",
        )

        axes[row, 0].plot(
            y,
            abs(s_amp)**2,
            "--",
            label="Split-step",
        )

        axes[row, 0].set(
            title=f"{case}: relative irradiance",
            xlabel="y (µm)",
            ylabel="arb. / vacuum input",
        )

        axes[row, 0].legend()

        # ----------------------------------------------------
        # Complex field profiles
        # ----------------------------------------------------

        axes[row, 1].plot(
            y,
            np.real(m_amp),
            label="Meep",
        )

        axes[row, 1].plot(
            y,
            np.real(s_amp),
            "--",
            label="Split-step",
        )

        axes[row, 1].set(
            title=f"{case}: aligned Re(field)",
            xlabel="y (µm)",
        )

        axes[row, 1].legend()

        # ----------------------------------------------------
        # Transmission ratios
        # ----------------------------------------------------

        axes[row, 2].bar(
            [
                "Meep",
                "Split-step",
            ],
            [
                stats[
                    "meep_flux_transmission_vs_vacuum"
                ],
                stats[
                    "split_power_transmission_vs_vacuum"
                ],
            ],
        )

        axes[row, 2].set(
            title=f"{case}: transmitted power ratio",
            ylabel="P / P_vacuum",
        )

        print(
            json.dumps(
                {case: stats},
                indent=2,
            ),
            flush=True,
        )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    fig.suptitle(
        "Test 36 — 2D Meep vs scalar "
        "forward-only split-step (Ez/TE)"
    )

    fig.savefig(
        output / "comparison.png",
        dpi=170,
    )

    plt.close(fig)

    np.savez_compressed(
        output / "profiles.npz",
        **saved,
    )

    (
        output / "metrics.json"
    ).write_text(
        json.dumps(
            all_metrics,
            indent=2,
        )
    )

    print(
        f"Saved results to {output.resolve()}",
        flush=True,
    )

    print(
        "Caution: compare at multiple Meep resolutions; "
        "2D disk is not a 3D sphere."
    )


if __name__ == "__main__":
    main()
