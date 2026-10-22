
"""
TEST 22: CURVED-SPHERE ENTRY REFRACTION AUDIT

Run:
    python -m tests.test_22_entry_refraction_audit

Purpose
-------
Inspect the actual entry Fresnel operation in the existing
split-step solver.

Determine whether it:
    1. Changes field amplitude
    2. Changes field phase
    3. Changes the local wavefront direction

Compare against the refraction expected from Snell's law
at the curved surface of a homogeneous glass sphere.

This is a diagnostic test. It does not assume that the
entry Fresnel operation must implement refraction by itself.

No production code modifications are required.
"""

from pathlib import Path
from unittest.mock import patch
import math

import torch

import optics.solvers.split_step as split_step

from optics.volume import Sphere
from optics.solar_sampler import SolarSampler
from optics.illumination import Sunlight
from optics.solvers.split_step import SplitStepSolver


ROOT = Path(__file__).resolve().parents[1]

DEVICE = "cpu"
DTYPE = torch.float64

VOXEL_SIZE = 8e-6
SPHERE_DIAMETER = 5e-4
DISTANCE = 1.5

NUM_SAMPLES = 1
BATCH_SIZE = 1

N_AIR = 1.0
N_GLASS = 1.46

PHASE_TOLERANCE = 1e-8
POWER_TOLERANCE = 1e-9


def optical_power(field):
    """Integrated transverse power in watts."""

    return (
        field.detach()
        .abs()
        .square()
        .sum()
        .item()
        * VOXEL_SIZE**2
    )


def vector_angle_degrees(a, b):
    """Angle between vectors, with safe normalization."""

    a = a / torch.linalg.vector_norm(
        a, dim=0, keepdim=True
    ).clamp_min(1e-15)

    b = b / torch.linalg.vector_norm(
        b, dim=0, keepdim=True
    ).clamp_min(1e-15)

    cosine = (
        (a * b).sum(dim=0)
        .clamp(-1.0, 1.0)
    )

    return torch.rad2deg(torch.acos(cosine))


def snell_refracted_direction(
    incident_direction,
    outward_normal,
    n1,
    n2,
):
    """
    Vector Snell refraction from medium n1 into n2.

    incident_direction:
        Unit vector pointing toward the interface.

    outward_normal:
        Normal pointing from the glass into air.

    At the entry surface, the outward normal points
    against the incident direction.

    Returns the refracted unit direction.
    """

    k = incident_direction

    normal = outward_normal

    cos_i = -(
        k * normal
    ).sum(dim=0).clamp(-1.0, 1.0)

    eta = n1 / n2

    sin_t_squared = (
        eta**2 * (1.0 - cos_i.square())
    )

    cos_t = torch.sqrt(
        (1.0 - sin_t_squared).clamp_min(0.0)
    )

    refracted = (
        eta * k
        + (eta * cos_i - cos_t) * normal
    )

    refracted = refracted / (
        torch.linalg.vector_norm(
            refracted, dim=0, keepdim=True
        ).clamp_min(1e-15)
    )

    return refracted


class EntryAudit:
    """
    Capture the complex field before and after
    every entry Fresnel operation.
    """

    def __init__(self):
        self.records = []

    def instrument(self, original):

        def wrapped(*args, **kwargs):

            names = (
                "fields",
                "theta_x",
                "theta_y",
                "entry_mask",
                "surface_normals",
                "n_inside",
            )

            arguments = dict(zip(names, args))
            arguments.update(kwargs)

            fields = arguments["fields"]
            entry_mask = arguments["entry_mask"]
            normals = arguments["surface_normals"]

            with torch.no_grad():
                before = fields.detach().clone()

            result = original(*args, **kwargs)

            with torch.no_grad():
                after = result.detach().clone()

                mask = entry_mask.bool()

                if not mask.any():
                    return result

                before_boundary = before[:, mask]
                after_boundary = after[:, mask]

                # The complex ratio removes the incident
                # field's phase, isolating the entry
                # operation's amplitude and phase changes.
                valid = before_boundary.abs() > 1e-15

                ratio = (
                    after_boundary[valid]
                    / before_boundary[valid]
                )

                if ratio.numel() == 0:
                    return result

                phase_change = torch.angle(ratio)

                amplitude_ratio = ratio.abs()

                # Power removed across the complete
                # transverse field by this operation.
                before_power = optical_power(before)
                after_power = optical_power(after)

                # Actual power encountering the entry
                # boundary during this operation.
                boundary_power = (
                    before_boundary.abs().square().sum()
                    * VOXEL_SIZE**2
                ).item()

                # Geometric angles, using the incoming
                # solar ray direction.
                tx = arguments["theta_x"]
                ty = arguments["theta_y"]

                tx = torch.as_tensor(
                    tx, dtype=DTYPE
                ).reshape(-1)[0]

                ty = torch.as_tensor(
                    ty, dtype=DTYPE
                ).reshape(-1)[0]

                incident = torch.stack([
                    torch.sin(tx),
                    torch.sin(ty),
                    torch.ones_like(tx),
                ])

                incident = incident / (
                    torch.linalg.vector_norm(incident)
                )

                boundary_normals = normals[:, mask]

                incidence_angles = vector_angle_degrees(
                    incident[:, None],
                    -boundary_normals,
                )

                refracted = snell_refracted_direction(
                    incident[:, None].expand_as(
                        boundary_normals
                    ),
                    boundary_normals,
                    N_AIR,
                    N_GLASS,
                )

                deflection_angles = vector_angle_degrees(
                    refracted,
                    incident[:, None],
                )

                self.records.append({
                    "before_power": before_power,
                    "after_power": after_power,
                    "boundary_power": boundary_power,
                    "phase_max": phase_change.abs().max().item(),
                    "phase_mean": phase_change.abs().mean().item(),
                    "amplitude_min": amplitude_ratio.min().item(),
                    "amplitude_max": amplitude_ratio.max().item(),
                    "incidence_angles": incidence_angles.cpu(),
                    "deflection_angles": deflection_angles.cpu(),
                    "boundary_weights": (
                        before_boundary[0]
                        .abs()
                        .square()
                        .cpu()
                    ),
                    "count": int(mask.sum().item()),
                })

            return result

        return wrapped


def weighted_mean(values, weights):
    return (
        (values * weights).sum()
        / weights.sum().clamp_min(1e-30)
    ).item()


def weighted_percentile(values, weights, q):
    order = torch.argsort(values)

    values = values[order]
    weights = weights[order]

    cumulative = torch.cumsum(weights, dim=0)

    index = torch.searchsorted(
        cumulative,
        q * cumulative[-1],
    ).clamp(max=len(values) - 1)

    return values[index].item()


def main():

    print("\nTEST 22: ENTRY REFRACTION AUDIT")
    print("=" * 70)

    torch.manual_seed(42)

    sphere = Sphere(
        diameter=SPHERE_DIAMETER,
        voxel_size=VOXEL_SIZE,
        padding_fraction=0.05,
        device=DEVICE,
        dtype=DTYPE,
    )

    delta_n = torch.zeros(
        sphere.object_shape,
        device=DEVICE,
        dtype=DTYPE,
    )

    sampler = SolarSampler(
        spectrum_path=str(
            ROOT / "data" / "ASTMG173.csv"
        ),
        wavelength_range_nm=(400.0, 700.0),
        solar_radius_deg=0.2666,
        limb_darkening_u=0.6,
        scramble=True,
        seed=42,
        device=DEVICE,
        dtype=DTYPE,
    )

    sunlight = Sunlight(
        solar_sampler=sampler,
        irradiance=None,
        device=DEVICE,
        dtype=DTYPE,
    )

    wavelengths, theta_x, theta_y, weights = (
        sunlight.sample(
            num_samples=NUM_SAMPLES,
            resample=True,
        )
    )

    print(
        f"Sample wavelength: "
        f"{wavelengths[0].item() * 1e9:.3f} nm"
    )

    print(
        f"Solar angle x: "
        f"{math.degrees(theta_x[0].item()):.6f} deg"
    )

    print(
        f"Solar angle y: "
        f"{math.degrees(theta_y[0].item()):.6f} deg"
    )

    print(
        f"Sphere diameter: "
        f"{SPHERE_DIAMETER * 1e6:.1f} um"
    )

    print(
        f"Voxel pitch: "
        f"{VOXEL_SIZE * 1e6:.1f} um"
    )

    solver = SplitStepSolver(
        use_checkpoint=False,
        use_fresnel=True,
    )

    audit = EntryAudit()

    original_entry = split_step.apply_entry_fresnel

    with (
        patch.object(
            split_step,
            "apply_entry_fresnel",
            audit.instrument(original_entry),
        ),
        torch.no_grad(),
    ):

        result = solver.forward(
            delta_n_raw=delta_n,
            voxel_size=VOXEL_SIZE,
            illumination=sunlight,
            volume=sphere,
            distance_after_volume=DISTANCE,
            num_samples=NUM_SAMPLES,
            batch_size=BATCH_SIZE,
            resample=False,
            return_exit_fields=True,
        )

    records = audit.records

    assert records, (
        "No entry Fresnel operations were captured."
    )

    print("\n1. ENTRY OPERATIONS")
    print("-" * 70)

    print(f"Entry calls: {len(records)}")
    print(
        f"Boundary voxels processed: "
        f"{sum(r['count'] for r in records)}"
    )

    total_entry_loss = sum(
        r["before_power"] - r["after_power"]
        for r in records
    )

    print(
        f"Total entry power loss: "
        f"{total_entry_loss:.9e} W"
    )

    print("\n2. FIELD PHASE CHANGES")
    print("-" * 70)

    maximum_phase = max(
        r["phase_max"] for r in records
    )

    mean_phase = sum(
        r["phase_mean"] * r["count"]
        for r in records
    ) / sum(r["count"] for r in records)

    print(
        f"Maximum phase change: "
        f"{maximum_phase:.9e} rad"
    )

    print(
        f"Mean absolute phase change: "
        f"{mean_phase:.9e} rad"
    )

    if maximum_phase < PHASE_TOLERANCE:
        print(
            "OBSERVATION: Entry Fresnel operation "
            "does not introduce a measurable phase change."
        )
        print(
            "This is consistent with an amplitude-only "
            "transmission operation."
        )
    else:
        print(
            "OBSERVATION: Entry operation changes "
            "the complex field phase."
        )

    print("\n3. AMPLITUDE TRANSMISSION")
    print("-" * 70)

    minimum_amplitude = min(
        r["amplitude_min"] for r in records
    )

    maximum_amplitude = max(
        r["amplitude_max"] for r in records
    )

    print(
        f"Minimum amplitude ratio: "
        f"{minimum_amplitude:.9f}"
    )

    print(
        f"Maximum amplitude ratio: "
        f"{maximum_amplitude:.9f}"
    )

    assert math.isfinite(minimum_amplitude)
    assert math.isfinite(maximum_amplitude)

    print("PASS: Finite amplitude transmission")

    print("\n4. SNELL-LAW REFERENCE")
    print("-" * 70)

    angles = torch.cat([
        r["incidence_angles"] for r in records
    ])

    deflections = torch.cat([
        r["deflection_angles"] for r in records
    ])

    power_weights = torch.cat([
        r["boundary_weights"] for r in records
    ])

    print(
        f"Power-weighted entry incidence angle: "
        f"{weighted_mean(angles, power_weights):.3f} deg"
    )

    print(
        f"Power-weighted expected deflection: "
        f"{weighted_mean(deflections, power_weights):.3f} deg"
    )

    print(
        f"Median expected deflection: "
        f"{weighted_percentile(deflections, power_weights, 0.5):.3f} deg"
    )

    print(
        f"90th percentile expected deflection: "
        f"{weighted_percentile(deflections, power_weights, 0.9):.3f} deg"
    )

    print(
        f"Maximum expected deflection: "
        f"{deflections.max().item():.3f} deg"
    )

    print("\n5. PHYSICAL INTERPRETATION")
    print("-" * 70)

    if maximum_phase < PHASE_TOLERANCE:
        print(
            "The entry Fresnel operation changes "
            "amplitude but not phase."
        )

        print(
            "Snell's law predicts nonzero ray "
            "deflection across the curved sphere."
        )

        print(
            "We must inspect whether the volume's "
            "refractive-index propagation accounts "
            "for this refraction elsewhere."
        )
    else:
        print(
            "The entry operation introduces phase. "
            "Its physical correctness requires "
            "additional spatial validation."
        )

    exit_power = optical_power(
        result["fields"]
    )

    print(
        f"\nFinal solver exit power: "
        f"{exit_power:.9e} W"
    )

    print("\nTEST 22 COMPLETED")


if __name__ == "__main__":
    main()
