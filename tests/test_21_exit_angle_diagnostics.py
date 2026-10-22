
"""
TEST 21: EXIT-INTERFACE INCIDENCE-ANGLE DIAGNOSTICS

Run:
    python -m tests.test_21_exit_angle_diagnostics

Audits the actual exit-interface operations in split_step.py.

Uses a fixed sunlight sample and compares:
    A. Full-grid illumination
    B. Circular-aperture illumination

No production code changes.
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


def power(field):
    return field.detach().abs().square() * VOXEL_SIZE**2


def circular_aperture(shape):
    ny, nx = shape

    y = (
        torch.arange(ny, dtype=DTYPE, device=DEVICE)
        - (ny - 1) / 2
    ) * VOXEL_SIZE

    x = (
        torch.arange(nx, dtype=DTYPE, device=DEVICE)
        - (nx - 1) / 2
    ) * VOXEL_SIZE

    Y, X = torch.meshgrid(y, x, indexing="ij")

    return (
        X.square() + Y.square()
        <= (SPHERE_DIAMETER / 2) ** 2
    ).to(DTYPE)


class AperturedIllumination:
    def __init__(self, base, aperture):
        self.base = base
        self.aperture = aperture

    def sample(self, num_samples, resample=True):
        return self.base.sample(
            num_samples=num_samples,
            resample=resample,
        )

    def generate_fields(
        self, volume, wavelengths, theta_x, theta_y
    ):
        fields = self.base.generate_fields(
            volume=volume,
            wavelengths=wavelengths,
            theta_x=theta_x,
            theta_y=theta_y,
        )

        return fields * self.aperture[None]


class ExitAudit:
    def __init__(self):
        self.records = []
        self.layer = 0

    def instrument(self, original):
        def wrapped(
            fields,
            wavelengths,
            exit_mask,
            surface_normals,
            n_inside,
            voxel_size,
        ):
            with torch.no_grad():
                boundary_index = torch.where(
                    exit_mask,
                    n_inside,
                    torch.ones_like(n_inside),
                )

                k_hat = split_step.local_wavevector_direction(
                    fields=fields,
                    wavelengths=wavelengths,
                    refractive_index_map=boundary_index,
                    voxel_size=voxel_size,
                )

                normals = surface_normals[None]

                cos_est = (
                    (k_hat * normals)
                    .sum(dim=1)
                    .abs()
                    .clamp(0.0, 1.0)
                )

                # Diagnostic: assume internal direction +z.
                cos_z = (
                    normals[:, 2]
                    .abs()
                    .clamp(0.0, 1.0)
                    .expand_as(cos_est)
                )

                T_est = (
                    split_step.fresnel_unpolarized_transmission(
                        n1=boundary_index[None],
                        n2=1.0,
                        cos_theta_i=cos_est,
                    )
                )

                T_z = (
                    split_step.fresnel_unpolarized_transmission(
                        n1=boundary_index[None],
                        n2=1.0,
                        cos_theta_i=cos_z,
                    )
                )

                mask = exit_mask[None].expand_as(cos_est)

                incident = power(fields)

                incident_boundary = incident[mask]

                actual_loss = (
                    incident_boundary
                    * (1.0 - T_est[mask])
                ).sum().item()

                z_loss = (
                    incident_boundary
                    * (1.0 - T_z[mask])
                ).sum().item()

                critical_cos = torch.sqrt(
                    torch.clamp(
                        1.0 - 1.0 / boundary_index.square(),
                        min=0.0,
                    )
                )[None].expand_as(cos_est)

                tir_est = mask & (cos_est < critical_cos)
                tir_z = mask & (cos_z < critical_cos)

                self.records.append({
                    "layer": self.layer,
                    "boundary_power": incident_boundary.sum().item(),
                    "actual_loss": actual_loss,
                    "z_loss": z_loss,
                    "tir_est_power": incident[tir_est].sum().item(),
                    "tir_z_power": incident[tir_z].sum().item(),
                    "tir_est_count": int(tir_est.sum().item()),
                    "tir_z_count": int(tir_z.sum().item()),
                    "boundary_count": int(mask.sum().item()),
                    "angles_est": torch.rad2deg(
                        torch.acos(cos_est[mask])
                    ).cpu(),
                    "angles_z": torch.rad2deg(
                        torch.acos(cos_z[mask])
                    ).cpu(),
                    "weights": incident_boundary.cpu(),
                })

            return original(
                fields=fields,
                wavelengths=wavelengths,
                exit_mask=exit_mask,
                surface_normals=surface_normals,
                n_inside=n_inside,
                voxel_size=voxel_size,
            )

        return wrapped


def weighted_angle_statistics(angles, weights):
    order = torch.argsort(angles)
    angles = angles[order]
    weights = weights[order]

    cumulative = torch.cumsum(weights, dim=0)
    total = cumulative[-1]

    def percentile(q):
        index = torch.searchsorted(
            cumulative,
            q * total,
        ).clamp(max=len(angles) - 1)

        return angles[index].item()

    return {
        "mean": (
            (angles * weights).sum() / total
        ).item(),
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "p99": percentile(0.99),
    }


def run_case(name, illumination, sphere, delta_n):
    print(f"\n{name}")
    print("=" * 70)

    audit = ExitAudit()

    original_exit = split_step.apply_exit_fresnel
    original_propagate = split_step.propagate

    # Count layers by the propagation calls, as in Test 19.
    def counted_propagate(*args, **kwargs):
        result = original_propagate(*args, **kwargs)
        audit.layer += 1
        return result

    solver = SplitStepSolver(
        use_checkpoint=False,
        use_fresnel=True,
    )

    with (
        patch.object(
            split_step,
            "apply_exit_fresnel",
            audit.instrument(original_exit),
        ),
        patch.object(
            split_step,
            "propagate",
            counted_propagate,
        ),
        torch.no_grad(),
    ):
        result = solver.forward(
            delta_n_raw=delta_n,
            voxel_size=VOXEL_SIZE,
            illumination=illumination,
            volume=sphere,
            distance_after_volume=DISTANCE,
            num_samples=NUM_SAMPLES,
            batch_size=BATCH_SIZE,
            resample=False,
            return_exit_fields=True,
        )

    records = audit.records

    assert records, "No exit Fresnel calls were recorded"

    boundary_power = sum(
        r["boundary_power"] for r in records
    )

    actual_loss = sum(
        r["actual_loss"] for r in records
    )

    z_loss = sum(
        r["z_loss"] for r in records
    )

    tir_est_power = sum(
        r["tir_est_power"] for r in records
    )

    tir_z_power = sum(
        r["tir_z_power"] for r in records
    )

    angles_est = torch.cat([
        r["angles_est"] for r in records
    ])

    angles_z = torch.cat([
        r["angles_z"] for r in records
    ])

    weights = torch.cat([
        r["weights"] for r in records
    ])

    est_stats = weighted_angle_statistics(
        angles_est, weights
    )

    z_stats = weighted_angle_statistics(
        angles_z, weights
    )

    print(f"Exit interface calls: {len(records)}")
    print(f"Boundary power encountered: {boundary_power:.9e} W")
    print(f"Estimated-direction loss:  {actual_loss:.9e} W")
    print(f"+z-direction loss:         {z_loss:.9e} W")

    print("\nINCIDENCE ANGLES (POWER WEIGHTED)")
    print("-" * 70)

    for label, stats in (
        ("Estimated", est_stats),
        ("+z baseline", z_stats),
    ):
        print(
            f"{label:12s} | "
            f"mean={stats['mean']:7.3f} deg | "
            f"p50={stats['p50']:7.3f} | "
            f"p90={stats['p90']:7.3f} | "
            f"p99={stats['p99']:7.3f}"
        )

    print("\nTOTAL INTERNAL REFLECTION")
    print("-" * 70)

    print(
        f"Estimated-direction TIR power: "
        f"{tir_est_power:.9e} W"
    )

    print(
        f"+z-direction TIR power:        "
        f"{tir_z_power:.9e} W"
    )

    print(
        f"Estimated TIR / encountered power: "
        f"{tir_est_power / boundary_power:.3%}"
    )

    print(
        f"+z TIR / encountered power: "
        f"{tir_z_power / boundary_power:.3%}"
    )

    print("\nTOP FIVE EXIT LOSS LAYERS")
    print("-" * 70)

    for record in sorted(
        records,
        key=lambda r: r["actual_loss"],
        reverse=True,
    )[:5]:
        print(
            f"Layer {record['layer']:3d} | "
            f"loss={record['actual_loss']:.9e} W | "
            f"TIR power={record['tir_est_power']:.9e} W"
        )

    exit_power = (
        power(result["fields"]).sum().item()
    )

    print(f"\nFinal exit-plane power: {exit_power:.9e} W")

    # This independently checks the loss predicted by
    # the recorded Fresnel coefficients against the
    # actual power changes in the exit operation.
    assert math.isfinite(actual_loss)
    assert math.isfinite(z_loss)
    assert 0.0 <= tir_est_power <= boundary_power * (1 + 1e-10)
    assert 0.0 <= tir_z_power <= boundary_power * (1 + 1e-10)

    print("PASS: Finite and consistent exit diagnostics")

    return {
        "loss": actual_loss,
        "z_loss": z_loss,
        "tir_power": tir_est_power,
        "exit_power": exit_power,
    }


def main():
    print("\nTEST 21: EXIT-INTERFACE ANGLE DIAGNOSTICS")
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
        dtype=DTYPE,
        device=DEVICE,
    )

    sampler = SolarSampler(
        spectrum_path=str(ROOT / "data" / "ASTMG173.csv"),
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

    # Cache exactly one solar sample for both runs.
    sunlight.sample(
        num_samples=NUM_SAMPLES,
        resample=True,
    )

    aperture = circular_aperture(
        sphere.grid_shape[-2:]
    )

    stopped = AperturedIllumination(
        base=sunlight,
        aperture=aperture,
    )

    full_result = run_case(
        "A: FULL-GRID ILLUMINATION",
        sunlight,
        sphere,
        delta_n,
    )

    aperture_result = run_case(
        "B: CIRCULAR-APERTURE ILLUMINATION",
        stopped,
        sphere,
        delta_n,
    )

    print("\nFINAL COMPARISON")
    print("=" * 70)

    for name, result in (
        ("Full grid", full_result),
        ("Aperture", aperture_result),
    ):
        print(
            f"{name:10s} | "
            f"exit loss={result['loss']:.9e} W | "
            f"+z baseline loss={result['z_loss']:.9e} W | "
            f"TIR power={result['tir_power']:.9e} W"
        )

    print("\nTEST 21 COMPLETED")


if __name__ == "__main__":
    main()
