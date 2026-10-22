
"""
TEST 19: LAYER-BY-LAYER OPTICAL POWER AUDIT

Run:
    python -m tests.test_19_layer_power_audit

Instruments the existing split-step solver without modifying it.

Measures:
    - Entry Fresnel power changes
    - Phase-only power changes
    - Propagation power changes
    - Exit Fresnel power changes

Runs two cases:
    A. Full-grid sunlight illumination
    B. Circular-aperture sunlight illumination

Uses one identical solar sample for both cases.
"""

from pathlib import Path
from collections import defaultdict
from contextlib import ExitStack
from unittest.mock import patch
import importlib
import math

import torch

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

# Report individual events with losses greater than 0.1%.
REPORT_THRESHOLD = 0.001

# Numerical tolerance for phase-only power conservation.
PHASE_TOLERANCE = 1e-10


def field_power(fields):
    """
    Integrate optical power over the transverse grid.

    For a single field: scalar.
    For a batch: sum of all sample powers.
    """

    return (
        fields.detach().abs().square().sum().item()
        * VOXEL_SIZE**2
    )


def circular_aperture(shape):
    ny, nx = shape

    y = (
        torch.arange(ny, device=DEVICE, dtype=DTYPE)
        - (ny - 1) / 2
    ) * VOXEL_SIZE

    x = (
        torch.arange(nx, device=DEVICE, dtype=DTYPE)
        - (nx - 1) / 2
    ) * VOXEL_SIZE

    Y, X = torch.meshgrid(y, x, indexing="ij")

    radius = SPHERE_DIAMETER / 2

    return ((X**2 + Y**2) <= radius**2).to(DTYPE)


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


class PowerAudit:
    """
    Record power changes at each optical operation.

    The split-step implementation performs:

        entry Fresnel
        phase modulation
        propagation
        exit Fresnel

    The phase step is audited by comparing the field
    entering propagation with the field leaving the
    previous recorded operation.
    """

    def __init__(self, initial_power):
        self.events = []
        self.previous_power = initial_power
        self.layer = 0

    def record(self, stage, before, after, layer):
        relative_change = (
            (after - before) / before
            if before > 0 else 0.0
        )

        self.events.append({
            "layer": layer,
            "stage": stage,
            "before": before,
            "after": after,
            "change": after - before,
            "relative": relative_change,
        })

        self.previous_power = after

    def wrap_entry(self, original):
        def wrapped(*args, **kwargs):
            fields = kwargs.get(
                "fields",
                args[0] if args else None,
            )

            before = field_power(fields)

            result = original(*args, **kwargs)

            after = field_power(result)

            self.record(
                "entry",
                before,
                after,
                self.layer,
            )

            return result

        return wrapped

    def wrap_propagate(self, original):
        def wrapped(*args, **kwargs):
            fields = args[0] if args else kwargs["fields"]

            before = field_power(fields)

            # The phase operation happens immediately
            # before propagation. Compare its output
            # with the previous recorded field power.
            self.record(
                "phase",
                self.previous_power,
                before,
                self.layer,
            )

            result = original(*args, **kwargs)

            after = field_power(result)

            self.record(
                "propagation",
                before,
                after,
                self.layer,
            )

            return result

        return wrapped

    def wrap_exit(self, original):
        def wrapped(*args, **kwargs):
            fields = kwargs.get(
                "fields",
                args[0] if args else None,
            )

            before = field_power(fields)

            result = original(*args, **kwargs)

            after = field_power(result)

            self.record(
                "exit",
                before,
                after,
                self.layer,
            )

            # Exit is the final operation in a layer.
            # Incrementing here alone would miss layers
            # without exit boundaries, so layer numbers
            # are assigned from propagation counts below.

            return result

        return wrapped


def run_case(
    name,
    illumination,
    sphere,
    delta_n,
    split_step_module,
):
    print(f"\n{name}")
    print("=" * 70)

    wavelengths, theta_x, theta_y, weights = (
        illumination.sample(
            num_samples=NUM_SAMPLES,
            resample=False,
        )
    )

    incident_fields = illumination.generate_fields(
        volume=sphere,
        wavelengths=wavelengths,
        theta_x=theta_x,
        theta_y=theta_y,
    )

    incident_power = field_power(incident_fields)

    audit = PowerAudit(incident_power)

    original_entry = split_step_module.apply_entry_fresnel
    original_exit = split_step_module.apply_exit_fresnel
    original_propagate = split_step_module.propagate

    # Layer counting is tied to propagation, which occurs
    # exactly once per z layer in the current solver.
    def audited_propagate(*args, **kwargs):
        fields = args[0] if args else kwargs["fields"]

        before = field_power(fields)

        audit.record(
            "phase",
            audit.previous_power,
            before,
            audit.layer,
        )

        result = original_propagate(*args, **kwargs)

        after = field_power(result)

        audit.record(
            "propagation",
            before,
            after,
            audit.layer,
        )

        audit.layer += 1

        return result

    solver = SplitStepSolver(
        use_checkpoint=False,
        use_fresnel=True,
    )

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                split_step_module,
                "apply_entry_fresnel",
                audit.wrap_entry(original_entry),
            )
        )

        stack.enter_context(
            patch.object(
                split_step_module,
                "apply_exit_fresnel",
                audit.wrap_exit(original_exit),
            )
        )

        stack.enter_context(
            patch.object(
                split_step_module,
                "propagate",
                audited_propagate,
            )
        )

        with torch.no_grad():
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

    exit_power = field_power(result["fields"])

    # --------------------------------------------------
    # Summary by operation type
    # --------------------------------------------------

    totals = defaultdict(float)
    counts = defaultdict(int)

    for event in audit.events:
        totals[event["stage"]] += event["change"]
        counts[event["stage"]] += 1

    print(f"Incident power: {incident_power:.9e} W")
    print(f"Exit power:     {exit_power:.9e} W")

    print(
        f"Total change:   "
        f"{exit_power - incident_power:.9e} W"
    )

    print(
        f"Transmission:   "
        f"{exit_power / incident_power:.6%}"
    )

    print("\nPOWER CHANGE BY OPERATION")
    print("-" * 70)

    for stage in (
        "entry",
        "phase",
        "propagation",
        "exit",
    ):
        change = totals[stage]

        percent = (
            100.0 * change / incident_power
        )

        print(
            f"{stage:14s} | "
            f"calls={counts[stage]:3d} | "
            f"delta={change:+.9e} W | "
            f"{percent:+.4f}% of incident"
        )

    # --------------------------------------------------
    # Largest individual losses
    # --------------------------------------------------

    losses = sorted(
        (
            event for event in audit.events
            if event["change"] < 0
        ),
        key=lambda event: event["change"],
    )

    print("\nLARGEST INDIVIDUAL POWER LOSSES")
    print("-" * 70)

    for event in losses[:10]:
        print(
            f"Layer {event['layer']:3d} | "
            f"{event['stage']:12s} | "
            f"{event['change']:+.9e} W | "
            f"{event['relative']:+.4%}"
        )

    # --------------------------------------------------
    # Conservation checks
    # --------------------------------------------------

    phase_events = [
        event for event in audit.events
        if event["stage"] == "phase"
    ]

    max_phase_error = max(
        (
            abs(event["relative"])
            for event in phase_events
        ),
        default=0.0,
    )

    print("\nCONSERVATION CHECKS")
    print("-" * 70)

    print(
        f"Maximum phase-only relative power change: "
        f"{max_phase_error:.9e}"
    )

    assert max_phase_error < PHASE_TOLERANCE, (
        "Phase-only operation changed optical power."
    )

    assert math.isclose(
        incident_power + sum(
            event["change"] for event in audit.events
        ),
        exit_power,
        rel_tol=1e-9,
        abs_tol=1e-12,
    ), "Recorded operation changes do not reconcile with exit power."

    assert len(phase_events) == sphere.grid_shape[0], (
        "Expected exactly one propagation operation per z layer."
    )

    print("PASS: Phase-only conservation")
    print("PASS: Power accounting reconciles")
    print("PASS: Layer count")

    return {
        "incident": incident_power,
        "exit": exit_power,
        "totals": dict(totals),
        "events": audit.events,
    }


def main():
    torch.manual_seed(42)

    print("\nTEST 19: LAYER-BY-LAYER POWER AUDIT")
    print("=" * 70)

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

    # Fix one sunlight sample for both cases.
    sunlight.sample(
        num_samples=NUM_SAMPLES,
        resample=True,
    )

    aperture = circular_aperture(
        sphere.grid_shape[-2:]
    )

    apertured_sunlight = AperturedIllumination(
        base=sunlight,
        aperture=aperture,
    )

    # Import module itself so functions can be
    # instrumented at the point the solver calls them.
    split_step_module = importlib.import_module(
        "optics.solvers.split_step"
    )

    full = run_case(
        name="A: FULL-GRID ILLUMINATION",
        illumination=sunlight,
        sphere=sphere,
        delta_n=delta_n,
        split_step_module=split_step_module,
    )

    stopped = run_case(
        name="B: CIRCULAR-APERTURE ILLUMINATION",
        illumination=apertured_sunlight,
        sphere=sphere,
        delta_n=delta_n,
        split_step_module=split_step_module,
    )

    print("\nFINAL COMPARISON")
    print("=" * 70)

    for stage in (
        "entry",
        "phase",
        "propagation",
        "exit",
    ):
        full_change = full["totals"].get(stage, 0.0)
        aperture_change = stopped["totals"].get(stage, 0.0)

        print(
            f"{stage:14s} | "
            f"full={full_change:+.9e} W | "
            f"aperture={aperture_change:+.9e} W"
        )

    print("\nTEST 19 COMPLETED")


if __name__ == "__main__":
    main()
