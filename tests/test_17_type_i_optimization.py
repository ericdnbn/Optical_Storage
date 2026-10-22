
"""
TEST 17: TYPE I MANUFACTURING-CONSTRAINED OPTIMIZATION

Run:
    python -m tests.test_17_type_i_optimization

Validates:
    1. Type I manufacturing model produces valid refractive-index changes.
    2. Split-step solver returns complex exit fields.
    3. Far-field detector produces physical irradiance.
    4. Optimization gradients reach manufacturing parameters.
    5. Optimization can update the manufactured structure.

This is an integration/optimization smoke test, not a proof
that a physically useful image has been achieved.
"""

from pathlib import Path
import math

import torch

from optics.volume import Sphere
from optics.solar_sampler import SolarSampler
from optics.illumination import Sunlight
from optics.manufacturing import TypeIManufacturingModel
from optics.solvers.split_step import SplitStepSolver
from optics.detector import far_field


ROOT = Path(__file__).resolve().parents[1]

DEVICE = "cpu"
DTYPE = torch.float64

# --------------------------------------------------
# Optical configuration
# --------------------------------------------------

VOXEL_SIZE = 8e-6
SPHERE_DIAMETER = 5e-4
DISTANCE_AFTER_VOLUME = 1.5

DETECTOR_WIDTH = 0.03
DETECTOR_HEIGHT = 0.03
DETECTOR_SHAPE = (256, 256)

# --------------------------------------------------
# Sunlight sampling
# --------------------------------------------------

NUM_SAMPLES = 4
BATCH_SIZE = 2

# --------------------------------------------------
# Manufacturing
# --------------------------------------------------

MAX_DELTA_N = 1e-3
SIGMA_XY = 16e-6
SIGMA_Z = 24e-6

# --------------------------------------------------
# Optimization
# --------------------------------------------------

EPOCHS = 5
LEARNING_RATE = 1e-2
REGULARIZATION_WEIGHT = 1e-3

# Target receives a fraction of the incident power
# on the sphere's projected circular aperture.
TARGET_POWER_FRACTION = 0.25

# Vertical line width in detector pixels.
TARGET_SIGMA_PIXELS = 6.0


def make_vertical_line_target(
    shape,
    detector_width,
    detector_height,
    target_power,
    device,
    dtype,
):
    """
    Construct a centered Gaussian vertical-line target.

    Returns physical irradiance in W/m^2.
    The integrated target power equals target_power.
    """

    height, width = shape

    x = torch.arange(
        width,
        device=device,
        dtype=dtype,
    )

    center = (width - 1) / 2.0

    profile = torch.exp(
        -0.5
        * ((x - center) / TARGET_SIGMA_PIXELS) ** 2
    )

    target = profile.unsqueeze(0).expand(
        height,
        width,
    ).clone()

    pixel_area = (
        detector_width * detector_height
        / (height * width)
    )

    target = (
        target
        / (target.sum() * pixel_area)
        * target_power
    )

    return target


def integrate_far_field(
    result,
    voxel_size,
    distance,
    detector_shape,
    detector_width,
    detector_height,
):
    """
    Propagate each complex exit field onto the physical
    detector and integrate sunlight samples incoherently.
    """

    fields = result["fields"]
    wavelengths = result["wavelengths"]
    weights = result["weights"]

    detector_irradiance = None

    for i in range(fields.shape[0]):

        image = far_field(
            exit_field=fields[i],
            wavelength=wavelengths[i],
            distance=distance,
            input_pitch=voxel_size,
            output_shape=detector_shape,
            detector_width=detector_width,
            detector_height=detector_height,
        )

        weighted_image = image * weights[i]

        if detector_irradiance is None:
            detector_irradiance = weighted_image
        else:
            detector_irradiance = (
                detector_irradiance + weighted_image
            )

    return detector_irradiance


def main():

    torch.manual_seed(42)

    print("\nTEST 17: TYPE I OPTIMIZATION")
    print("--------------------------------")

    # --------------------------------------------------
    # 1. Physical sphere
    # --------------------------------------------------

    sphere = Sphere(
        diameter=SPHERE_DIAMETER,
        voxel_size=VOXEL_SIZE,
        padding_fraction=0.05,
        device=DEVICE,
        dtype=DTYPE,
    )

    # --------------------------------------------------
    # 2. Solar illumination
    # --------------------------------------------------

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

    illumination = Sunlight(
        solar_sampler=sampler,
        irradiance=None,
        device=DEVICE,
        dtype=DTYPE,
    )

    # --------------------------------------------------
    # 3. Manufacturing-constrained refractive index
    # --------------------------------------------------

    manufacturing = TypeIManufacturingModel(
        volume=sphere,
        voxel_size=VOXEL_SIZE,
        max_delta_n=MAX_DELTA_N,
        sigma_xy=SIGMA_XY,
        sigma_z=SIGMA_Z,
        initial_strength=0.01,
    )

    optimizer = torch.optim.Adam(
        manufacturing.parameters(),
        lr=LEARNING_RATE,
    )

    # --------------------------------------------------
    # 4. Optical solver
    # --------------------------------------------------

    solver = SplitStepSolver(
        use_checkpoint=False,
        use_fresnel=True,
    )

    # --------------------------------------------------
    # 5. Physical target
    # --------------------------------------------------

    incident_irradiance = sampler.band_irradiance_w_m2

    sphere_area = (
        math.pi * (SPHERE_DIAMETER / 2.0) ** 2
    )

    incident_power = incident_irradiance * sphere_area

    target_power = (
        TARGET_POWER_FRACTION * incident_power
    )

    target = make_vertical_line_target(
        shape=DETECTOR_SHAPE,
        detector_width=DETECTOR_WIDTH,
        detector_height=DETECTOR_HEIGHT,
        target_power=target_power,
        device=DEVICE,
        dtype=DTYPE,
    )

    pixel_area = (
        DETECTOR_WIDTH
        * DETECTOR_HEIGHT
        / target.numel()
    )

    assert torch.isfinite(target).all()
    assert (target >= 0).all()

    assert math.isclose(
        (target.sum() * pixel_area).item(),
        target_power,
        rel_tol=1e-10,
    )

    print(
        f"Incident sphere-aperture power: "
        f"{incident_power:.9e} W"
    )
    print(
        f"Target power: "
        f"{target_power:.9e} W"
    )

    print("PASS: Physical target normalization")

    # --------------------------------------------------
    # 6. Fixed illumination samples for fair comparison
    # --------------------------------------------------

    # Cache one sunlight sample set before training.
    # Subsequent solver calls reuse the same samples.

    illumination.sample(
        num_samples=NUM_SAMPLES,
        resample=True,
    )

    initial_logits = [
        parameter.detach().clone()
        for parameter in manufacturing.parameters()
    ]

    initial_loss = None
    final_loss = None

    # --------------------------------------------------
    # 7. Optimization
    # --------------------------------------------------

    for epoch in range(EPOCHS):

        optimizer.zero_grad()

        delta_n = manufacturing.forward()

        assert delta_n.shape == sphere.object_shape
        assert torch.isfinite(delta_n).all()

        assert (
            delta_n.abs().max().item()
            <= MAX_DELTA_N * (1.0 + 1e-8)
        )

        result = solver.forward(
            delta_n_raw=delta_n,
            voxel_size=VOXEL_SIZE,
            illumination=illumination,
            volume=sphere,
            distance_after_volume=DISTANCE_AFTER_VOLUME,
            num_samples=NUM_SAMPLES,
            batch_size=BATCH_SIZE,
            resample=False,
            return_exit_fields=True,
        )

        detector_irradiance = integrate_far_field(
            result=result,
            voxel_size=VOXEL_SIZE,
            distance=DISTANCE_AFTER_VOLUME,
            detector_shape=DETECTOR_SHAPE,
            detector_width=DETECTOR_WIDTH,
            detector_height=DETECTOR_HEIGHT,
        )

        assert detector_irradiance.shape == DETECTOR_SHAPE
        assert torch.isfinite(detector_irradiance).all()
        assert (detector_irradiance >= 0).all()

        # Normalize the loss by the target's characteristic
        # irradiance scale for numerical conditioning.
        # This does not normalize the simulated image itself.

        target_scale = (
            target.max().detach().clamp_min(1e-12)
        )

        image_loss = torch.mean(
            (
                (detector_irradiance - target)
                / target_scale
            ) ** 2
        )

        regularization = manufacturing.regularization()

        loss = (
            image_loss
            + REGULARIZATION_WEIGHT * regularization
        )

        assert torch.isfinite(loss)

        if initial_loss is None:
            initial_loss = loss.item()

        loss.backward()

        gradient_norm = 0.0

        for parameter in manufacturing.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()

            gradient_norm += (
                parameter.grad.detach().square().sum().item()
            )

        gradient_norm = math.sqrt(gradient_norm)

        assert gradient_norm > 0.0

        optimizer.step()

        detected_power = (
            detector_irradiance.detach().sum()
            * pixel_area
        ).item()

        final_loss = loss.item()

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Loss: {loss.item():.9e} | "
            f"Image: {image_loss.item():.9e} | "
            f"Grad: {gradient_norm:.9e} | "
            f"Detected: {detected_power:.9e} W"
        )

    # --------------------------------------------------
    # 8. Confirm parameters changed
    # --------------------------------------------------

    parameter_change = 0.0

    for initial, current in zip(
        initial_logits,
        manufacturing.parameters(),
    ):
        parameter_change += (
            (current.detach() - initial)
            .abs()
            .sum()
            .item()
        )

    assert parameter_change > 0.0

    print("\nRESULTS")
    print("--------------------------------")
    print(f"Initial loss: {initial_loss:.9e}")
    print(f"Last pre-update loss: {final_loss:.9e}")
    print(f"Parameter change: {parameter_change:.9e}")

    print("PASS: Manufacturing parameters updated")
    print("PASS: End-to-end differentiable optimization")

    if final_loss < initial_loss:
        print("OBSERVATION: Loss decreased during training")
    else:
        print(
            "OBSERVATION: Loss did not decrease over "
            "this short smoke test"
        )

    print("\nTEST 17 COMPLETED")


if __name__ == "__main__":
    main()
