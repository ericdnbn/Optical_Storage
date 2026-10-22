# =====================================================
# Common test setup
# =====================================================

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import datetime as datetime
import sys
import os
import importlib

sys.path.append(os.path.abspath('..'))

import optics.propagation
import optics.visualization
import optics.targets
import optics.logger
import optics.loss
import optics.performance
import optics.volume
import optics.observation
import optics.illumination
import optics.solar_sampler
import optics.solvers.split_step
import optics.solvers.maxwell

importlib.reload(optics.propagation)
importlib.reload(optics.visualization)
importlib.reload(optics.targets)
importlib.reload(optics.logger)
importlib.reload(optics.loss)
importlib.reload(optics.performance)
importlib.reload(optics.volume)
importlib.reload(optics.observation)
importlib.reload(optics.illumination)
importlib.reload(optics.solar_sampler)
importlib.reload(optics.solvers.split_step)
importlib.reload(optics.solvers.maxwell)

from optics.propagation import *
from optics.visualization import *
from optics.targets import *
from optics.logger import *
from optics.loss import *
from optics.performance import *
from optics.volume import *
from optics.observation import *
from optics.illumination import *
from optics.solar_sampler import *
from optics.solvers.split_step import *
from optics.solvers.maxwell import *



torch.set_default_dtype(
    torch.float64
)

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Device:",
    device
)


# =====================================================
# Existing large-sphere test geometry
# =====================================================

voxel_size = 8e-6

distance_after_volume = 1.5


sphere = Sphere(
    diameter=5e-4,
    voxel_size=voxel_size,
    padding_fraction=0.05,
    device=device,
)


delta_n_raw = torch.nn.Parameter(
    1e-4
    * torch.randn(
        sphere.object_shape,
        dtype=sphere.dtype,
        device=sphere.device,
    )
)


delta_n_zero = torch.zeros(
    sphere.object_shape,
    dtype=sphere.dtype,
    device=sphere.device,
)

    
# =====================================================
# Solar Illumination
# =====================================================

solar_sampler = SolarSampler(
    spectrum_path="../data/ASTMG173.csv",
    wavelength_range_nm=(400.0, 700.0),
    solar_radius_deg=0.2666,
    limb_darkening_u=0.6,
    scramble=True,
    seed=42,
    device=device,
    dtype=torch.float64,
)

illumination = Sunlight(
    solar_sampler=solar_sampler,
    irradiance=None,
    device=device,
    dtype=torch.float64,
)

# =====================================================
# TEST 4
# Differentiability / gradient test
# =====================================================

solver_gradient_test = SplitStepSolver(
    use_checkpoint=True,
    use_fresnel=True,
)


delta_test = torch.nn.Parameter(
    1e-4
    * torch.randn(
        sphere.object_shape,
        dtype=sphere.dtype,
        device=sphere.device,
    )
)


illumination.clear_cache()


result_gradient = (
    solver_gradient_test.forward(
        delta_n_raw=delta_test,
        voxel_size=voxel_size,
        illumination=illumination,
        volume=sphere,
        distance_after_volume=distance_after_volume,
        num_samples=64,
        batch_size=16,
        resample=False,
    )
)


image_gradient = (
    result_gradient[
        "combined"
    ]
)


# Simple diagnostic loss.
# We're not testing target matching here;
# only whether autograd survives the solver.
test_loss = (
    image_gradient.square().mean()
)


test_loss.backward()


gradient = (
    delta_test.grad
)


print(
    "\n--- TEST 4: Differentiability ---"
)

print(
    "Loss:",
    test_loss.item()
)

print(
    "Gradient exists:",
    gradient is not None
)


if gradient is not None:

    gradient_finite = (
        torch.isfinite(
            gradient
        )
        .all()
        .item()
    )

    mean_gradient = (
        gradient
        .abs()
        .mean()
        .item()
    )

    max_gradient = (
        gradient
        .abs()
        .max()
        .item()
    )

    nonzero_fraction = (
        (
            gradient.abs()
            > 0
        )
        .to(torch.float64)
        .mean()
        .item()
    )


    print(
        "Gradient finite:",
        gradient_finite
    )

    print(
        "Mean |gradient|:",
        mean_gradient
    )

    print(
        "Max |gradient|:",
        max_gradient
    )

    print(
        "Nonzero gradient fraction:",
        nonzero_fraction
    )


    assert gradient_finite, (
        "TEST 4 FAILED: gradient contains NaN or Inf."
    )

    assert max_gradient > 0, (
        "TEST 4 FAILED: gradient is identically zero."
    )


else:

    raise RuntimeError(
        "TEST 4 FAILED: no gradient reached delta_n_raw."
    )


print(
    "TEST 4 PASSED"
)


# =====================================================
# TEST 4B
# One optimizer step
# =====================================================

delta_optimizer_test = (
    torch.nn.Parameter(
        1e-4
        * torch.randn(
            sphere.object_shape,
            dtype=sphere.dtype,
            device=sphere.device,
        )
    )
)


optimizer_test = torch.optim.Adam(
    [
        delta_optimizer_test
    ],
    lr=1e-5,
)


before = (
    delta_optimizer_test
    .detach()
    .clone()
)


illumination.clear_cache()


optimizer_test.zero_grad()


result = solver_gradient_test.forward(
    delta_n_raw=delta_optimizer_test,
    voxel_size=voxel_size,
    illumination=illumination,
    volume=sphere,
    distance_after_volume=distance_after_volume,
    num_samples=32,
    batch_size=16,
    resample=False,
)


loss = (
    result["combined"]
    .square()
    .mean()
)


loss.backward()

optimizer_test.step()


after = (
    delta_optimizer_test
    .detach()
)


parameter_change = (
    after
    - before
)


print(
    "\n--- TEST 4B: Adam update ---"
)

print(
    "Loss:",
    loss.item()
)

print(
    "Mean parameter change:",
    parameter_change.abs().mean().item()
)

print(
    "Max parameter change:",
    parameter_change.abs().max().item()
)


assert (
    parameter_change
    .abs()
    .max()
    .item()
    > 0
)


print(
    "TEST 4B PASSED"
)