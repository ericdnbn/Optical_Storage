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
# TEST 2
# Batch equivalence with Fresnel enabled
# =====================================================

solver_batch_test = SplitStepSolver(
    use_checkpoint=False,
    use_fresnel=True,
)


test_num_samples = 128


illumination.clear_cache()


with torch.no_grad():

    result_batch_1 = (
        solver_batch_test.forward(
            delta_n_raw=delta_n_zero,
            voxel_size=voxel_size,
            illumination=illumination,
            volume=sphere,
            distance_after_volume=distance_after_volume,
            num_samples=test_num_samples,
            batch_size=1,
            resample=False,
        )
    )


    # resample=False:
    # reuse exactly the same cached 128 sources.

    result_batch_64 = (
        solver_batch_test.forward(
            delta_n_raw=delta_n_zero,
            voxel_size=voxel_size,
            illumination=illumination,
            volume=sphere,
            distance_after_volume=distance_after_volume,
            num_samples=test_num_samples,
            batch_size=64,
            resample=False,
        )
    )


image_batch_1 = (
    result_batch_1[
        "combined"
    ]
)


image_batch_64 = (
    result_batch_64[
        "combined"
    ]
)


absolute_difference = torch.max(
    torch.abs(
        image_batch_1
        - image_batch_64
    )
)


relative_difference = (
    absolute_difference
    /
    (
        image_batch_1
        .abs()
        .max()
    )
)


mean_difference = torch.mean(
    torch.abs(
        image_batch_1
        - image_batch_64
    )
)


print(
    "\n--- TEST 2: Batch equivalence ---"
)

print(
    "Max absolute difference:",
    absolute_difference.item()
)

print(
    "Mean absolute difference:",
    mean_difference.item()
)

print(
    "Max relative difference:",
    relative_difference.item()
)


# Float64 should be extremely close.
assert (
    relative_difference.item()
    < 1e-10
), (
    "TEST 2 FAILED: changing illumination batch size "
    "changes the optical result."
)


print(
    "TEST 2 PASSED"
)