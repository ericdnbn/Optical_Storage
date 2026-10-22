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
# TEST 3
# Fresnel OFF vs Fresnel ON
# =====================================================

solver_no_fresnel = SplitStepSolver(
    use_checkpoint=False,
    use_fresnel=False,
)


solver_with_fresnel = SplitStepSolver(
    use_checkpoint=False,
    use_fresnel=True,
)


test_num_samples = 512

test_batch_size = 64


illumination.clear_cache()


with torch.no_grad():

    result_no_fresnel = (
        solver_no_fresnel.forward(
            delta_n_raw=delta_n_zero,
            voxel_size=voxel_size,
            illumination=illumination,
            volume=sphere,
            distance_after_volume=distance_after_volume,
            num_samples=test_num_samples,
            batch_size=test_batch_size,
            resample=False,
        )
    )


    result_with_fresnel = (
        solver_with_fresnel.forward(
            delta_n_raw=delta_n_zero,
            voxel_size=voxel_size,
            illumination=illumination,
            volume=sphere,
            distance_after_volume=distance_after_volume,
            num_samples=test_num_samples,
            batch_size=test_batch_size,
            resample=False,
        )
    )


I_no_fresnel = (
    result_no_fresnel[
        "combined"
    ]
)


I_with_fresnel = (
    result_with_fresnel[
        "combined"
    ]
)


# =====================================================
# Integrated power
# =====================================================

pixel_area_m2 = (
    voxel_size ** 2
)


P_no_fresnel = (
    I_no_fresnel.sum()
    * pixel_area_m2
)


P_with_fresnel = (
    I_with_fresnel.sum()
    * pixel_area_m2
)


transmission_ratio = (
    P_with_fresnel
    / P_no_fresnel
)


fresnel_loss_fraction = (
    1.0
    - transmission_ratio
)


print(
    "\n--- TEST 3: Fresnel power effect ---"
)

print(
    "Power without Fresnel:",
    P_no_fresnel.item(),
    "W"
)

print(
    "Power with Fresnel:",
    P_with_fresnel.item(),
    "W"
)

print(
    "Transmission ratio:",
    transmission_ratio.item()
)

print(
    "Forward power removed:",
    fresnel_loss_fraction.item()
)

print(
    "Forward power removed (%):",
    100.0
    * fresnel_loss_fraction.item()
)


# =====================================================
# Intensity statistics
# =====================================================

print()

print(
    "Mean intensity without Fresnel:",
    I_no_fresnel.mean().item()
)

print(
    "Mean intensity with Fresnel:",
    I_with_fresnel.mean().item()
)

print(
    "Max intensity without Fresnel:",
    I_no_fresnel.max().item()
)

print(
    "Max intensity with Fresnel:",
    I_with_fresnel.max().item()
)


# =====================================================
# Difference image
# =====================================================

difference_map = torch.abs(
    I_no_fresnel
    - I_with_fresnel
)


print()

print(
    "Mean absolute image difference:",
    difference_map.mean().item()
)

print(
    "Maximum image difference:",
    difference_map.max().item()
)


assert (
    P_with_fresnel
    < P_no_fresnel
), (
    "TEST 3 FAILED: Fresnel-enabled solver did not "
    "reduce transmitted forward power."
)


print(
    "TEST 3 PASSED"
)

# =====================================================
# TEST 3 visualization
# =====================================================

plt.figure()

plt.imshow(
    I_no_fresnel
    .detach()
    .cpu()
    .numpy()
)

plt.title(
    "Sphere — Fresnel Disabled"
)

plt.colorbar(
    label="W/m²"
)

plt.show()


plt.figure()

plt.imshow(
    I_with_fresnel
    .detach()
    .cpu()
    .numpy()
)

plt.title(
    "Sphere — Fresnel Enabled"
)

plt.colorbar(
    label="W/m²"
)

plt.show()


plt.figure()

plt.imshow(
    difference_map
    .detach()
    .cpu()
    .numpy()
)

plt.title(
    "|Fresnel OFF - Fresnel ON|"
)

plt.colorbar(
    label="W/m²"
)

plt.show()

print(
    "TEST 3 COMPLETE"
)