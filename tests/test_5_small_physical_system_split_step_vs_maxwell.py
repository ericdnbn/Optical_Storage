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
# TEST 5
# Small physical system for Split-Step vs Maxwell
# =====================================================

validation_device = torch.device(
    "cpu"
)

validation_dtype = torch.float64


validation_wavelength = (
    532e-9
)


validation_diameter = (
    4e-6
)


validation_voxel_size = (
    50e-9
)


validation_irradiance = (
    1.0
)


small_sphere = Sphere(
    diameter=validation_diameter,
    voxel_size=validation_voxel_size,
    padding_fraction=0.15,
    device=validation_device,
)


small_delta_zero = torch.zeros(
    small_sphere.object_shape,
    dtype=small_sphere.dtype,
    device=small_sphere.device,
)


single_beam = SingleBeamIllumination(
    wavelength=validation_wavelength,
    theta_x=0.0,
    theta_y=0.0,
    irradiance=validation_irradiance,
    device=validation_device,
    dtype=validation_dtype,
)


print(
    "Small sphere grid:",
    small_sphere.grid_shape
)

print(
    "Small sphere object:",
    small_sphere.object_shape
)


# =====================================================
# Split-step validation simulation
# =====================================================

split_validation_solver = (
    SplitStepSolver(
        use_checkpoint=False,
        use_fresnel=True,
    )
)


# Detector gap after end of computational volume.
detector_gap_m = (
    0.5e-6
)


with torch.no_grad():

    split_result = (
        split_validation_solver.forward(
            delta_n_raw=small_delta_zero,
            voxel_size=validation_voxel_size,
            illumination=single_beam,
            volume=small_sphere,
            distance_after_volume=detector_gap_m,
            num_samples=1,
            batch_size=1,
            resample=False,
        )
    )


split_image = (
    split_result[
        "combined"
    ]
)


print(
    "\nSplit-step result:"
)

print(
    "Shape:",
    tuple(split_image.shape)
)

print(
    "Mean:",
    split_image.mean().item()
)

print(
    "Max:",
    split_image.max().item()
)

print(
    "Min:",
    split_image.min().item()
)


# =====================================================
# Maxwell / Meep validation simulation
# =====================================================

maxwell_solver = MaxwellSolver(
    resolution_per_um=20,
    pml_um=0.5,
    air_padding_um=1.0,
    max_estimated_cells=100_000_000,
)


maxwell_result = (
    maxwell_solver.forward(
        delta_n_raw=small_delta_zero,
        voxel_size=validation_voxel_size,
        illumination=single_beam,
        volume=small_sphere,
        distance_after_volume=detector_gap_m,
        num_samples=1,
        batch_size=1,
        resample=False,
    )
)


maxwell_image = (
    maxwell_result[
        "combined"
    ]
)


print(
    "\nMaxwell result:"
)

print(
    "Shape:",
    tuple(maxwell_image.shape)
)

print(
    "Mean:",
    maxwell_image.mean().item()
)

print(
    "Max:",
    maxwell_image.max().item()
)

print(
    "Min:",
    maxwell_image.min().item()
)



# =====================================================
# Match detector resolutions
# =====================================================

if (
    split_image.shape
    != maxwell_image.shape
):

    split_compare = F.interpolate(
        split_image[
            None,
            None,
        ],
        size=maxwell_image.shape,
        mode="bilinear",
        align_corners=False,
    )[0, 0]

else:

    split_compare = (
        split_image
    )


print(
    "Comparison shape:",
    tuple(split_compare.shape)
)


# =====================================================
# Absolute irradiance comparison
# =====================================================

print(
    "\n--- TEST 5: Absolute irradiance ---"
)

print(
    "Split-step mean:",
    split_compare.mean().item()
)

print(
    "Maxwell mean:",
    maxwell_image.mean().item()
)

print(
    "Split-step max:",
    split_compare.max().item()
)

print(
    "Maxwell max:",
    maxwell_image.max().item()
)


mean_ratio = (
    split_compare.mean()
    / maxwell_image.mean()
)


print(
    "Mean irradiance ratio "
    "(Split / Maxwell):",
    mean_ratio.item()
)


# =====================================================
# Normalized spatial-pattern comparison
# =====================================================

eps = torch.finfo(
    split_compare.dtype
).eps


split_normalized = (
    split_compare
    /
    (
        split_compare.max()
        + eps
    )
)


maxwell_normalized = (
    maxwell_image
    /
    (
        maxwell_image.max()
        + eps
    )
)


normalized_mse = torch.mean(
    (
        split_normalized
        - maxwell_normalized
    ) ** 2
)


cosine_similarity = (
    F.cosine_similarity(
        split_normalized.flatten(),
        maxwell_normalized.flatten(),
        dim=0,
    )
)


print(
    "\n--- TEST 5: Spatial pattern ---"
)

print(
    "Normalized MSE:",
    normalized_mse.item()
)

print(
    "Cosine similarity:",
    cosine_similarity.item()
)


# =====================================================
# Split-step image
# =====================================================

plt.figure()

plt.imshow(
    split_compare
    .detach()
    .cpu()
    .numpy()
)

plt.title(
    "Split-Step Detector Irradiance"
)

plt.colorbar(
    label="W/m²"
)

plt.show()


# =====================================================
# Maxwell image
# =====================================================

plt.figure()

plt.imshow(
    maxwell_image
    .detach()
    .cpu()
    .numpy()
)

plt.title(
    "Maxwell / Meep Detector Irradiance"
)

plt.colorbar(
    label="W/m²"
)

plt.show()


# =====================================================
# Normalized split-step
# =====================================================

plt.figure()

plt.imshow(
    split_normalized
    .detach()
    .cpu()
    .numpy()
)

plt.title(
    "Split-Step — Normalized"
)

plt.colorbar()

plt.show()


# =====================================================
# Normalized Maxwell
# =====================================================

plt.figure()

plt.imshow(
    maxwell_normalized
    .detach()
    .cpu()
    .numpy()
)

plt.title(
    "Maxwell — Normalized"
)

plt.colorbar()

plt.show()


# =====================================================
# Difference
# =====================================================

normalized_difference = (
    torch.abs(
        split_normalized
        - maxwell_normalized
    )
)


plt.figure()

plt.imshow(
    normalized_difference
    .detach()
    .cpu()
    .numpy()
)

plt.title(
    "|Normalized Split-Step - Maxwell|"
)

plt.colorbar()

plt.show()

print(
    "TEST 5 COMPLETE"
)