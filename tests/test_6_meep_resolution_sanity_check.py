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
# TEST 6
# Meep resolution sanity check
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


resolutions = [
    20,
    30,
]


resolution_results = []


for resolution in resolutions:

    print(
        "\n======================================"
    )

    print(
        "Running Meep resolution:",
        resolution,
        "px/um"
    )

    print(
        "======================================"
    )


    maxwell_solver = MaxwellSolver(
        resolution_per_um=resolution,
        pml_um=0.5,
        air_padding_um=1.0,
        max_estimated_cells=200_000_000,
    )


    result = maxwell_solver.forward(
        delta_n_raw=small_delta_zero,
        voxel_size=validation_voxel_size,
        illumination=single_beam,
        volume=small_sphere,
        distance_after_volume=detector_gap_m,
        num_samples=1,
        batch_size=1,
        resample=False,
    )


    image = result[
        "combined"
    ]


    resolution_results.append(
        {
            "resolution": resolution,
            "image": image.detach().clone(),
            "mean": image.mean().item(),
            "max": image.max().item(),
            "min": image.min().item(),
        }
    )


    print(
        "Shape:",
        tuple(image.shape)
    )

    print(
        "Mean:",
        image.mean().item()
    )

    print(
        "Max:",
        image.max().item()
    )

    print(
        "Min:",
        image.min().item()
    )


# =====================================================
# Compare 20 vs 30
# =====================================================

image_20 = resolution_results[0][
    "image"
]

image_30 = resolution_results[1][
    "image"
]


# Resize lower-resolution result to the 30 px/um grid.
image_20_resized = F.interpolate(
    image_20[
        None,
        None,
    ],
    size=image_30.shape,
    mode="bilinear",
    align_corners=False,
)[0, 0]


# =====================================================
# Absolute convergence metrics
# =====================================================

mean_20 = image_20_resized.mean()

mean_30 = image_30.mean()


max_20 = image_20_resized.max()

max_30 = image_30.max()


relative_mean_change = (
    torch.abs(
        mean_30
        - mean_20
    )
    /
    torch.abs(
        mean_30
    )
)


relative_max_change = (
    torch.abs(
        max_30
        - max_20
    )
    /
    torch.abs(
        max_30
    )
)


# =====================================================
# Normalized spatial comparison
# =====================================================

eps = torch.finfo(
    image_30.dtype
).eps


image_20_norm = (
    image_20_resized
    /
    (
        image_20_resized.max()
        + eps
    )
)


image_30_norm = (
    image_30
    /
    (
        image_30.max()
        + eps
    )
)


normalized_mse = torch.mean(
    (
        image_20_norm
        - image_30_norm
    ) ** 2
)


cosine_similarity = (
    F.cosine_similarity(
        image_20_norm.flatten(),
        image_30_norm.flatten(),
        dim=0,
    )
)


print(
    "\n--- TEST 6: Meep resolution convergence ---"
)

print(
    "20 px/um mean:",
    mean_20.item()
)

print(
    "30 px/um mean:",
    mean_30.item()
)

print(
    "Relative mean change:",
    relative_mean_change.item()
)

print()

print(
    "20 px/um max:",
    max_20.item()
)

print(
    "30 px/um max:",
    max_30.item()
)

print(
    "Relative max change:",
    relative_max_change.item()
)

print()

print(
    "Normalized MSE:",
    normalized_mse.item()
)

print(
    "Cosine similarity:",
    cosine_similarity.item()
)