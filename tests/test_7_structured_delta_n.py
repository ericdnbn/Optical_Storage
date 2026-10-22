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
# TEST 7
# Structured delta_n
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
# Structured refractive-index perturbation
# =====================================================

Nz_obj, Ny_obj, Nx_obj = (
    small_sphere.object_shape
)


dtype = small_sphere.dtype
device = small_sphere.device


x = (
    torch.arange(
        Nx_obj,
        dtype=dtype,
        device=device,
    )
    - (Nx_obj - 1) / 2
) * validation_voxel_size


y = (
    torch.arange(
        Ny_obj,
        dtype=dtype,
        device=device,
    )
    - (Ny_obj - 1) / 2
) * validation_voxel_size


z = (
    torch.arange(
        Nz_obj,
        dtype=dtype,
        device=device,
    )
    - (Nz_obj - 1) / 2
) * validation_voxel_size


Z, Y, X = torch.meshgrid(
    z,
    y,
    x,
    indexing="ij",
)


delta_n_amplitude = (
    5e-4
)


period_x = (
    1.5e-6
)


period_y = (
    1.5e-6
)


structured_delta_n = (
    delta_n_amplitude
    * torch.sin(
        2.0
        * torch.pi
        * X
        / period_x
    )
    * torch.sin(
        2.0
        * torch.pi
        * Y
        / period_y
    )
)


# Only keep structure physically inside the sphere.
structured_delta_n = (
    structured_delta_n
    * small_sphere.object_mask
)


print(
    "Structured delta_n min:",
    structured_delta_n.min().item()
)

print(
    "Structured delta_n max:",
    structured_delta_n.max().item()
)

print(
    "Structured delta_n mean:",
    structured_delta_n.mean().item()
)


# =====================================================
# Split-step comparison
# =====================================================

split_solver = SplitStepSolver(
    use_checkpoint=False,
    use_fresnel=True,
)


with torch.no_grad():

    split_base = split_solver.forward(
        delta_n_raw=small_delta_zero,
        voxel_size=validation_voxel_size,
        illumination=single_beam,
        volume=small_sphere,
        distance_after_volume=detector_gap_m,
        num_samples=1,
        batch_size=1,
        resample=False,
    )


    split_modified = split_solver.forward(
        delta_n_raw=structured_delta_n,
        voxel_size=validation_voxel_size,
        illumination=single_beam,
        volume=small_sphere,
        distance_after_volume=detector_gap_m,
        num_samples=1,
        batch_size=1,
        resample=False,
    )


split_base_image = (
    split_base[
        "combined"
    ]
)


split_modified_image = (
    split_modified[
        "combined"
    ]
)


split_response = (
    split_modified_image
    - split_base_image
)


print(
    "\n--- Split-step response ---"
)

print(
    "Base mean:",
    split_base_image.mean().item()
)

print(
    "Modified mean:",
    split_modified_image.mean().item()
)

print(
    "Response mean:",
    split_response.mean().item()
)

print(
    "Response max abs:",
    split_response.abs().max().item()
)


# =====================================================
# Maxwell comparison
# =====================================================

maxwell_solver = MaxwellSolver(
    resolution_per_um=30,
    pml_um=0.5,
    air_padding_um=1.0,
    max_estimated_cells=200_000_000,
)


maxwell_base = maxwell_solver.forward(
    delta_n_raw=small_delta_zero,
    voxel_size=validation_voxel_size,
    illumination=single_beam,
    volume=small_sphere,
    distance_after_volume=detector_gap_m,
    num_samples=1,
    batch_size=1,
    resample=False,
)


maxwell_modified = maxwell_solver.forward(
    delta_n_raw=structured_delta_n,
    voxel_size=validation_voxel_size,
    illumination=single_beam,
    volume=small_sphere,
    distance_after_volume=detector_gap_m,
    num_samples=1,
    batch_size=1,
    resample=False,
)


maxwell_base_image = (
    maxwell_base[
        "combined"
    ]
)


maxwell_modified_image = (
    maxwell_modified[
        "combined"
    ]
)


maxwell_response = (
    maxwell_modified_image
    - maxwell_base_image
)


print(
    "\n--- Maxwell response ---"
)

print(
    "Base mean:",
    maxwell_base_image.mean().item()
)

print(
    "Modified mean:",
    maxwell_modified_image.mean().item()
)

print(
    "Response mean:",
    maxwell_response.mean().item()
)

print(
    "Response max abs:",
    maxwell_response.abs().max().item()
)


# =====================================================
# Match response-map resolutions
# =====================================================

if (
    split_response.shape
    != maxwell_response.shape
):

    split_response_compare = F.interpolate(
        split_response[
            None,
            None,
        ],
        size=maxwell_response.shape,
        mode="bilinear",
        align_corners=False,
    )[0, 0]

else:

    split_response_compare = (
        split_response
    )


# =====================================================
# Response magnitude comparison
# =====================================================

split_response_rms = torch.sqrt(
    torch.mean(
        split_response_compare**2
    )
)


maxwell_response_rms = torch.sqrt(
    torch.mean(
        maxwell_response**2
    )
)


response_rms_ratio = (
    split_response_rms
    /
    maxwell_response_rms
)


print(
    "\n--- TEST 7: Structured delta_n response ---"
)

print(
    "Split response RMS:",
    split_response_rms.item()
)

print(
    "Maxwell response RMS:",
    maxwell_response_rms.item()
)

print(
    "Response RMS ratio "
    "(Split / Maxwell):",
    response_rms_ratio.item()
)


# =====================================================
# Signed response pattern comparison
# =====================================================

split_flat = (
    split_response_compare
    .flatten()
)


maxwell_flat = (
    maxwell_response
    .flatten()
)


response_cosine = (
    F.cosine_similarity(
        split_flat,
        maxwell_flat,
        dim=0,
    )
)


response_mse = torch.mean(
    (
        split_response_compare
        - maxwell_response
    ) ** 2
)


normalized_split_response = (
    split_response_compare
    /
    (
        torch.linalg.vector_norm(
            split_response_compare
        )
        + 1e-15
    )
)


normalized_maxwell_response = (
    maxwell_response
    /
    (
        torch.linalg.vector_norm(
            maxwell_response
        )
        + 1e-15
    )
)


normalized_response_mse = torch.mean(
    (
        normalized_split_response
        - normalized_maxwell_response
    ) ** 2
)


print()

print(
    "Response cosine similarity:",
    response_cosine.item()
)

print(
    "Absolute response MSE:",
    response_mse.item()
)

print(
    "Normalized response MSE:",
    normalized_response_mse.item()
)


# =====================================================
# TEST 7 visualization
# =====================================================

response_limit = max(
    split_response_compare
    .abs()
    .max()
    .item(),

    maxwell_response
    .abs()
    .max()
    .item(),
)


plt.figure()

plt.imshow(
    split_response_compare
    .detach()
    .cpu()
    .numpy(),
    vmin=-response_limit,
    vmax=response_limit,
)

plt.title(
    "Split-Step Response to Structured Delta n"
)

plt.colorbar(
    label="Delta W/m²"
)

plt.show()


plt.figure()

plt.imshow(
    maxwell_response
    .detach()
    .cpu()
    .numpy(),
    vmin=-response_limit,
    vmax=response_limit,
)

plt.title(
    "Maxwell Response to Structured Delta n"
)

plt.colorbar(
    label="Delta W/m²"
)

plt.show()


response_difference = (
    split_response_compare
    - maxwell_response
)


plt.figure()

plt.imshow(
    response_difference
    .detach()
    .cpu()
    .numpy()
)

plt.title(
    "Split-Step Response - Maxwell Response"
)

plt.colorbar(
    label="Delta W/m²"
)

plt.show()