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
# TEST 1
# Analytical Fresnel sanity check
# =====================================================

n_air = 1.0

n_glass = float(
    sphere.base_index
)


cos_theta_i = torch.tensor(
    1.0,
    dtype=torch.float64,
    device=device,
)


T_calculated = (
    fresnel_unpolarized_transmission(
        n1=n_air,
        n2=n_glass,
        cos_theta_i=cos_theta_i,
    )
)


R_calculated = (
    1.0
    - T_calculated
)


R_analytical = (
    (
        n_air
        - n_glass
    )
    /
    (
        n_air
        + n_glass
    )
) ** 2


T_analytical = (
    1.0
    - R_analytical
)


difference = abs(
    R_calculated.item()
    - R_analytical
)


print(
    "\n--- TEST 1: Normal-incidence Fresnel ---"
)

print(
    "n_air:",
    n_air
)

print(
    "n_glass:",
    n_glass
)

print(
    "Calculated reflection:",
    R_calculated.item()
)

print(
    "Analytical reflection:",
    R_analytical
)

print(
    "Calculated transmission:",
    T_calculated.item()
)

print(
    "Analytical transmission:",
    T_analytical
)

print(
    "Absolute difference:",
    difference
)


# -----------------------------------------------------
# Two interfaces, assuming independent forward
# transmission and ignoring internal reflections.
# -----------------------------------------------------

T_two_surfaces = (
    T_calculated.item() ** 2
)


print(
    "Approx two-surface normal-incidence transmission:",
    T_two_surfaces
)


# -----------------------------------------------------
# Pass/fail
# -----------------------------------------------------

tolerance = 1e-12

assert difference < tolerance, (
    "TEST 1 FAILED: Fresnel function does not match "
    "normal-incidence analytical result."
)

print(
    "TEST 1 PASSED"
)



# =====================================================
# TEST 1B
# Fresnel transmission versus incident angle
# =====================================================

angles_deg = torch.tensor(
    [
        0.0,
        15.0,
        30.0,
        45.0,
        60.0,
        75.0,
        85.0,
    ],
    dtype=torch.float64,
    device=device,
)


angles_rad = torch.deg2rad(
    angles_deg
)


cos_angles = torch.cos(
    angles_rad
)


T_angles = (
    fresnel_unpolarized_transmission(
        n1=n_air,
        n2=n_glass,
        cos_theta_i=cos_angles,
    )
)


R_angles = (
    1.0
    - T_angles
)


print(
    "\n--- TEST 1B: Angular Fresnel response ---"
)


for angle, R, T in zip(
    angles_deg,
    R_angles,
    T_angles,
):

    print(
        f"{angle.item():6.1f} deg | "
        f"R = {R.item():.6f} | "
        f"T = {T.item():.6f}"
    )


plt.figure()

plt.plot(
    angles_deg.detach().cpu().numpy(),
    R_angles.detach().cpu().numpy(),
    marker="o",
)

plt.xlabel(
    "Incident angle (degrees)"
)

plt.ylabel(
    "Reflected power fraction"
)

plt.title(
    "Air → Fused Silica Fresnel Reflection"
)

plt.grid()

plt.show()


# =====================================================
# TEST 1C
# Generic geometry normal regression
#
# Compare SDF-derived surface normals against exact
# analytical normals for a sphere.
# =====================================================

import torch

from optics.solvers.split_step import (
    embed_mask_in_grid,
    build_boundary_masks,
    build_surface_normal_volume,
)


torch.set_default_dtype(
    torch.float64
)


# =====================================================
# Build generic geometry representation
# =====================================================

grid_mask = embed_mask_in_grid(
    sphere
)


(
    entry_masks,
    exit_masks,
) = build_boundary_masks(
    grid_mask
)


(
    surface_normals,
    signed_distance,
    smoothed_signed_distance,
) = build_surface_normal_volume(
    grid_mask=grid_mask,
    voxel_size=voxel_size,
    smoothing_sigma_voxels=1.0,
)


print(
    "--- TEST 1C: Generic surface-normal regression ---"
)

print(
    "Grid shape:",
    tuple(grid_mask.shape)
)

print(
    "Surface-normal shape:",
    tuple(surface_normals.shape)
)

print(
    "Entry boundary voxels:",
    entry_masks.sum().item()
)

print(
    "Exit boundary voxels:",
    exit_masks.sum().item()
)


# =====================================================
# Construct exact analytical sphere normals
#
# Coordinate convention:
#
#     tensor = [z, y, x]
#
# Sphere centered at origin.
# =====================================================

Nz, Ny, Nx = (
    sphere.grid_shape
)


x = (
    torch.arange(
        Nx,
        dtype=sphere.dtype,
        device=sphere.device,
    )
    - (Nx - 1) / 2.0
) * voxel_size


y = (
    torch.arange(
        Ny,
        dtype=sphere.dtype,
        device=sphere.device,
    )
    - (Ny - 1) / 2.0
) * voxel_size


z = (
    torch.arange(
        Nz,
        dtype=sphere.dtype,
        device=sphere.device,
    )
    - (Nz - 1) / 2.0
) * voxel_size


Z, Y, X = torch.meshgrid(
    z,
    y,
    x,
    indexing="ij",
)


R = (
    sphere.diameter
    / 2.0
)


radius = torch.sqrt(
    X**2
    + Y**2
    + Z**2
)


# Avoid division by zero at origin.
eps = torch.finfo(
    sphere.dtype
).eps


analytic_nx = (
    X
    / (
        radius
        + eps
    )
)


analytic_ny = (
    Y
    / (
        radius
        + eps
    )
)


analytic_nz = (
    Z
    / (
        radius
        + eps
    )
)


analytic_normals = torch.stack(
    (
        analytic_nx,
        analytic_ny,
        analytic_nz,
    ),
    dim=0,
)


# =====================================================
# Only compare actual forward-facing boundaries
# detected by the solver.
# =====================================================

boundary_mask = (
    entry_masks
    | exit_masks
)


generic_boundary_normals = (
    surface_normals[
        :,
        boundary_mask,
    ]
)


analytic_boundary_normals = (
    analytic_normals[
        :,
        boundary_mask,
    ]
)


# =====================================================
# Renormalize both before comparison.
#
# Analytical values are evaluated at voxel centers,
# which are slightly inside the mathematical sphere,
# so this ensures we're comparing direction only.
# =====================================================

generic_norm = torch.linalg.vector_norm(
    generic_boundary_normals,
    dim=0,
)


analytic_norm = torch.linalg.vector_norm(
    analytic_boundary_normals,
    dim=0,
)


valid = (
    (generic_norm > 1e-12)
    & (analytic_norm > 1e-12)
)


generic_unit = (
    generic_boundary_normals[
        :,
        valid,
    ]
    /
    generic_norm[
        valid
    ][None]
)


analytic_unit = (
    analytic_boundary_normals[
        :,
        valid,
    ]
    /
    analytic_norm[
        valid
    ][None]
)


# =====================================================
# Dot product
#
# For unit vectors:
#
#     dot = cos(angle error)
#
# 1.0 = perfect agreement.
# =====================================================

dot = torch.sum(
    generic_unit
    * analytic_unit,
    dim=0,
)


dot = torch.clamp(
    dot,
    min=-1.0,
    max=1.0,
)


angle_error_rad = torch.acos(
    dot
)


angle_error_deg = torch.rad2deg(
    angle_error_rad
)


# =====================================================
# Separate entry and exit statistics
# =====================================================

entry_selection = entry_masks[
    boundary_mask
][
    valid
]


exit_selection = exit_masks[
    boundary_mask
][
    valid
]


entry_angles = angle_error_deg[
    entry_selection
]


exit_angles = angle_error_deg[
    exit_selection
]


# =====================================================
# Summary
# =====================================================

print()

print(
    "Valid boundary normals:",
    valid.sum().item()
)


print()

print(
    "--- All boundaries ---"
)

print(
    "Mean angular error:",
    angle_error_deg.mean().item(),
    "deg"
)

print(
    "Median angular error:",
    angle_error_deg.median().item(),
    "deg"
)

print(
    "95th percentile angular error:",
    torch.quantile(
        angle_error_deg,
        0.95,
    ).item(),
    "deg"
)

print(
    "Maximum angular error:",
    angle_error_deg.max().item(),
    "deg"
)

print(
    "Mean normal dot product:",
    dot.mean().item()
)


print()

print(
    "--- Entry surface ---"
)

print(
    "Mean angular error:",
    entry_angles.mean().item(),
    "deg"
)

print(
    "95th percentile:",
    torch.quantile(
        entry_angles,
        0.95,
    ).item(),
    "deg"
)


print()

print(
    "--- Exit surface ---"
)

print(
    "Mean angular error:",
    exit_angles.mean().item(),
    "deg"
)

print(
    "95th percentile:",
    torch.quantile(
        exit_angles,
        0.95,
    ).item(),
    "deg"
)


# =====================================================
# Orientation sanity checks
#
# Entry outward normals should generally point toward -z.
# Exit outward normals should generally point toward +z.
# =====================================================

entry_nz = surface_normals[
    2
][
    entry_masks
]


exit_nz = surface_normals[
    2
][
    exit_masks
]


entry_correct_fraction = (
    (
        entry_nz < 0
    )
    .to(
        torch.float64
    )
    .mean()
)


exit_correct_fraction = (
    (
        exit_nz > 0
    )
    .to(
        torch.float64
    )
    .mean()
)


print()

print(
    "--- Orientation ---"
)

print(
    "Entry normals with nz < 0:",
    entry_correct_fraction.item()
)

print(
    "Exit normals with nz > 0:",
    exit_correct_fraction.item()
)


# =====================================================
# Basic pass/fail criteria
#
# Do NOT expect machine precision.
#
# These normals are derived from a voxelized sphere rather
# than the analytical geometry.
# =====================================================

mean_angle = (
    angle_error_deg
    .mean()
    .item()
)


p95_angle = (
    torch.quantile(
        angle_error_deg,
        0.95,
    )
    .item()
)


assert (
    entry_correct_fraction.item()
    > 0.99
), (
    "TEST 1C FAILED: entry normals point in the "
    "wrong z direction."
)


assert (
    exit_correct_fraction.item()
    > 0.99
), (
    "TEST 1C FAILED: exit normals point in the "
    "wrong z direction."
)


assert (
    mean_angle
    < 15.0
), (
    "TEST 1C FAILED: mean SDF normal error is "
    "unexpectedly large."
)


assert (
    p95_angle
    < 30.0
), (
    "TEST 1C FAILED: 95th-percentile SDF normal "
    "error is unexpectedly large."
)


print()

print(
    "TEST 1C PASSED"
)