
"""
Analytical reference geometry:
A solid cylinder with an off-axis cylindrical through-hole.
"""

import math
import torch

from optics.volume import Volume


# ============================================================
# Geometry configuration
# ============================================================

OUTER_DIAMETER = 500e-6
HEIGHT = 500e-6

HOLE_DIAMETER = 120e-6
HOLE_X = 100e-6
HOLE_Y = -50e-6

VOXEL_SIZE = 8e-6


# ============================================================
# Construct analytical geometry
# ============================================================

def make_native_complex_volume(
    voxel_size=VOXEL_SIZE,
    device="cpu",
    dtype=torch.float64,
):

    # Determine grid dimensions
    nxy = math.ceil(
        OUTER_DIAMETER / voxel_size
    )

    nz = math.ceil(
        HEIGHT / voxel_size
    )

    # Centered transverse coordinates
    xy = (
        torch.arange(
            nxy,
            device=device,
            dtype=dtype,
        )
        - (nxy - 1) / 2
    ) * voxel_size

    Y, X = torch.meshgrid(
        xy,
        xy,
        indexing="ij",
    )

    # ========================================================
    # Outer cylinder
    # ========================================================

    outer_radius = OUTER_DIAMETER / 2

    outer_mask = (
        X**2 + Y**2
        <= outer_radius**2
    )

    # ========================================================
    # Off-center cylindrical cavity
    # ========================================================

    hole_radius = HOLE_DIAMETER / 2

    cavity_mask = (
        (X - HOLE_X)**2
        + (Y - HOLE_Y)**2
        < hole_radius**2
    )

    # ========================================================
    # Boolean subtraction
    #
    # Solid = outer cylinder minus cavity
    # ========================================================

    transverse_mask = (
        outer_mask & ~cavity_mask
    )

    # Extrude along the z-axis
    object_mask = (
        transverse_mask
        .unsqueeze(0)
        .expand(nz, -1, -1)
        .clone()
    )

    # ========================================================
    # Initialize optical volume
    # ========================================================

    volume = Volume(
        voxel_size=voxel_size,
        object_mask=object_mask,
        padding_fraction=0.05,
        material="Fused Silica",
        device=device,
        dtype=dtype,
    )

    return volume


# ============================================================
# Standalone execution
# ============================================================

if __name__ == "__main__":

    volume = make_native_complex_volume()

    print("--- Native Complex Geometry ---")

    print(
        "Object shape:",
        tuple(volume.object_mask.shape),
    )

    print(
        "Occupied voxels:",
        int(volume.object_mask.sum()),
    )

    print(
        "Simulation grid:",
        volume.grid_shape,
    )
