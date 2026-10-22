
"""
TEST 11

Analytical cylinder with an off-center through-hole
versus an independently generated STL representation.

Tests:
1. Geometry dimensions
2. Voxel occupancy agreement
3. Cavity preservation
4. Optical irradiance agreement
"""

from pathlib import Path

import torch

from optics.volume import ImportedMesh
from optics.illumination import Sunlight
from optics.solar_sampler import SolarSampler
from optics.solvers.split_step import SplitStepSolver

from tests.create_test_complex_native import (
    make_native_complex_volume,
    VOXEL_SIZE,
    HOLE_X,
    HOLE_Y,
    HOLE_DIAMETER,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MESH_PATH = (
    PROJECT_ROOT
    / "data"
    / "test_complex_mesh.stl"
)

SPECTRUM_PATH = (
    PROJECT_ROOT
    / "data"
    / "ASTMG173.csv"
)

DEVICE = "cpu"
DTYPE = torch.float64

NUM_SAMPLES = 512
BATCH_SIZE = 64

DISTANCE_AFTER_VOLUME = 1.5


# ============================================================
# Test
# ============================================================

def main():

    print(
        "--- TEST 11: Analytical vs STL Bored Cylinder ---"
    )

    if not MESH_PATH.exists():
        raise FileNotFoundError(
            f"STL not found: {MESH_PATH}\n"
            "Run python -m tests.create_test_complex_mesh"
        )

    # ========================================================
    # 1. Create native analytical geometry
    # ========================================================

    native_volume = make_native_complex_volume(
        voxel_size=VOXEL_SIZE,
        device=DEVICE,
        dtype=DTYPE,
    )

    # ========================================================
    # 2. Import STL geometry
    # ========================================================

    imported_volume = ImportedMesh(
        mesh_path=MESH_PATH,
        voxel_size=VOXEL_SIZE,
        mesh_unit_scale=1.0,
        center_mesh=True,
        fill=True,
        require_watertight=True,
        voxelization_method="center",
        padding_fraction=0.05,
        material="Fused Silica",
        device=DEVICE,
        dtype=DTYPE,
    )

    # ========================================================
    # 3. Compare geometry
    # ========================================================

    native_mask = native_volume.object_mask.bool()
    imported_mask = imported_volume.object_mask.bool()

    print()
    print("--- GEOMETRY COMPARISON ---")

    print(
        "Native shape:",
        tuple(native_mask.shape),
    )

    print(
        "Imported shape:",
        tuple(imported_mask.shape),
    )

    assert native_mask.shape == imported_mask.shape, (
        "Object mask shapes differ."
    )

    assert (
        native_volume.grid_shape
        == imported_volume.grid_shape
    ), "Simulation grid shapes differ."

    intersection = (
        native_mask & imported_mask
    ).sum().item()

    union = (
        native_mask | imported_mask
    ).sum().item()

    different_voxels = (
        native_mask ^ imported_mask
    ).sum().item()

    iou = (
        intersection / union
        if union > 0
        else 1.0
    )

    print(
        "Native occupied voxels:",
        int(native_mask.sum()),
    )

    print(
        "Imported occupied voxels:",
        int(imported_mask.sum()),
    )

    print(
        "Different voxels:",
        int(different_voxels),
    )

    print(
        "Intersection over Union:",
        iou,
    )

    print(
        "STL voxelization volume error:",
        imported_volume.voxelization_volume_error,
    )

    # ========================================================
    # 4. Verify the cavity is preserved
    # ========================================================

    nxy = native_mask.shape[-1]

    axis = (
        torch.arange(
            nxy,
            dtype=DTYPE,
        )
        - (nxy - 1) / 2
    ) * VOXEL_SIZE

    # Nearest voxel to the cavity center
    ix = int(
        torch.argmin(
            torch.abs(axis - HOLE_X)
        )
    )

    iy = int(
        torch.argmin(
            torch.abs(axis - HOLE_Y)
        )
    )

    assert not native_mask[:, iy, ix].any(), (
        "Native cavity axis is filled."
    )

    assert not imported_mask[:, iy, ix].any(), (
        "Imported cavity axis is filled."
    )

    # Check a region well inside the hole,
    # away from the triangulated boundary.
    Y, X = torch.meshgrid(
        axis,
        axis,
        indexing="ij",
    )

    interior_radius = (
        HOLE_DIAMETER / 2
        - 2 * VOXEL_SIZE
    )

    deep_hole = (
        (X - HOLE_X)**2
        + (Y - HOLE_Y)**2
        <= interior_radius**2
    )

    assert not imported_mask[:, deep_hole].any(), (
        "Imported cavity interior contains solid voxels."
    )

    print(
        "Through-hole preserved in both volumes: True"
    )

    # ========================================================
    # 5. Configure sunlight
    # ========================================================

    solar_sampler = SolarSampler(
        spectrum_path=str(SPECTRUM_PATH),
        wavelength_range_nm=(400.0, 700.0),
        solar_radius_deg=0.2666,
        limb_darkening_u=0.6,
        scramble=True,
        seed=42,
        device=DEVICE,
        dtype=DTYPE,
    )

    illumination = Sunlight(
        solar_sampler=solar_sampler,
        irradiance=120.0,
        device=DEVICE,
        dtype=DTYPE,
    )

    # ========================================================
    # 6. Configure solver
    # ========================================================

    solver = SplitStepSolver(
        use_checkpoint=False,
        use_fresnel=True,
    )

    # ========================================================
    # 7. Run both optical simulations
    # ========================================================

    delta_n_native = torch.zeros(
        native_volume.object_shape,
        device=DEVICE,
        dtype=DTYPE,
    )

    delta_n_imported = torch.zeros(
        imported_volume.object_shape,
        device=DEVICE,
        dtype=DTYPE,
    )

    # Reuse the same illumination samples
    illumination.clear_cache()

    with torch.no_grad():

        result_native = solver.forward(
            delta_n_raw=delta_n_native,
            voxel_size=VOXEL_SIZE,
            illumination=illumination,
            volume=native_volume,
            distance_after_volume=DISTANCE_AFTER_VOLUME,
            num_samples=NUM_SAMPLES,
            batch_size=BATCH_SIZE,
            resample=False,
        )

        result_imported = solver.forward(
            delta_n_raw=delta_n_imported,
            voxel_size=VOXEL_SIZE,
            illumination=illumination,
            volume=imported_volume,
            distance_after_volume=DISTANCE_AFTER_VOLUME,
            num_samples=NUM_SAMPLES,
            batch_size=BATCH_SIZE,
            resample=False,
        )

    # ========================================================
    # 8. Compare optical outputs
    # ========================================================

    image_native = result_native["combined"]
    image_imported = result_imported["combined"]

    assert image_native.shape == image_imported.shape, (
        "Detector image shapes differ."
    )

    assert torch.isfinite(image_native).all(), (
        "Native detector image contains invalid values."
    )

    assert torch.isfinite(image_imported).all(), (
        "Imported detector image contains invalid values."
    )

    difference = torch.abs(
        image_native - image_imported
    )

    max_abs_diff = difference.max().item()
    mean_abs_diff = difference.mean().item()

    peak_scale = max(
        image_native.abs().max().item(),
        image_imported.abs().max().item(),
        1e-12,
    )

    max_relative_diff = (
        max_abs_diff / peak_scale
    )

    native_mean = image_native.mean().item()
    imported_mean = image_imported.mean().item()

    print()
    print("--- TEST 11 OPTICAL RESULTS ---")

    print(
        "Detector image shape:",
        tuple(image_native.shape),
    )

    print(
        "Native mean irradiance:",
        native_mean,
    )

    print(
        "Imported mean irradiance:",
        imported_mean,
    )

    print(
        "Maximum absolute difference:",
        max_abs_diff,
    )

    print(
        "Mean absolute difference:",
        mean_abs_diff,
    )

    print(
        "Maximum relative difference:",
        max_relative_diff,
    )

    # ========================================================
    # 9. Summary
    # ========================================================

    print()
    print("--- TEST 11 SUMMARY ---")

    print(
        "Geometric IoU:",
        iou,
    )

    print(
        "Cavity preserved: True"
    )

    print(
        "Optical mean absolute difference:",
        mean_abs_diff,
    )

    print()
    print(
        "TEST 11 COMPLETED: "
        "Review geometry and optical differences above."
    )


if __name__ == "__main__":
    main()
