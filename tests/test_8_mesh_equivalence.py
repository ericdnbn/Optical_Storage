import torch
from pathlib import Path

from optics.volume import Cube, ImportedMesh


# ============================================================
# TEST 7: Native Cube vs ImportedMesh voxel-mask equivalence
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MESH_PATH = PROJECT_ROOT / "data" / "test_cube.stl"

CUBE_SIZE = 500e-6
VOXEL_SIZE = 8e-6

print("--- TEST 7: Cube vs ImportedMesh ---")


# ============================================================
# 1. Construct both volumes
# ============================================================

native_cube = Cube(
    side_length=CUBE_SIZE,
    voxel_size=VOXEL_SIZE,
    padding_fraction=0.05,
    material="Fused Silica",
)

mesh_cube = ImportedMesh(
    mesh_path=MESH_PATH,
    voxel_size=VOXEL_SIZE,
    mesh_unit_scale=1.0,
    center_mesh=True,
    fill=True,
    require_watertight=True,
    padding_fraction=0.05,
    material="Fused Silica",
)


# ============================================================
# 2. Extract occupancy masks
# ============================================================

native_mask = native_cube.object_mask.bool()
mesh_mask = mesh_cube.object_mask.bool()

print("Native mask shape:", tuple(native_mask.shape))
print("Mesh mask shape:", tuple(mesh_mask.shape))

print("Native occupied voxels:", int(native_mask.sum()))
print("Mesh occupied voxels:", int(mesh_mask.sum()))

print()
print("Mesh physical extents [m]:", mesh_cube.mesh_extents_m)
print("Mesh volume [m³]:", mesh_cube.mesh_volume_m3)
print(
    "Voxelization volume error:",
    mesh_cube.voxelization_volume_error,
)


# ============================================================
# 3. Compare occupancy counts and shapes
# ============================================================

native_count = int(native_mask.sum())
mesh_count = int(mesh_mask.sum())

relative_count_difference = (
    abs(native_count - mesh_count)
    / max(native_count, 1)
)

print()
print(
    "Relative occupied-voxel count difference:",
    relative_count_difference,
)


# ============================================================
# 4. Compare voxel masks
# ============================================================

if native_mask.shape == mesh_mask.shape:

    difference = native_mask ^ mesh_mask

    different_voxels = int(difference.sum())

    intersection = int(
        (native_mask & mesh_mask).sum()
    )

    union = int(
        (native_mask | mesh_mask).sum()
    )

    iou = (
        intersection / union
        if union > 0
        else 1.0
    )

    print("Different voxels:", different_voxels)
    print("Intersection over Union:", iou)

else:

    print()
    print(
        "Mask shapes differ; direct voxel comparison "
        "requires alignment to a common physical grid."
    )

    different_voxels = None
    iou = None


# ============================================================
# 5. Diagnostic results
# ============================================================

print()
print("--- TEST 7 RESULTS ---")

if different_voxels == 0:

    print("Exact voxel-mask match.")

elif iou is not None:

    print(
        "Masks differ. Inspect voxelization boundaries "
        "and coordinate alignment."
    )

else:

    print(
        "Masks have different shapes. "
        "Compare their physical grid coordinates."
    )