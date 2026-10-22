import torch
from pathlib import Path

from optics.volume import Cylinder, ImportedMesh
from optics.illumination import Sunlight
from optics.solar_sampler import SolarSampler
from optics.solvers.split_step import SplitStepSolver


# ============================================================
# TEST 10: Native Cylinder vs Imported STL Cylinder
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MESH_PATH = PROJECT_ROOT / "data" / "test_cylinder.stl"
SPECTRUM_PATH = PROJECT_ROOT / "data" / "ASTMG173.csv"

DIAMETER = 500e-6
HEIGHT = 500e-6
VOXEL_SIZE = 8e-6

DISTANCE_AFTER_VOLUME = 1.5

DEVICE = "cpu"
DTYPE = torch.float64

NUM_SAMPLES = 512
BATCH_SIZE = 64

print("--- TEST 10: Cylinder vs ImportedMesh ---")


# ============================================================
# 1. Construct geometries
# ============================================================

native_cylinder = Cylinder(
    diameter=DIAMETER,
    height=HEIGHT,
    voxel_size=VOXEL_SIZE,
    padding_fraction=0.05,
    material="Fused Silica",
    device=DEVICE,
    dtype=DTYPE,
)

mesh_cylinder = ImportedMesh(
    mesh_path=MESH_PATH,
    voxel_size=VOXEL_SIZE,
    mesh_unit_scale=1.0,
    center_mesh=True,
    fill=True,
    require_watertight=True,
    padding_fraction=0.05,
    material="Fused Silica",
    device=DEVICE,
    dtype=DTYPE,
)


# ============================================================
# 2. Compare voxel masks
# ============================================================

native_mask = native_cylinder.object_mask.bool()
mesh_mask = mesh_cylinder.object_mask.bool()

print("Native shape:", tuple(native_mask.shape))
print("Mesh shape:", tuple(mesh_mask.shape))

print("Native occupied voxels:", int(native_mask.sum()))
print("Mesh occupied voxels:", int(mesh_mask.sum()))

print("STL extents [m]:", mesh_cylinder.mesh_extents_m)
print(
    "STL voxelization volume error:",
    mesh_cylinder.voxelization_volume_error,
)

# Direct voxel comparison requires equal array shapes and
# corresponding physical voxel centers.
if native_mask.shape != mesh_mask.shape:
    raise AssertionError(
        "Mask shapes differ. Align their physical grids "
        "before comparing voxel occupancy."
    )

intersection = int((native_mask & mesh_mask).sum())
union = int((native_mask | mesh_mask).sum())
different_voxels = int((native_mask ^ mesh_mask).sum())

iou = intersection / union if union else 1.0

print()
print("Different voxels:", different_voxels)
print("Intersection over Union:", iou)


# ============================================================
# 3. Configure sunlight
# ============================================================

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


# ============================================================
# 4. Initialize solver
# ============================================================

solver = SplitStepSolver(
    use_checkpoint=False,
    use_fresnel=True,
)


# ============================================================
# 5. Run optical simulations
# ============================================================

delta_n_native = torch.zeros(
    native_cylinder.object_shape,
    device=DEVICE,
    dtype=DTYPE,
)

delta_n_mesh = torch.zeros(
    mesh_cylinder.object_shape,
    device=DEVICE,
    dtype=DTYPE,
)

illumination.clear_cache()

with torch.no_grad():

    result_native = solver.forward(
        delta_n_raw=delta_n_native,
        voxel_size=VOXEL_SIZE,
        illumination=illumination,
        volume=native_cylinder,
        distance_after_volume=DISTANCE_AFTER_VOLUME,
        num_samples=NUM_SAMPLES,
        batch_size=BATCH_SIZE,
        resample=False,
    )

    result_mesh = solver.forward(
        delta_n_raw=delta_n_mesh,
        voxel_size=VOXEL_SIZE,
        illumination=illumination,
        volume=mesh_cylinder,
        distance_after_volume=DISTANCE_AFTER_VOLUME,
        num_samples=NUM_SAMPLES,
        batch_size=BATCH_SIZE,
        resample=False,
    )


# ============================================================
# 6. Compare detector irradiance
# ============================================================

I_native = result_native["combined"]
I_mesh = result_mesh["combined"]

if I_native.shape != I_mesh.shape:
    raise AssertionError(
        "Detector image shapes differ."
    )

assert torch.isfinite(I_native).all()
assert torch.isfinite(I_mesh).all()

difference = torch.abs(I_native - I_mesh)

max_abs_diff = difference.max().item()
mean_abs_diff = difference.mean().item()

scale = max(
    I_native.abs().max().item(),
    I_mesh.abs().max().item(),
    1e-12,
)

relative_difference = max_abs_diff / scale

print()
print("--- TEST 10 OPTICAL RESULTS ---")

print("Native mean irradiance:", I_native.mean().item())
print("Mesh mean irradiance:", I_mesh.mean().item())
print("Maximum absolute difference:", max_abs_diff)
print("Mean absolute difference:", mean_abs_diff)
print("Maximum relative difference:", relative_difference)


# ============================================================
# 7. Diagnostic summary
# ============================================================

print()
print("--- TEST 10 SUMMARY ---")

if different_voxels == 0:
    print("Exact voxel-mask match.")
else:
    print("Voxel masks differ; inspect boundary discrepancies.")

if torch.allclose(
    I_native,
    I_mesh,
    rtol=1e-6,
    atol=1e-6,
):
    print("Optical outputs numerically equivalent.")
else:
    print(
        "Optical outputs differ; compare geometry alignment "
        "and boundary discretization."
    )