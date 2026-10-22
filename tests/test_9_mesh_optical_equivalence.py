import torch
from pathlib import Path

from optics.volume import Cube, ImportedMesh
from optics.illumination import Sunlight
from optics.solar_sampler import SolarSampler
from optics.solvers.split_step import SplitStepSolver


# ============================================================
# TEST 9: Native Cube vs ImportedMesh Optical Equivalence
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MESH_PATH = PROJECT_ROOT / "data" / "test_cube.stl"
SPECTRUM_PATH = PROJECT_ROOT / "data" / "ASTMG173.csv"

CUBE_SIZE = 500e-6
VOXEL_SIZE = 8e-6

DISTANCE_AFTER_VOLUME = 1.5

DEVICE = "cpu"
DTYPE = torch.float64

TEST_NUM_SAMPLES = 512
TEST_BATCH_SIZE = 64

print("--- TEST 9: Cube vs ImportedMesh Optical Equivalence ---")


# ============================================================
# 1. Construct both volumes
# ============================================================

native_cube = Cube(
    side_length=CUBE_SIZE,
    voxel_size=VOXEL_SIZE,
    padding_fraction=0.05,
    material="Fused Silica",
    device=DEVICE,
    dtype=DTYPE,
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
    device=DEVICE,
    dtype=DTYPE,
)


# ============================================================
# 2. Verify geometry equivalence
# ============================================================

assert torch.equal(
    native_cube.object_mask,
    mesh_cube.object_mask,
), "Native and imported voxel masks differ."

assert native_cube.grid_shape == mesh_cube.grid_shape, (
    "Simulation grid shapes differ."
)

assert native_cube.object_shape == mesh_cube.object_shape, (
    "Object shapes differ."
)

print("Voxel masks identical: True")
print("Grid shapes identical: True")
print("Object shapes identical: True")


# ============================================================
# 3. Configure solar illumination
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

# Match this constructor to your working Test 3 if necessary.
illumination = Sunlight(
    solar_sampler=solar_sampler,
    irradiance=120.0,
    device=DEVICE,
    dtype=DTYPE,
)


# ============================================================
# 4. Initialize split-step solver
# ============================================================

solver = SplitStepSolver(
    use_checkpoint=False,
    use_fresnel=True,
)


# ============================================================
# 5. Initialize zero refractive-index perturbations
# ============================================================

delta_n_native = torch.zeros(
    native_cube.object_shape,
    device=DEVICE,
    dtype=DTYPE,
)

delta_n_mesh = torch.zeros(
    mesh_cube.object_shape,
    device=DEVICE,
    dtype=DTYPE,
)


# ============================================================
# 6. Run optical simulations
# ============================================================

illumination.clear_cache()

with torch.no_grad():

    result_native = solver.forward(
        delta_n_raw=delta_n_native,
        voxel_size=VOXEL_SIZE,
        illumination=illumination,
        volume=native_cube,
        distance_after_volume=DISTANCE_AFTER_VOLUME,
        num_samples=TEST_NUM_SAMPLES,
        batch_size=TEST_BATCH_SIZE,
        resample=False,
    )

    result_mesh = solver.forward(
        delta_n_raw=delta_n_mesh,
        voxel_size=VOXEL_SIZE,
        illumination=illumination,
        volume=mesh_cube,
        distance_after_volume=DISTANCE_AFTER_VOLUME,
        num_samples=TEST_NUM_SAMPLES,
        batch_size=TEST_BATCH_SIZE,
        resample=False,
    )


# ============================================================
# 7. Extract detector irradiance
# ============================================================

native_image = result_native["combined"]
mesh_image = result_mesh["combined"]

assert native_image.shape == mesh_image.shape, (
    "Detector image shapes differ."
)

assert torch.isfinite(native_image).all(), (
    "Native cube produced non-finite irradiance."
)

assert torch.isfinite(mesh_image).all(), (
    "Imported mesh produced non-finite irradiance."
)


# ============================================================
# 8. Compare irradiance distributions
# ============================================================

difference = torch.abs(
    native_image - mesh_image
)

max_abs_difference = difference.max().item()
mean_abs_difference = difference.mean().item()

scale = max(
    native_image.abs().max().item(),
    mesh_image.abs().max().item(),
    1e-12,
)

max_relative_difference = (
    max_abs_difference / scale
)

print()
print("--- TEST 9 RESULTS ---")

print(
    "Native image shape:",
    tuple(native_image.shape)
)

print(
    "Mesh image shape:",
    tuple(mesh_image.shape)
)

print(
    "Native mean irradiance:",
    native_image.mean().item()
)

print(
    "Mesh mean irradiance:",
    mesh_image.mean().item()
)

print()
print(
    "Max absolute difference:",
    max_abs_difference
)

print(
    "Mean absolute difference:",
    mean_abs_difference
)

print(
    "Max relative difference:",
    max_relative_difference
)


# ============================================================
# 9. Assert optical equivalence
# ============================================================

assert torch.allclose(
    native_image,
    mesh_image,
    rtol=1e-10,
    atol=1e-10,
), (
    "TEST 9 FAILED: Native and imported cubes "
    "produced different detector irradiance."
)

print()
print("TEST 9 PASSED")