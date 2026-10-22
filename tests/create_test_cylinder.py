import trimesh
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "test_cylinder.stl"

DIAMETER = 500e-6
HEIGHT = 500e-6
CYLINDER_SECTIONS = 256

# Generate at a larger numerical scale (millimeters)
cylinder = trimesh.creation.cylinder(
    radius=DIAMETER * 1000 / 2,
    height=HEIGHT * 1000,
    sections=CYLINDER_SECTIONS,
)

# Convert coordinates from millimeters back to meters
cylinder.apply_scale(1e-3)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
cylinder.export(OUTPUT_PATH)

print("Saved:", OUTPUT_PATH)
print("Extents [m]:", cylinder.extents)
print("Watertight:", cylinder.is_watertight)
print("Vertices:", len(cylinder.vertices))
print("Triangles:", len(cylinder.faces))
print("Volume [m³]:", cylinder.volume)

assert len(cylinder.vertices) > 0
assert len(cylinder.faces) > 0
assert cylinder.is_watertight