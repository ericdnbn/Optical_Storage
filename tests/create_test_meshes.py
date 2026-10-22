import trimesh
from pathlib import Path


# =====================================================
# Test geometry
# =====================================================

cube_size_m = 500e-6

output_path = Path(
    "../data/test_cube.stl"
)


# =====================================================
# Create cube
#
# trimesh.creation.box creates the box centered at
# the origin.
#
# Dimensions are:
#
#     x = 500 µm
#     y = 500 µm
#     z = 500 µm
#
# We are storing coordinates in METERS.
# =====================================================

cube = trimesh.creation.box(
    extents=[
        cube_size_m,
        cube_size_m,
        cube_size_m,
    ]
)


# =====================================================
# Basic validation
# =====================================================

print(
    "Bounds [m]:"
)

print(
    cube.bounds
)

print()

print(
    "Extents [m]:",
    cube.extents
)

print(
    "Center [m]:",
    cube.centroid
)

print(
    "Watertight:",
    cube.is_watertight
)

print(
    "Volume [m³]:",
    cube.volume
)


# =====================================================
# Export STL
# =====================================================

output_path.parent.mkdir(
    parents=True,
    exist_ok=True,
)

cube.export(
    output_path
)

print()

print(
    f"Saved mesh to: {output_path}"
)