import trimesh
from pathlib import Path

# Project root: Optical_Storage/
project_root = Path(__file__).resolve().parent.parent

# STL location
mesh_path = project_root / "data" / "test_cube.stl"

print("Loading:", mesh_path)
print("File exists:", mesh_path.exists())

# Load mesh
mesh = trimesh.load(mesh_path, force="mesh")

print("Vertices:", len(mesh.vertices))
print("Triangles:", len(mesh.faces))
print("Extents:", mesh.extents)
print("Watertight:", mesh.is_watertight)