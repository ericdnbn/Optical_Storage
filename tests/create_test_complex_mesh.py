
"""
Generate a watertight STL representing a cylinder
with an off-center cylindrical through-hole.
"""

from pathlib import Path

import numpy as np
import trimesh

from tests.create_test_complex_native import (
    OUTER_DIAMETER,
    HEIGHT,
    HOLE_DIAMETER,
    HOLE_X,
    HOLE_Y,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "test_complex_mesh.stl"
)

SECTIONS = 256


# ============================================================
# Construct triangulated geometry
# ============================================================

def make_mesh():

    # Work in millimeters for numerical stability
    scale = 1e3

    theta = (
        2 * np.pi
        * np.arange(SECTIONS)
        / SECTIONS
    )

    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    outer_radius = (
        OUTER_DIAMETER * scale / 2
    )

    inner_radius = (
        HOLE_DIAMETER * scale / 2
    )

    hole_x = HOLE_X * scale
    hole_y = HOLE_Y * scale

    half_height = (
        HEIGHT * scale / 2
    )

    # ========================================================
    # Outer and inner circular boundaries
    # ========================================================

    outer_xy = np.column_stack(
        (
            outer_radius * cos_theta,
            outer_radius * sin_theta,
        )
    )

    inner_xy = np.column_stack(
        (
            hole_x + inner_radius * cos_theta,
            hole_y + inner_radius * sin_theta,
        )
    )

    # ========================================================
    # Create four vertex rings
    #
    # 0: Outer bottom
    # 1: Outer top
    # 2: Inner bottom
    # 3: Inner top
    # ========================================================

    vertices = np.vstack(
        [
            np.column_stack(
                (
                    outer_xy,
                    np.full(SECTIONS, -half_height),
                )
            ),
            np.column_stack(
                (
                    outer_xy,
                    np.full(SECTIONS, half_height),
                )
            ),
            np.column_stack(
                (
                    inner_xy,
                    np.full(SECTIONS, -half_height),
                )
            ),
            np.column_stack(
                (
                    inner_xy,
                    np.full(SECTIONS, half_height),
                )
            ),
        ]
    )

    outer_bottom = np.arange(SECTIONS)
    outer_top = np.arange(SECTIONS) + SECTIONS

    inner_bottom = np.arange(SECTIONS) + 2 * SECTIONS
    inner_top = np.arange(SECTIONS) + 3 * SECTIONS

    faces = []

    # Convert a quad into two triangles
    def add_quad(a, b, c, d):

        faces.append(
            [int(a), int(b), int(c)]
        )

        faces.append(
            [int(a), int(c), int(d)]
        )

    # ========================================================
    # Construct all four surfaces
    # ========================================================

    for i in range(SECTIONS):

        j = (i + 1) % SECTIONS

        # Outer cylindrical wall
        # Normals face outward
        add_quad(
            outer_bottom[i],
            outer_bottom[j],
            outer_top[j],
            outer_top[i],
        )

        # Inner cavity wall
        # Normals face inward toward the cavity
        add_quad(
            inner_bottom[i],
            inner_top[i],
            inner_top[j],
            inner_bottom[j],
        )

        # Top annular surface
        add_quad(
            outer_top[i],
            outer_top[j],
            inner_top[j],
            inner_top[i],
        )

        # Bottom annular surface
        add_quad(
            outer_bottom[i],
            inner_bottom[i],
            inner_bottom[j],
            outer_bottom[j],
        )

    # ========================================================
    # Create mesh
    # ========================================================

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=np.asarray(faces),
        process=False,
    )

    # ========================================================
    # Validate geometry
    # ========================================================

    if not mesh.is_watertight:
        raise RuntimeError(
            "Generated mesh is not watertight."
        )

    if mesh.volume <= 0:
        raise RuntimeError(
            "Generated mesh has nonpositive signed volume. "
            "Check face winding."
        )

    # Convert from millimeters to meters
    mesh.apply_scale(1e-3)

    return mesh


# ============================================================
# Standalone execution
# ============================================================

if __name__ == "__main__":

    mesh = make_mesh()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    mesh.export(OUTPUT_PATH)

    print("--- Complex STL Geometry ---")

    print("Saved:", OUTPUT_PATH)

    print(
        "Watertight:",
        mesh.is_watertight,
    )

    print(
        "Vertices:",
        len(mesh.vertices),
    )

    print(
        "Triangles:",
        len(mesh.faces),
    )

    print(
        "Extents [m]:",
        mesh.extents,
    )

    print(
        "Volume [m³]:",
        mesh.volume,
    )
