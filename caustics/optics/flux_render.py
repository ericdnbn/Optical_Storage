"""Rune Studio: conservative *forward-only* projected-triangle flux renderer.

Geometric model: normal-incidence collimated illumination, flat entry face,
perfectly planar exit facets, single refractive index, no Fresnel/diffraction.
Source facet flux is proportional to its XY projected area. For a valid facet,
its refracted rays are parallel, and mapping its vertices to the detector
produces a triangle whose light density is constant within that footprint.
Each pixel receives the exact polygon-intersection fraction of facet flux.

Coordinate conventions: OBJ vertices are mm, computation m, detector array
is bottom-up [row(y), column(x)], and detector domain is [0,W] x [0,H].

Important: This is NOT differentiable and is NOT wired into production
refinement. Differentiation is Update 1C, after forward validation.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


class FluxGeometryError(ValueError):
    """Invalid/unsupported physical geometry; fail rather than hide lost flux."""


@dataclass
class FluxResult:
    image: np.ndarray  # detector flux normalized by incident source flux
    captured_fraction: float
    valid_fraction: float
    invalid_fraction: float
    offscreen_fraction: float
    facets: int
    valid_facets: int
    clipped_facets: int


def _polygon_area(points: list[tuple[float, float]]) -> float:
    """Unsigned shoelace area in detector pixel-coordinate units."""
    if len(points) < 3:
        return 0.0
    total = 0.0
    ax, ay = points[-1]
    for bx, by in points:
        total += ax * by - bx * ay
        ax, ay = bx, by
    return abs(total) * 0.5


def _clip_halfplane(poly, axis: int, threshold: float, keep_greater: bool):
    """Sutherland-Hodgman clipping against x/y >= or <= threshold."""
    if not poly:
        return []
    output = []
    previous = poly[-1]
    vp = previous[axis] - threshold
    prev_in = vp >= 0 if keep_greater else vp <= 0
    for point in poly:
        vc = point[axis] - threshold
        cur_in = vc >= 0 if keep_greater else vc <= 0
        if prev_in != cur_in:
            denom = point[axis] - previous[axis]
            # Crossing guarantees denom != 0 except for machine-rounding.
            if abs(denom) > 1e-30:
                t = (threshold - previous[axis]) / denom
                output.append((previous[0] + t * (point[0] - previous[0]),
                               previous[1] + t * (point[1] - previous[1])))
        if cur_in:
            output.append(point)
        previous, prev_in = point, cur_in
    return output


def _clip_cell(triangle, x: int, y: int) -> float:
    poly = _clip_halfplane(triangle, 0, float(x), True)
    poly = _clip_halfplane(poly, 0, float(x + 1), False)
    poly = _clip_halfplane(poly, 1, float(y), True)
    poly = _clip_halfplane(poly, 1, float(y + 1), False)
    return _polygon_area(poly)


def _validate_inputs(vertices, faces, width_m, height_m, distance_m, rows, columns, n_glass):
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise FluxGeometryError('Expected vertices with shape [N,3] in meters')
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise FluxGeometryError('Expected triangular faces with shape [F,3]')
    if not np.all(np.isfinite(vertices)) or np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise FluxGeometryError('Nonfinite vertices or invalid face indices')
    if not (np.isfinite(distance_m) and np.isfinite(width_m) and np.isfinite(height_m)
            and distance_m > 0 and width_m > 0 and height_m > 0 and 1 < n_glass < 3):
        raise FluxGeometryError('Invalid physical dimensions or refractive index')
    if not (16 <= rows <= 4096 and 16 <= columns <= 4096):
        raise FluxGeometryError('Detector rows and columns must be 16..4096')
    # Rune's reference mesh intentionally includes a one-grid-cell rim: its
    # XY bounds are [W/columns, W*(1-1/columns)], NOT [0,W]. Do not demand
    # equality between mesh bounds and detector bounds. Enforce containment;
    # physical width/height provenance is checked by the calling benchmark.
    xy_min = np.min(vertices[:, :2], axis=0)
    xy_max = np.max(vertices[:, :2], axis=0)
    if np.any(xy_min < -1e-7) or np.any(xy_max > np.array((width_m, height_m)) + 1e-7):
        raise FluxGeometryError('Mesh XY exceeds the specified physical aperture. Check saved dimensions and units.')
    return vertices, faces


def render_flux(vertices_m: np.ndarray, faces: np.ndarray, *, distance_m: float,
                width_m: float, height_m: float, columns: int, rows: int,
                n_glass: float = 1.4585, max_cells_per_face: int = 16384) -> FluxResult:
    """Integrate all projected facet fluxes without rays or artificial smoothing.

    All possible flux is tracked: valid facet flux, on-screen flux, off-screen
    flux, and invalid (e.g. total-internal-reflection) flux. Singular projected
    facets raise an explicit error because their point-like caustic cannot be
    represented by a finite uniform triangle without a special distribution.
    """
    vertices, faces = _validate_inputs(vertices_m, faces, width_m, height_m,
                                      distance_m, rows, columns, n_glass)
    if max_cells_per_face < 4:
        raise FluxGeometryError('max_cells_per_face must be >= 4')
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area_xy = 0.5 * cross[:, 2]
    if np.any(area_xy <= 0) or not np.all(np.isfinite(area_xy)):
        raise FluxGeometryError('Folded or degenerate XY facets; check mesh winding')
    incoming_area = area_xy.sum()
    normals = cross / np.linalg.norm(cross, axis=1)[:, None]
    cosine = normals[:, 2]
    tangent = np.array([0., 0., 1.]) - cosine[:, None] * normals
    k = 1.0 - n_glass**2 * np.einsum('ij,ij->i', tangent, tangent)
    valid = ((k >= 0) & (cosine > 0) & (triangles[:, :, 2].max(axis=1) < distance_m))
    direction = np.zeros_like(normals)
    direction[valid] = n_glass * tangent[valid] + np.sqrt(k[valid])[:, None] * normals[valid]
    valid &= direction[:, 2] > 0
    if not np.any(valid):
        raise FluxGeometryError('No facets refract toward the detector')

    # Convert the projected footprint to pixel-space for stable area clipping.
    scale = np.array([columns / width_m, rows / height_m], dtype=np.float64)
    footprints = np.full((len(faces), 3, 2), np.nan, dtype=np.float64)
    slopes = direction[valid, :2] / direction[valid, 2:3]
    projected = triangles[valid, :, :2] + (distance_m - triangles[valid, :, 2:3]) * slopes[:, None, :]
    footprints[valid] = projected * scale

    output = np.zeros((rows, columns), dtype=np.float64)
    valid_indices = np.flatnonzero(valid)
    clipped = 0
    for face_id in valid_indices:
        t = footprints[face_id]
        triangle = [tuple(v) for v in t]
        area_projected = _polygon_area(triangle)
        if not np.isfinite(area_projected) or area_projected < 1e-12:
            raise FluxGeometryError(f'Face {face_id} has a singular projected footprint; cannot integrate as uniform-area flux')
        xmin = max(0, int(np.floor(t[:, 0].min())))
        xmax = min(columns - 1, int(np.ceil(t[:, 0].max())) - 1)
        ymin = max(0, int(np.floor(t[:, 1].min())))
        ymax = min(rows - 1, int(np.ceil(t[:, 1].max())) - 1)
        if xmin > xmax or ymin > ymax:
            clipped += 1
            continue
        cells = (xmax - xmin + 1) * (ymax - ymin + 1)
        if cells > max_cells_per_face:
            raise FluxGeometryError(f'Face {face_id} spans {cells} detector cells: exceeds '
                                    f'max_cells_per_face={max_cells_per_face}. Inspect optical geometry.')
        flux_fraction = area_xy[face_id] / incoming_area
        distributed = 0.0
        for py in range(ymin, ymax + 1):
            for px in range(xmin, xmax + 1):
                area = _clip_cell(triangle, px, py)
                if area > 0:
                    contribution = flux_fraction * area / area_projected
                    output[py, px] += contribution
                    distributed += contribution
        if distributed < flux_fraction * (1.0 - 1e-9):
            clipped += 1
    captured = float(output.sum())
    valid_fraction = float(area_xy[valid].sum() / incoming_area)
    if captured > valid_fraction + 1e-8:
        raise FluxGeometryError('Flux conservation failure: detector received more flux than valid facets emit')
    return FluxResult(image=output, captured_fraction=captured, valid_fraction=valid_fraction,
                      invalid_fraction=1.0 - valid_fraction,
                      offscreen_fraction=max(0.0, valid_fraction - captured),
                      facets=len(faces), valid_facets=len(valid_indices), clipped_facets=clipped)
