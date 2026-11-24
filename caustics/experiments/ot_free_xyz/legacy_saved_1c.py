#!/usr/bin/env python3
"""Read-only helpers for archived Rune Studio OT/Ceres and 1C geometry.
Not imported by OT-free V3 generation; only historical benchmark uses them.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from experiments.ot_free_xyz.optimize import rectangular_mesh


def _read_obj(path: Path):
    v=[];f=[]
    for line in path.read_text().splitlines():
        if line.startswith('v '): v.append([float(x) for x in line.split()[1:4]])
        if line.startswith('f '):
            indices=line.split()[1:]
            if len(indices)!=3:raise ValueError(f'Only triangular OBJ is supported: {path}')
            f.append([int(t.split('/')[0])-1 for t in indices])
    v=np.asarray(v,float)*.001; f=np.asarray(f,np.int64)
    if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3:
        raise ValueError(f'Invalid mesh: {path}')
    return v,f


def latest_saved_run(repo: Path):
    root=repo/'apps/data/projects'
    if not root.exists(): raise FileNotFoundError(f'No Rune Studio saved projects under {root}')
    runs=[]
    for record in root.glob('*/runs/*/run.json'):
        folder=record.parent
        if not (folder/'optimized_surface.obj').is_file():continue
        if discover_saved_1c(folder) is None:continue
        saved=discover_saved_1c(folder)
        runs.append((saved.stat().st_mtime,folder))
    if not runs:
        raise FileNotFoundError('No saved OT/Ceres run WITH a completed 1C refined_surface.obj found. '
            'Select a completed project with an existing refinement or pass --run-dir.')
    return max(runs,key=lambda t:t[0])[1]


def discover_saved_1c(folder: Path):
    files=[]
    latest=folder/'refinement/refined_surface.obj'
    if latest.is_file():files.append(latest)
    files.extend(folder.glob('refinement_history/*/refined_surface.obj'))
    if not files:return None
    return max(files,key=lambda p:p.stat().st_mtime)


def regrid_saved_mesh(saved: Path, columns: int, rows: int, width_m: float, height_m: float,
                       *, original_columns: int | None = None, original_rows: int | None = None):
    """Explicitly approximate the source by uniform XY tessellation.

    Only for MATCHED-COARSE comparisons. Never call it a full-fidelity
    evaluation of the original high-resolution model.
    """
    original,old_faces=_read_obj(saved)
    reference_xy,faces=rectangular_mesh(columns,rows,width_m,height_m)
    # Avoid enormous Delaunay from high-res input: use 2D lattice sampling
    # rather than flat index strides (which can alias entire mesh rows).
    if (original_columns and original_rows and
            len(original)==original_columns*original_rows):
        original_grid=original.reshape(original_rows,original_columns,3)
        stride=max(1,int(np.ceil(np.sqrt(len(original)/12000))))
        yi=np.unique(np.r_[np.arange(0,original_rows,stride),original_rows-1])
        xi=np.unique(np.r_[np.arange(0,original_columns,stride),original_columns-1])
        sampled=original_grid[np.ix_(yi,xi)].reshape(-1,3)
    else:
        stride=max(1,int(np.ceil(np.sqrt(len(original)/12000))))
        sampled=original[::stride]
    linear=LinearNDInterpolator(sampled[:,:2], sampled[:,2], fill_value=np.nan)
    heights=np.asarray(linear(reference_xy),float)
    missing=~np.isfinite(heights)
    if missing.any():
        heights[missing]=NearestNDInterpolator(original[:,:2],original[:,2])(reference_xy[missing])
    vertices=np.column_stack((reference_xy,heights))
    if not np.all(np.isfinite(vertices)):
        raise ValueError('Saved surface has nonfinite regridded coordinates; cannot compare')
    return vertices,faces,{'original_vertices':len(original),'original_faces':len(old_faces),
                           'regridded_vertices':len(vertices),'extrapolated_vertices':int(missing.sum()),
                           'approximation':'Linear interpolation of saved optical z(x,y) to uniform XY; nearest outside convex hull'}


