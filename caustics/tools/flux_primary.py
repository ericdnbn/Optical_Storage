#!/usr/bin/env python3
"""Official Rune Studio ideal-parallel-light forward evaluation.

Uses the independent, forward-only 1B projected-triangle flux renderer. The
training renderer is never imported. Index components and normalizations are
exactly those used by independent unsmoothed ray-trace validation, but scores
from different forward models retain their model labels.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math
import os
import uuid

import numpy as np
from PIL import Image

from optics.flux_render import render_flux
from forward_raytrace_image import read_mesh, read_density, to_pixels, quality_diagnostics
from refinement_quality import optical_index, WEIGHTS
from tools.benchmark_flux_render import resolve_run, metric

PIXELS = 256
VERSION = 'ideal_parallel_flux_score_v1'
RENDERER = 'independent_forward_exact_flux_1b'


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def inputs(run: Path, candidate: Path | None = None) -> tuple[dict, dict]:
    cfg = resolve_run(run)
    source = cfg['plate'] if candidate is None else Path(candidate)
    paths = {'surface':cfg['surface'], 'plate':cfg['plate'], 'density':cfg['density']}
    if candidate is not None:
        paths['candidate_plate'] = source
    hashes = {name:digest(path) for name,path in paths.items()}
    settings = {'pixels':PIXELS, 'distance_m':cfg['distance_m'], 'width_mm':cfg['width_mm'],
                'height_mm':cfg['height_mm'], 'n_glass':cfg['n_glass']}
    return cfg, {'renderer':RENDERER, 'version':VERSION, 'sha256':hashes, 'settings':settings}


def cache_valid(path: Path, run: Path, candidate: Path | None = None) -> dict | None:
    if not (path / 'comparison.json').is_file() or not (path / 'projection.png').is_file():
        return None
    try:
        rec = json.loads((path / 'comparison.json').read_text())
        _, expected = inputs(run, candidate)
        if not all(rec.get(k) == expected[k] for k in expected):
            return None
        if 'quality_index' not in rec or 'score' not in rec:
            return None
        return rec
    except (OSError, ValueError, KeyError, TypeError):
        return None


def image_and_score(cfg: dict, plate: Path):
    verts, surface_faces = read_mesh(cfg['surface'])
    pverts, pfaces = read_mesh(plate)
    n = len(verts)
    if not np.array_equal(pfaces[:2*len(surface_faces):2], surface_faces):
        raise ValueError('Plate topology is not compatible with optical surface')
    if not np.allclose(pverts[:n,:2], verts[:,:2], rtol=0, atol=1e-9):
        raise ValueError('Plate optical XY positions are inconsistent with saved run')
    opt = render_flux(pverts[:n], surface_faces, distance_m=cfg['distance_m'],
        width_m=cfg['width_mm'] * .001, height_m=cfg['height_mm'] * .001,
        columns=PIXELS, rows=PIXELS, n_glass=cfg['n_glass'])
    density = to_pixels(read_density(cfg['density']), PIXELS)
    target = density / density.sum()
    diag = quality_diagnostics(opt.image, target)
    components = {'raw':diag['multiscale_correlation']['0.0'],
                  'edge':diag['edge_correlation_raw'],
                  'highpass':diag['highpass_correlation_raw'],
                  'capture':opt.captured_fraction}
    index = optical_index(components) if all(v is not None and math.isfinite(float(v)) for v in components.values()) else None
    lo, hi = float(target.min()),float(target.max())
    dark = target < lo + .15*(hi-lo) if hi-lo > 1e-12 else np.zeros_like(target,dtype=bool)
    scores = {**metric(opt.image, target),
              'captured_fraction':opt.captured_fraction,
              'background_excess_incident_fraction':float(np.maximum(opt.image-target,0)[dark].sum()),
              'edge':components['edge'], 'raw':components['raw'],
              'highpass':components['highpass'], 'capture':components['capture'],
              'index':index}
    return opt.image, target, scores


def png(image: np.ndarray, target: np.ndarray, path: Path):
    """Common target-derived exposure, incident-normalized (no renormalizing captured flux)."""
    exposure = float(np.percentile(target,99.5))
    if not np.isfinite(exposure) or exposure <= 0:
        exposure = max(float(target.max()),1e-16)
    pixels = np.rint(255*np.clip(image/exposure,0,1)).astype('uint8')
    Image.fromarray(np.flipud(pixels),mode='L').save(path)


def evaluate(run: Path, output: Path, candidate: Path | None = None) -> dict:
    """Write an immutable-like, hash-qualified cache via one staging directory.

    `output` must be owned by the run/candidate, never a saved geometry folder.
    Recomputed caches replace only files owned by the flux evaluator.
    """
    run,output = Path(run).resolve(), Path(output).resolve()
    cfg,ident = inputs(run,candidate)
    orig_image,target,orig_score = image_and_score(cfg,cfg['plate'])
    if candidate is not None:
        refined_image,_,ref_score = image_and_score(cfg,Path(candidate))
    else:
        refined_image,ref_score = orig_image,orig_score
    delta={k:(None if orig_score.get(k) is None or ref_score.get(k) is None
              else float(ref_score[k]-orig_score[k])) for k in orig_score}
    def contributions(a,b):
        if a['index'] is None or b['index'] is None: return None
        return {k:100*WEIGHTS[k]*((b[k]-a[k]) if k=='capture' else (b[k]-a[k])/2)
                for k in WEIGHTS}
    quality = {'version':VERSION,'weights':WEIGHTS.copy(),
        'original':orig_score['index'],'refined':ref_score['index'],
        'delta_points':delta['index'], 'contributions_points':contributions(orig_score,ref_score),
        'interpretation':'Provisional 0–100 index, not percent accuracy; no ray-sampling uncertainty'}
    record={**ident,'pixels':PIXELS,'rays':0,'normalization':'incident_source',
        'model':'ideal_parallel_collimated_light','original':orig_score,'refined':ref_score,
        'delta':delta,'quality_index':quality,'score':ref_score}
    output.mkdir(parents=True,exist_ok=True)
    tmp = output / ('_flux_stage_'+uuid.uuid4().hex)
    tmp.mkdir()
    try:
        png(refined_image,target,tmp/'projection.png')
        png(target,target,tmp/'target.png')
        (tmp/'comparison.json').write_text(json.dumps(record,indent=2)+'\n')
        for filename in ('projection.png','target.png','comparison.json'):
            os.replace(tmp/filename,output/filename)
    finally:
        for p in tmp.iterdir():p.unlink()
        tmp.rmdir()
    return record
