#!/usr/bin/env python3
"""Compare projected-triangle flux integration against Rune's independent MC tracer.

Experimental forward validation only. Does NOT invoke/refine/export any surface.
Default run is most recent complete original surface in apps/data/projects.
All outputs go outside the original project unless --output-dir is supplied.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optics.flux_render import render_flux
from forward_raytrace_image import read_mesh, read_density, to_pixels


def latest_run() -> Path:
    candidates = []
    for path in (ROOT / 'apps/data/projects').glob('*/runs/*/run.json'):
        try:
            state = json.loads(path.read_text())
            if state.get('status') == 'complete' and all((path.parent / f).is_file()
                for f in ('optimized_surface.obj','optimized_plate.obj')):
                candidates.append((state.get('created_at',''),path.parent))
        except (OSError, ValueError):
            pass
    if not candidates:
        raise ValueError('No completed saved run found. Supply --run-dir pointing at a run containing run.json and optimized_plate.obj')
    return max(candidates)[1]


def resolve_run(folder: Path):
    meta = json.loads((folder/'run.json').read_text())
    project = folder.parents[1]
    density = project/'targets'/meta['target_id']/'density.txt'
    if not density.is_file():
        raise FileNotFoundError('Missing density.txt for selected saved run')
    # The old compiled C++ generator always used 63.5 x 88.9 mm, regardless
    # of prepared-target dimensions. For legacy runs without width/height
    # metadata use the historical *generated* geometry, not target settings.
    width = float(meta.get('width_mm', 63.5))
    height = float(meta.get('height_mm', 88.9))
    provenance = 'stored_run_geometry' if 'width_mm' in meta and 'height_mm' in meta else 'legacy_hardcoded_aperture'
    return dict(surface=folder/'optimized_surface.obj', plate=folder/'optimized_plate.obj',
                density=density, width_mm=width, height_mm=height,
                distance_m=float(meta.get('distance_m', 1.5)),
                n_glass=float(meta.get('n_glass', 1.4585)), geometry_provenance=provenance, meta=meta)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def corr(a,b):
    aa = a.ravel().astype(np.float64); bb = b.ravel().astype(np.float64)
    aa = aa - aa.mean(); bb = bb - bb.mean()
    den = np.linalg.norm(aa) * np.linalg.norm(bb)
    return float(aa.dot(bb)/den) if den>1e-18 else None


def metric(a,b):
    return {'mse':float(np.mean((a-b)**2)),
            'tv_distance':float(0.5*np.abs(a-b).sum()),
            'correlation':corr(a,b)}


def panel(image, exposure, label):
    pixels = np.rint(np.clip(image/max(exposure,1e-12), 0,1)*255).astype('uint8')
    im = Image.fromarray(np.flipud(pixels),'L').convert('RGB')
    im = im.resize((im.width*2, im.height*2), Image.Resampling.NEAREST)
    canvas = Image.new('RGB',(im.width,im.height+36),'#17212b')
    canvas.paste(im,(0,36));ImageDraw.Draw(canvas).text((10,12),label,fill='#dce8ec')
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=None,help='Default: latest completed saved original run')
    parser.add_argument('--output-dir',type=Path,default=None)
    parser.add_argument('--pixels',type=int,default=256,help='Square detector pixels, matching existing MC tracer (rectangular tracer support comes in 1D)')
    parser.add_argument('--rays',type=int,default=2_000_000,help='Use 10 million or more for a higher-confidence comparison')
    parser.add_argument('--seed',type=int,default=7)
    parser.add_argument('--max-cells-per-face',type=int,default=16384)
    args=parser.parse_args()
    if args.rays<1000 or args.pixels<16 or args.pixels>2048:
        parser.error('rays must be >=1000 and pixels 16..2048')
    run=(args.run_dir or latest_run()).resolve()
    cfg=resolve_run(run)
    if args.output_dir:
        out=args.output_dir.expanduser().resolve()
    else:
        out=Path.home()/'rune_studio_benchmarks'/f"flux_1b_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True,exist_ok=False)
    print('Source run:',run,flush=True)
    print('Output folder:',out,flush=True)
    print('Geometry provenance:',cfg['geometry_provenance'],flush=True)
    print('Physical geometry: %.4g x %.4g mm; screen %.4g m; glass n %.6f' % (
        cfg['width_mm'],cfg['height_mm'],cfg['distance_m'],cfg['n_glass']),flush=True)

    from time import perf_counter
    v, f=read_mesh(cfg['surface']);plate_v,plate_f=read_mesh(cfg['plate'])
    if len(plate_v)<2*len(v) or not np.array_equal(plate_f[:2*len(f):2],f):
        raise ValueError('Plate top face ordering differs from original surface; cannot compare safely')
    t0=perf_counter()
    flux=render_flux(plate_v[:len(v)],f,distance_m=cfg['distance_m'],
                     width_m=cfg['width_mm']*0.001,height_m=cfg['height_mm']*0.001,
                     columns=args.pixels,rows=args.pixels,n_glass=cfg['n_glass'],
                     max_cells_per_face=args.max_cells_per_face)
    secs=perf_counter()-t0
    np.save(out/'flux_incident_normalized.npy',flux.image)
    mc_file=out/'mc_counts.npy'
    command=[sys.executable,str(ROOT/'forward_raytrace_image.py'),
        '--surface',str(cfg['surface']),'--plate',str(cfg['plate']),
        '--density',str(cfg['density']),'--output',str(out/'mc_comparison.png'),
        '--counts-npy',str(mc_file),'--rays',str(args.rays),'--pixels',str(args.pixels),
        '--width-mm',str(cfg['width_mm']),'--height-mm',str(cfg['height_mm']),
        '--distance',str(cfg['distance_m']),'--n-glass',str(cfg['n_glass']),
        '--smooth-px','0','--seed',str(args.seed),
        '--raw-output-dir',str(out/'mc_assets'),'--image-pixels',str(max(512,args.pixels))]
    print('Flux renderer complete (%.1f s). Running independent MC...' % secs,flush=True)
    with (out/'monte_carlo.log').open('w') as log:
        p=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=False,cwd=ROOT)
    if p.returncode:
        raise RuntimeError('Independent ray tracer failed; see '+str(out/'monte_carlo.log'))
    mc_counts=np.load(mc_file)
    mc=mc_counts/max(mc_counts.sum(),1)
    pred=flux.image/max(flux.image.sum(),1e-30)
    target=to_pixels(read_density(cfg['density']),args.pixels)
    target=target/target.sum()
    source_flux=flux.captured_fraction
    mc_capture=float(mc_counts.sum()/args.rays)
    results={'run':str(run),'shape':[args.pixels,args.pixels],
             'geometry':{k:cfg[k] for k in ('width_mm','height_mm','distance_m','n_glass','geometry_provenance')},
             'rays':args.rays,'seed':args.seed,'flux_renderer_seconds':secs,
             'flux':{'valid_fraction':flux.valid_fraction,'captured_fraction':source_flux,
                     'invalid_fraction':flux.invalid_fraction,'offscreen_fraction':flux.offscreen_fraction,
                     'facets':flux.facets,'valid_facets':flux.valid_facets,'clipped_facets':flux.clipped_facets},
             'monte_carlo':{'captured_fraction':mc_capture},
             'capture_delta_absolute':source_flux-mc_capture,
             'flux_vs_monte_carlo':metric(pred,mc),
             'flux_vs_target':metric(pred,target),
             'monte_carlo_vs_target':metric(mc,target),
             'sha256':{key:digest(cfg[key]) for key in ('surface','plate','density')},
             'note':'MSE uses unit-sum detector flux; not a text-legibility score. Renderer forward-only. No physical source angular spread or wave optics.'}
    (out/'benchmark.json').write_text(json.dumps(results,indent=2)+'\n')
    exposure=float(np.percentile(target,99.5))
    chunks=[panel(array,exposure,name) for array,name in ((target,'TARGET DENSITY'),
        (pred,'FLUX TRIANGLE OVERLAP'),(mc,'MONTE CARLO'),(abs(pred-mc),'ABS FLUX-MC DIFFERENCE (same exposure)'))]
    composite=Image.new('RGB',(chunks[0].width*2,chunks[0].height*2),'#17212b')
    for i,c in enumerate(chunks): composite.paste(c,((i%2)*c.width,(i//2)*c.height))
    composite.save(out/'side_by_side.png')
    print(json.dumps({k:results[k] for k in ('flux_vs_monte_carlo','flux_vs_target','monte_carlo_vs_target','capture_delta_absolute')},indent=2))
    print('Full report and side-by-side PNG:',out,flush=True)

if __name__=='__main__':
    main()
