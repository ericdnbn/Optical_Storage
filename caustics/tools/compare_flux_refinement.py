#!/usr/bin/env python3
"""Independent exact-flux A/B after 1C (original vs refined vs target).

Never uses the differentiable training renderer. Avoids hiding capture losses by
normalizing the physical flux image to captured flux. Provides conservative
contour/background proxies; visual legibility must still be judged directly.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from optics.flux_render import render_flux
from forward_raytrace_image import read_mesh,read_density,to_pixels
from tools.benchmark_flux_render import latest_run,resolve_run,digest,panel,metric


def background_excess(pred,target):
    lo=float(target.min()); hi=float(target.max())
    if hi-lo<1e-12:return 0.0
    mask=target<lo+.15*(hi-lo)
    return float(np.maximum(pred-target,0)[mask].sum())


def evaluate(run_dir,output_dir,candidate=None,pixels=256):
    cfg=resolve_run(run_dir)
    candidate=candidate or run_dir/'refinement/refined_plate.obj'
    if not candidate.is_file():
        raise FileNotFoundError(f'No refined candidate at {candidate}')
    v,f=read_mesh(cfg['surface'])
    orig_plate,orig_faces=read_mesh(cfg['plate'])
    cand_plate,cand_faces=read_mesh(candidate)
    if not (np.array_equal(orig_faces[:2*len(f):2],f) and np.array_equal(cand_faces[:2*len(f):2],f)):
        raise ValueError('Original/refined plate topology differs from optical mesh')
    if not np.allclose(orig_plate[:len(v),:2],cand_plate[:len(v),:2],atol=1e-9,rtol=0):
        raise ValueError('Candidate plate has changed original XY coordinates')
    kw=dict(distance_m=cfg['distance_m'],width_m=cfg['width_mm']*.001,
            height_m=cfg['height_mm']*.001,columns=pixels,rows=pixels,n_glass=cfg['n_glass'])
    base=render_flux(orig_plate[:len(v)],f,**kw)
    refined=render_flux(cand_plate[:len(v)],f,**kw)
    raw_target=to_pixels(read_density(cfg['density']),pixels)
    target=raw_target/raw_target.sum()
    report={'run':str(run_dir),'candidate':str(candidate),'pixels':pixels,
            'rays':0,'renderer':'independent_forward_exact_flux_1b',
            'normalization':'incident source (does not hide offscreen flux)',
            'sha256':{'surface':digest(cfg['surface']),'plate':digest(cfg['plate']),
                      'density':digest(cfg['density']),'candidate_plate':digest(candidate)},
            'original':{**metric(base.image,target),'captured_fraction':base.captured_fraction,
                        'background_excess_incident_fraction':background_excess(base.image,target)},
            'refined':{**metric(refined.image,target),'captured_fraction':refined.captured_fraction,
                       'background_excess_incident_fraction':background_excess(refined.image,target)}}
    report['delta']={k:(float(report['refined'][k]-report['original'][k])
                       if report['refined'][k] is not None and report['original'][k] is not None
                       else None) for k in report['original']}
    output_dir.mkdir(parents=True,exist_ok=False)
    np.save(output_dir/'target.npy',target)
    np.save(output_dir/'original_flux.npy',base.image)
    np.save(output_dir/'refined_flux.npy',refined.image)
    exposure=float(np.percentile(target,99.5))
    images=[panel(a,exposure,label) for a,label in ((target,'TARGET'),
        (base.image,'ORIGINAL CERES (EXACT FLUX)'),
        (refined.image,'REFINED (INDEPENDENT EXACT FLUX)'),
        (abs(refined.image-target),'REFINED ABSOLUTE TARGET ERROR'))]
    image=Image.new('RGB',(images[0].width*2,images[0].height*2),'#17212b')
    for i,part in enumerate(images):
        image.paste(part,((i%2)*part.width,(i//2)*part.height))
    image.save(output_dir/'comparison.png')
    (output_dir/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'original':report['original'],'refined':report['refined'],'delta':report['delta']},indent=2))
    print('Saved:',output_dir)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,default=None)
    p.add_argument('--refined-plate',type=Path,default=None)
    p.add_argument('--pixels',type=int,choices=(128,256,512),default=256)
    p.add_argument('--output-dir',type=Path,default=None)
    args=p.parse_args()
    run=(args.run_dir or latest_run()).expanduser().resolve()
    out=args.output_dir or Path.home()/'rune_studio_benchmarks'/('flux_1c_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    evaluate(run,out.expanduser().resolve(),args.refined_plate,args.pixels)

if __name__=='__main__':main()
