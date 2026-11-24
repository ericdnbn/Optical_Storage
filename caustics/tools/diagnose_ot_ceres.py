#!/usr/bin/env python3
"""Post-1C diagnostic: compare OT-desired destinations to exported facet rays.

Regenerates the SAME original target-to-uniform OT map from the pinned density
and maps all reference vertices to desired detector positions, without rerunning
Ceres. Compares face-center rays of ORIGINAL and (if available) REFINED meshes
against triangle-averaged OT vertex destinations. This is a *mapping* diagnostic,
not a mathematical proof of exact OT flux fidelity or manufacturing accuracy.
No saved project files are modified.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from render_guided_refinement import read_mesh
from tools.benchmark_flux_render import resolve_run


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def face_mapping_error(plate_top,faces,ot_vertex_destinations,*,distance,n_glass):
    t=plate_top[faces]
    cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    normal=cross/np.linalg.norm(cross,axis=1)[:,None]
    ci=normal[:,2]
    tangent=np.array([0.,0.,1.])-normal*ci[:,None]
    k=1-n_glass**2*np.sum(tangent*tangent,axis=1)
    if np.any(k<=0) or np.any(ci<=0):
        raise ValueError('Invalid face normals/TIR in saved plate')
    ray=n_glass*tangent+np.sqrt(k)[:,None]*normal
    origins=t.mean(axis=1)
    actual=origins[:,:2]+(distance-origins[:,2,None])*ray[:,:2]/ray[:,2,None]
    desired=ot_vertex_destinations[faces].mean(axis=1)
    residual=actual-desired
    magnitude=np.linalg.norm(residual,axis=1)*1000
    stats={'rmse_mm':float(np.sqrt(np.mean(magnitude*magnitude))),
           'median_mm':float(np.median(magnitude)),
           'p95_mm':float(np.percentile(magnitude,95)),
           'max_mm':float(np.max(magnitude))}
    return actual,desired,residual,stats


def run_diagnostic(run_dir, out, exporter, refined=None):
    cfg=resolve_run(run_dir)
    meta=cfg['meta'];cols=int(meta['columns']);rows=int(meta['rows'])
    out.mkdir(parents=True,exist_ok=False)
    destination_csv=out/'ot_destinations.csv'
    cmd=[str(exporter),str(cfg['density']),str(destination_csv),str(cols),str(rows),
         str(cfg['distance_m']),str(cfg['width_mm']),str(cfg['height_mm'])]
    job=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (out/'ot_solver.log').write_text(job.stdout)
    if job.returncode:
        raise RuntimeError('OT exporter failed; see '+str(out/'ot_solver.log'))
    with destination_csv.open(newline='') as f:
        records=list(csv.DictReader(f))
    expected=np.array([[float(r['source_x_m']),float(r['source_y_m'])] for r in records])
    desired=np.array([[float(r['target_x_m']),float(r['target_y_m'])] for r in records])
    base_v,faces=read_mesh(cfg['surface'])
    plate_v,plate_faces=read_mesh(cfg['plate'])
    if len(expected)!=len(base_v) or len(base_v)!=cols*rows:
        raise ValueError('OT destination vertex count inconsistent with saved geometry')
    if np.max(np.abs(expected-base_v[:,:2]))>1e-6:
        raise ValueError('OT source mesh differs from saved mesh XY; verify historical dimensions')
    if not np.array_equal(plate_faces[:2*len(faces):2],faces):
        raise ValueError('Original plate topology differs from source optical mesh')
    report={'run':str(run_dir),'width_mm':cfg['width_mm'],
            'height_mm':cfg['height_mm'],'distance_m':cfg['distance_m'],
            'n_glass':cfg['n_glass'],'geometry_provenance':cfg['geometry_provenance'],
            'sha256':{'original_surface':digest(cfg['surface']),
                      'original_plate':digest(cfg['plate']),
                      'density':digest(cfg['density'])},'variants':{}}
    variants={'original':(plate_v[:len(base_v)],cfg['plate'])}
    if refined is None:
        default=run_dir/'refinement/refined_plate.obj'
        if default.exists():refined=default
    if refined is not None:
        rv,rf=read_mesh(refined)
        if len(rv)<len(base_v) or not np.array_equal(rf[:2*len(faces):2],faces):
            raise ValueError('Refined candidate topology differs from original')
        if not np.allclose(rv[:len(base_v),:2],base_v[:,:2],atol=1e-8,rtol=0):
            raise ValueError('Refined plate XY differs from saved source')
        variants['refined']=(rv[:len(base_v)],refined)
    for label,(optical,source) in variants.items():
        actual,target,residual,summary=face_mapping_error(optical,faces,desired,
            distance=cfg['distance_m'],n_glass=cfg['n_glass'])
        report['variants'][label]={**summary,'plate_sha256':digest(source)}
        np.savez_compressed(out/f'{label}_face_mapping.npz',actual_xy=actual,
                            desired_xy=target,residual_xy=residual,
                            residual_magnitude_mm=np.linalg.norm(residual,axis=1)*1000)
    if len(variants)==2:
        report['refined_minus_original_rmse_mm']=(report['variants']['refined']['rmse_mm']-
                                                   report['variants']['original']['rmse_mm'])
    (out/'ot_ceres_diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['variants'],indent=2))
    print('Saved:',out/'ot_ceres_diagnostic.json')
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir',type=Path,required=True)
    ap.add_argument('--refined-plate',type=Path,default=None)
    ap.add_argument('--ot-exporter',type=Path,default=ROOT/'build/export_ot_destinations')
    ap.add_argument('--output-dir',type=Path,default=None)
    args=ap.parse_args()
    out=args.output_dir or Path.home()/'rune_studio_benchmarks'/('ot_diagnostic_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    run_diagnostic(args.run_dir.resolve(),out.expanduser().resolve(),
                   args.ot_exporter.expanduser().resolve(),args.refined_plate)

if __name__=='__main__':main()
