#!/usr/bin/env python3
"""Restart ONLY a V5 full-XYZ continuation from a saved complete checkpoint.

No source project files are changed. Rejects target/source-geometry mismatch.
Writes into a NEW output directory. Per-window trust reanchors to checkpoint.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from experiments.ot_free_xyz.v3 import target_on_detector
from experiments.ot_free_xyz.optimize import rectangular_mesh,save_obj,save_stl,save_image,build_plate,mesh_is_watertight
from experiments.ot_free_xyz.v5_optimizer import optimize_xyz,hard_geometry
from experiments.ot_free_xyz.benchmark_v5 import _score


def resume(root,output_dir,steps,checkpoint=None,progress=print):
    root=Path(root).resolve();out=Path(output_dir).resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('Resume output directory must be empty/new')
    meta=json.loads((root/'report.json').read_text()) if (root/'report.json').is_file() else json.loads((root/'run_status.json').read_text())
    if meta.get('status')=='error' and 'initial_configuration' in meta:
        meta=meta['initial_configuration']
    if meta.get('workflow')!='rune_ot_free_xyz_v5':raise ValueError('Source is not a V5 run')
    if 'options' not in meta:raise ValueError('Missing immutable source settings')
    args=SimpleNamespace(**meta['options'])
    target_path=Path(args.target)
    if hashlib.sha256(target_path.read_bytes()).hexdigest()!=meta['source_sha256']:
        raise ValueError('Prepared target changed since source run; cannot resume')
    target,layout=target_on_detector(target_path,args)
    if layout!=meta['target_layout']:
        raise ValueError('Target layout/detector mismatch; refusing resumption')
    directory=root/'v5_ot_free'/'checkpoints'/'coarse_dual_full'
    checkpoints=sorted(directory.glob('step_*.npy'))
    if not checkpoints:raise FileNotFoundError('No complete full-XYZ checkpoint available')
    point=Path(checkpoint).resolve() if checkpoint else checkpoints[-1]
    if point not in [p.resolve() for p in checkpoints]:
        raise ValueError('Checkpoint is not a recorded source full-XYZ file')
    vertices=np.load(point,allow_pickle=False)
    if vertices.shape!=(args.columns*args.rows,3):raise ValueError('Checkpoint vertex grid differs')
    _,faces=rectangular_mesh(args.columns,args.rows,args.source_width_m,args.source_height_m)
    hard_geometry(vertices,faces,args)
    if not 1<=steps<=10000:raise ValueError('Resume steps must be 1..10000')
    out.mkdir(parents=True,exist_ok=True)
    snapshots=out/'checkpoints';snapshots.mkdir()
    def snap(step,v,row):
        np.save(snapshots/f'step_{step:05d}.npy',v)
        (snapshots/f'step_{step:05d}.json').write_text(json.dumps({'step':step,'training':row})+'\n')
    final,history=optimize_xyz(vertices,faces,target,args,steps=steps,kind='dual',
         snapshot=snap,progress=progress)
    hard_geometry(final,faces,args)
    plate,pfaces=build_plate(final,faces,args.columns,args.rows)
    if not mesh_is_watertight(pfaces):raise RuntimeError('Nonwatertight resumed solid')
    scores,flux=_score(final,faces,target,args)
    save_obj(out/'optimized_surface.obj',final,faces)
    save_obj(out/'optimized_plate.obj',plate,pfaces)
    save_stl(out/'optimized_plate.stl',plate,pfaces)
    exposure=float(np.percentile(target/target.sum(),99.5))
    save_image(out/'optimized_flux_projection.png',flux,exposure)
    np.save(out/'optimized_flux.npy',flux)
    report={'workflow':'rune_ot_free_xyz_v5_continuation','parent':str(root),
         'checkpoint':str(point),'additional_steps':steps,'source_sha256':meta['source_sha256'],
         'geometry':{'columns':args.columns,'rows':args.rows,
                     'detector_columns':args.detector_columns,'detector_rows':args.detector_rows,
                     'width_m':args.width_m,'height_m':args.height_m},
         'scores':scores,'training':history}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--additional-steps',required=True,type=int)
    p.add_argument('--checkpoint',type=Path)
    a=p.parse_args(argv)
    resume(a.run_root,a.output_dir,a.additional_steps,a.checkpoint)

if __name__=='__main__':main()
