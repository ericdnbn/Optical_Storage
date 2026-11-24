#!/usr/bin/env python3
"""V3 saved-1C comparison with NO silent grid coarsening.

Arms: independent V3 OT-free XYZ winner, saved original OT/Ceres, saved
1C Z-only refined surface, and controlled OT/Ceres-initialized V3 XYZ.
Native saved optics are independently flux-scored with native face geometry.
Only the CONTROL optimizer input is explicitly regridded to the specified V3
vertex lattice (reporting approximation and extrapolated vertices).
This benchmark is a controlled technical comparison, NOT an OT-free production
pipeline; saved OT artifacts are never passed into V3 initializer search.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np

from experiments.ot_free_xyz.v3 import (
    parser as v3_parser, run_v3, target_on_detector, configure_geometry,
    score_geometry, official_score, validate_geometry,
)
from experiments.ot_free_xyz.optimize import (
    optimize, independent_flux, save_obj, save_image,
)
from experiments.ot_free_xyz.legacy_saved_1c import (
    _read_obj,latest_saved_run,discover_saved_1c,regrid_saved_mesh,
)


def _saved_native_score(path, target, args):
    vertices,faces=_read_obj(path)
    if len(vertices)<10:raise ValueError('Empty native optical mesh')
    vertices[:,0]+=args.x_offset_m;vertices[:,1]+=args.y_offset_m
    image=independent_flux(vertices,faces,pixels=None,
        width_m=args.width_m,height_m=args.height_m,
        detector_columns=args.detector_columns,detector_rows=args.detector_rows,
        distance_m=args.distance_m,n_glass=args.n_glass).image
    return official_score(image,target),image,{'vertices':len(vertices),'faces':len(faces)}


def run_benchmark_v3(args):
    started=time.perf_counter()
    repo=Path(args.repo).resolve()
    run=Path(args.run_dir).resolve() if args.run_dir else latest_saved_run(repo)
    if not (run/'optimized_surface.obj').is_file():
        raise FileNotFoundError('Saved OT/Ceres surface required for benchmark')
    saved_1c=discover_saved_1c(run)
    if saved_1c is None:raise FileNotFoundError('No saved 1C refinement for this run')
    cfg=json.loads((run/'run.json').read_text())
    original_target=run.parent.parent/'targets'/cfg['target_id']/'density.txt'
    if not original_target.is_file():raise FileNotFoundError(original_target)
    # The saved experiment defines the PHYSICAL geometry. Never silently
    # force another projection scale or card size without a warning.
    args.target=original_target
    args.width_m=float(cfg.get('width_mm',63.5))*.001
    args.height_m=float(cfg.get('height_mm',88.9))*.001
    args.distance_m=float(cfg['distance_m'])
    args.n_glass=float(cfg.get('n_glass',1.4585))
    root=Path(args.output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('Benchmark output directory must be empty/new')
    root.mkdir(parents=True,exist_ok=True)
    print('V4 FULL-RESOLUTION SAVED RUN COMPARISON:',run,flush=True)
    print('Saved 1C refined surface:',saved_1c,flush=True)
    print('Source mesh resolution:',args.columns,'x',args.rows,
          'detector:',args.detector_columns,'x',args.detector_rows,flush=True)
    # Configure ONE evaluation reference. Never change the physical or raster
    # geometry when comparing saved and new designs.
    evaluate=SimpleNamespace(**vars(args))
    configure_geometry(evaluate)
    target,_=target_on_detector(original_target,evaluate)
    if args.reuse_otfree_dir:
        # Resume ONLY the expensive historical comparison from a previously
        # completed V3/V4 output. Re-score the saved geometry with our current
        # independent forward model; do not trust stale historical index values.
        prior=Path(args.reuse_otfree_dir).resolve()
        info=json.loads((prior/'report.json').read_text())
        if info.get('status')!='complete':
            raise ValueError('Cannot reuse an incomplete OT-free design')
        opts=info['options']
        for key,expected in (
            ('columns',evaluate.columns),('rows',evaluate.rows),
            ('detector_columns',evaluate.detector_columns),
            ('detector_rows',evaluate.detector_rows),
            ('distance_m',evaluate.distance_m),('n_glass',evaluate.n_glass),
            ('source_width_m',evaluate.source_width_m),
            ('source_height_m',evaluate.source_height_m),
            ('width_m',evaluate.width_m),('height_m',evaluate.height_m),
            ('margin_percent',evaluate.margin_percent),
        ):
            if key not in opts or not np.isclose(float(opts[key]),float(expected),atol=1e-9,rtol=1e-8):
                raise ValueError(f'Reused OT-free run has different {key}; refusing non-matched comparison')
        prior_layout=info.get('target_layout',{}).get('layout_mode','portrait_contain')
        if prior_layout!=evaluate.target_layout_mode:
            raise ValueError('Reused OT-free run has different target mapping; rerun for legacy geometry')
        if info.get('source_sha256')!=hashlib.sha256(original_target.read_bytes()).hexdigest():
            raise ValueError('Reused OT-free run has different target input hash')
        verts,faces=_read_obj(prior/'optimized_surface.obj')
        # Existing surfaces are recorded in mm, with their original detector XY.
        # The V4 score is recomputed from their geometry; not imported from V3.
        flux_score,flux_img=score_geometry(verts,faces,target,evaluate)
        result={'final_flux_score':flux_score,'actual_geometry':info['actual_geometry'],
                'source_original_report':str(prior/'report.json')}
        print('Reused existing OT-free geometry (current index re-scored):',prior,flush=True)
    else:
        config_v3=SimpleNamespace(**vars(args))
        config_v3.output_dir=root/'v3_ot_free'
        result=run_v3(config_v3,progress=lambda text:print('OTFREE',text,flush=True))
    comparison_dir=root/'saved_1c_comparison';comparison_dir.mkdir()
    original_score,original_image,original_size=_saved_native_score(run/'optimized_surface.obj',target,evaluate)
    c1_score,c1_image,c1_size=_saved_native_score(saved_1c,target,evaluate)
    # The controlled arm uses the SAME XYZ optimizer as OT-free trials, but a
    # saved OT/Ceres surface as the starting mesh; this does not make OT-free
    # pipeline dependent on OT initialization. Export explicit approximation.
    # Store native comparison immediately, even if optional regridding fails.
    partial={'ot_ceres_original_native':original_score,'saved_1c_z_only_native':c1_score,
             'ot_free_xyz':result['final_flux_score']}
    (comparison_dir/'native_scores.json').write_text(json.dumps(partial,indent=2)+'\n')
    control,faces,grid_meta=regrid_saved_mesh(run/'optimized_surface.obj',
        evaluate.columns,evaluate.rows,evaluate.source_width_m,evaluate.source_height_m,
        original_columns=int(cfg.get('columns',0)),original_rows=int(cfg.get('rows',0)))
    control[:,0]+=evaluate.x_offset_m;control[:,1]+=evaluate.y_offset_m
    shift=max(0,evaluate.backing_mm*.001-float(control[:,2].min()))
    if shift:control[:,2]+=shift
    grid_meta['z_reference_shift_m']=float(shift)
    validate_geometry(control,faces,evaluate)
    controlled_before,_=score_geometry(control,faces,target,evaluate)
    control_history=[]
    control_out,train=optimize(control,faces,target,evaluate,
        force_full_steps=True,validate_candidate=validate_geometry,
        progress=lambda row:print('CONTROL XYZ step',row['step'],'loss',row['loss'],flush=True),
        snapshot=lambda step,verts:control_history.append({'step':step,
            'metrics':score_geometry(verts,faces,target,evaluate)[0]}))
    control_after,control_image=score_geometry(control_out,faces,target,evaluate)
    save_obj(comparison_dir/'ot_ceres_control_regridded_input.obj',control,faces)
    save_obj(comparison_dir/'ot_ceres_control_xyz_step30.obj',control_out,faces)
    exposure=float(np.percentile(target/target.sum(),99.5))
    for name,img in [('original_ot_ceres_native',original_image),
        ('saved_1c_z_only_native',c1_image),('controlled_ot_ceres_xyz',control_image)]:
        save_image(comparison_dir/(name+'.png'),img,exposure)
    record={
        'workflow':'V3_full_resolution_comparison_no_automatic_downsampling',
        'run':str(run),'saved_1c_surface':str(saved_1c),
        'benchmark_layout':evaluate.target_layout_mode,
        'reused_otfree_dir':str(args.reuse_otfree_dir) if args.reuse_otfree_dir else None,
        'input_sha256':{n:hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for n,p in [('target',original_target),('ot_ceres',run/'optimized_surface.obj'),('saved_1c',saved_1c)]},
        'optical_geometry':result['actual_geometry'],
        'arms':{
            'ot_free_xyz_v3':result['final_flux_score'],
            'ot_ceres_original_native':original_score,
            'saved_1c_z_only_native':c1_score,
            'ot_ceres_seeded_xyz_initial_regridded':controlled_before,
            'ot_ceres_seeded_xyz_step30':control_after,
        },
        'ot_control_initialization':{**grid_meta,'z_constant_shift_m':shift},
        'control_xyz_training':train,
        'control_xyz_step_checkpoints':control_history,
        'source_mesh_stats':{'original':original_size,'refined_1c':c1_size},
        'notes':[
           'All arms independently scored with identical target, physical detector and source settings.',
           'Saved OT/Ceres and 1C are scored on their original native optical triangles, not downsampled.',
           'The controlled OT-initialized XYZ arm is explicitly regridded to the V3 mesh; recorded interpolation error may affect results.',
           'Saved 1C Z-only surface is not retrained; it may have been originally optimized for a different (possibly square) target/detector.',
           '1C metrics at changed detector geometry are not directly comparable with its original saved run metrics.',
           'Historical comparison uses the same square target raster on rectangular physical detector, with non-square physical pixel pitch; this is for comparable old runs only.',
           'No ray-trace verification or patent clearance claimed.',
        ],
        'seconds':round(time.perf_counter()-started,2),
    }
    (root/'comparison.json').write_text(json.dumps(record,indent=2)+'\n')
    with (root/'comparison.csv').open('w') as f:
        f.write('arm,flux_index_v2,legacy_index_v1,raw,edge,highpass,capture,mse,background_excess,bright_feature_flux\n')
        for name,m in record['arms'].items():
            f.write(f'{name},{m["index"]},{m["legacy_index"]},{m["raw"]},{m["edge"]},{m["highpass"]},{m["capture"]},{m["mse"]},{m["background_excess_incident_fraction"]},{m["bright_feature_flux_incident_fraction"]}\n')
    print('FINISHED V3 saved 1C comparison:',root/'comparison.csv',flush=True)
    for key,m in record['arms'].items():print(' ',key,'index',m['index'],'MSE',m['mse'],flush=True)
    return record


def parser():
    p=v3_parser()
    for action in p._actions:
        if action.dest in ('target','output_dir'):
            action.required=False
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--run-dir',type=Path)
    p.add_argument('--latest',action='store_true')
    p.add_argument('--reuse-otfree-dir',type=Path,default=None,help='Resume historical scoring from completed OT-free result; physical geometry and target hash must match')
    p.add_argument('--portrait-comparison',action='store_true',help='Use V3 5:7 portrait target layout, required to reuse original V3 output')
    # Historical 1C used a square target raster across the rectangular physical
    # detector. Reproduce that geometry for a controlled benchmark. V3's
    # standalone portrait card defaults are NOT changed.
    p.set_defaults(output_dir=Path('build/ot_free_xyz_v4_legacy_comparison'),
        detector_columns=256,detector_rows=256,margin_percent=0.0,
        strict_aspect=False,target_layout_mode='legacy_square_raster')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.portrait_comparison:
        args.detector_columns=256;args.detector_rows=358
        args.margin_percent=5.0;args.strict_aspect=True
        args.target_layout_mode='portrait_contain'
    if args.latest and args.run_dir:raise SystemExit('Use --latest OR --run-dir')
    run_benchmark_v3(args)


if __name__=='__main__':main()
