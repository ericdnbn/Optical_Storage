#!/usr/bin/env python3
"""Rune Studio V5 OT-free coarse-to-fine benchmark (research, not production).

By default finds latest saved 1C for a matched evaluation, but no OT surface
is used anywhere in V5's initialization or optimization. The native OT and
1C objects are read-only validation references only.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from experiments.ot_free_xyz.v3 import (parser as old_parser,configure_geometry,
    target_on_detector,score_geometry,initial_candidates,validate_geometry)
from experiments.ot_free_xyz.optimize import (rectangular_mesh,save_obj,save_image,
    save_stl,build_plate,mesh_is_watertight,independent_flux)
from experiments.ot_free_xyz.v5_objectives import all_scores
from experiments.ot_free_xyz.v5_optimizer import (fit_basis,basis_surfaces,
    lens_polynomial_basis,optimize_xyz,hard_geometry)
from optics.ot_free_initialization import make_height_seeds


def _convert(m):
    if isinstance(m,Path):return str(m)
    if isinstance(m,(np.floating,np.integer)):return m.item()
    if isinstance(m,np.ndarray):return m.tolist()
    if isinstance(m,dict):return {k:_convert(v) for k,v in m.items()}
    if isinstance(m,list):return [_convert(v) for v in m]
    return m


def _score(v,faces,target,args):
    # All official values come from the separate forward-only evaluator.
    m,im=score_geometry(v,faces,target,args)
    return {'v4':m,'dual':all_scores(im,target)['dual_v3']},im


def _log_score(name,v,faces,target,args,out,exposure):
    scores,img=_score(v,faces,target,args)
    out.mkdir(parents=True,exist_ok=True)
    save_obj(out/(name+'.obj'),v,faces)
    save_image(out/(name+'.png'),img,exposure)
    (out/(name+'.json')).write_text(json.dumps(scores,indent=2)+'\n')
    return scores


def _final_csv(out,arms):
    path=out/'comparison.csv'
    with path.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['arm','v5_dual_index','v5_structure','v5_photometric',
                    'v4_background_index','v1_legacy_index','mse','raw','edge',
                    'highpass','bright_received','bright_expected','background_excess','capture'])
        for name,entry in arms.items():
            s=entry['scores'];v=s['v4'];d=s['dual']
            w.writerow([name,d['index'],d['structure_score'],d['photometric_score'],
                v['index'],v['legacy_index'],v['mse'],v['raw'],v['edge'],v['highpass'],
                v['bright_feature_flux_incident_fraction'],v['bright_feature_target_flux_fraction'],
                v['background_excess_incident_fraction'],v['capture']])
    return path


def run_v5(args,progress=print):
    start=time.perf_counter()
    root=Path(args.output_dir).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('V5 requires a new or empty output directory')
    # --width-m / --height-m are the APERTURE, not detector physical bounds.
    # configure_geometry transforms them ONCE into explicit detector bounds.
    configure_geometry(args)
    if args.target is None:raise ValueError('A target image or saved density.txt is required')
    if min(args.columns,args.rows)!=min(256,352) and not args.allow_small_test:
        raise ValueError('Production-size V5 requires 256x352; use --allow-small-test only for unit tests')
    if not args.allow_small_test and (args.columns,args.rows)!=(256,352):
        raise ValueError('V5 never silently changes the 256x352 surface mesh')
    if not args.allow_small_test and ((args.detector_columns,args.detector_rows) not in ((256,256),(256,358))):
        raise ValueError('V5 detector raster must be explicitly 256x256 legacy or 256x358 portrait')
    if args.full_steps<0 or args.full_steps>10000:raise ValueError('Invalid --full-steps')
    if args.lens_steps<0 or args.basis_steps<0 or args.ablation_steps<0:
        raise ValueError('Negative stage budget')
    root.mkdir(parents=True,exist_ok=True)
    target,layout=target_on_detector(args.target,args)
    inputhash=hashlib.sha256(Path(args.target).read_bytes()).hexdigest()
    info={'status':'running','workflow':'rune_ot_free_xyz_v5',
          'source_sha256':inputhash,'target_layout':layout,
          'options':_convert(vars(args)),
          'no_optimal_transport':True,
          'geometry_policy':'hard constraints + per-window reanchored trust regions; no original-seed displacement bound',
          'index_policy':'V5 dual 30/70 alongside V4 edge-background and legacy V1; never silently overwrite',
          'physical_model':'ideal +Z collimated monochromatic single refractive surface'}
    (root/'run_status.json').write_text(json.dumps(info,indent=2)+'\n')
    arms={};stages={};exposure=float(np.percentile(target/target.sum(),99.5))
    def save_step(label,v,face):
        scores=_log_score(label,v,face,target,args,root/'v5_ot_free',exposure)
        arms[label]={'scores':scores,'ot_free':True}
        progress(f'{label}: v5={scores["dual"]["index"]:.3f} v4={scores["v4"]["index"]:.3f} '
                 f'bright={scores["v4"]["bright_feature_flux_incident_fraction"]:.3%}')
        _final_csv(root,arms)
        return scores
    def checkpoint(stage_name):
        folder=root/'v5_ot_free'/'checkpoints'/stage_name
        folder.mkdir(parents=True,exist_ok=True)
        def writer(step,v,row):
            # Atomic write to prevent corrupting a completed checkpoint.
            dest=folder/f'step_{step:05d}.npy';temp=folder/f'.step_{step:05d}.tmp.npy'
            np.save(temp,v);temp.replace(dest)
            score,_=_score(v,faces,target,args)
            (folder/f'step_{step:05d}.json').write_text(json.dumps({'step':step,'scores':score,'training':row},indent=2)+'\n')
        return writer
    try:
        xy,faces=rectangular_mesh(args.columns,args.rows,args.source_width_m,args.source_height_m)
        xy[:,0]+=args.x_offset_m;xy[:,1]+=args.y_offset_m
        seeds=make_height_seeds(target,columns=args.columns,rows=args.rows,
           width_m=args.source_width_m,height_m=args.source_height_m,
           distance_m=args.distance_m,n_glass=args.n_glass,
           backing_m=args.backing_mm*.001,max_sag_um=args.initial_sag_um,
           max_slope=args.initial_slope,smooth_pixels=args.seed_smoothing,
           lens_sag_cap_um=args.lens_sag_cap_um)
        # 1 mm *clearance* avoids clipping every first downward step against
        # the 3-mm backing. This is not a cumulative refinement constraint.
        quadratic=seeds['quadratic_freeform'] + args.initial_clearance_um*1e-6
        base=np.column_stack((xy,quadratic.ravel()))
        hard_geometry(base,faces,args)
        save_step('coarse_quadratic_seed',base,faces)
        lens,lens_train=fit_basis(base,faces,target,args,
            basis=lens_polynomial_basis(args.columns,args.rows),steps=args.lens_steps,
            lr=args.lens_learning_rate,sag_scale_m=args.lens_parameter_um*1e-6,
            stage='quadratic_lens',progress=progress)
        stages['quadratic_lens']=lens_train
        save_step('coarse_after_lens_fit',lens,faces)
        basis,modes=basis_surfaces(args.columns,args.rows,args.basis_count)
        freeform,basis_train=fit_basis(lens,faces,target,args,basis=basis,
            steps=args.basis_steps,lr=args.basis_learning_rate,
            sag_scale_m=args.basis_parameter_um*1e-6,
            stage='low_frequency_basis',progress=progress)
        stages['low_frequency_basis']=basis_train
        stages['basis_modes']=modes
        save_step('coarse_after_low_frequency_fit',freeform,faces)
        # Identical geometry, optimizer, physical detector, and loss weights;
        # only the TRAINING OBJECTIVE is changed for the ablation.
        ablation_endpoints={}
        for kind in ('v4','dual'):
            def stage_snapshot(step,v,row,kind=kind):
                checkpoint('objective_'+kind)(step,v,row)
            refined,training=optimize_xyz(freeform,faces,target,args,
                steps=args.ablation_steps,kind=kind,progress=progress,
                snapshot=stage_snapshot)
            stages['ablation_'+kind]=training
            stages['ablation_'+kind+'_initial_sha256']=hashlib.sha256(freeform.tobytes()).hexdigest()
            save_step('coarse_objective_'+kind+'_step_'+str(args.ablation_steps),refined,faces)
            ablation_endpoints[kind]=refined.copy()
            if kind=='dual':dual_start=refined
        # Losses have different units; compare independently rendered geometry
        # scores, not the numerical training-loss magnitudes across objectives.
        with (root/'training_comparison.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['objective','step','training_loss','accepted','reason','max_xy_from_original_um','max_z_from_original_um'])
            for kind in ('v4','dual'):
                for row in stages['ablation_'+kind]['history']:
                    writer.writerow([kind,row['step'],row['training_loss'],row['accepted'],row['reason'],
                        row['max_xy_from_original_um'],row['max_z_from_original_um']])
        if getattr(args,'v4_full_steps',0):
            v4long,v4history=optimize_xyz(ablation_endpoints['v4'],faces,target,args,
                steps=args.v4_full_steps,kind='v4',progress=progress,
                snapshot=checkpoint('coarse_v4_full'))
            stages['coarse_v4_full']=v4history
            save_step('coarse_v4_after_full_refinement',v4long,faces)
        if args.compare_seeded:
            from experiments.ot_free_xyz.v3 import initial_candidates
            shortlist,all_candidates,excluded,_=initial_candidates(target,args,
                progress=lambda s:progress('SEEDED '+s))
            stages['seeded_search']={'21_candidates':len(all_candidates),'shortlist':[
                {'method':x['method'],'seed':x['seed'],'initial_v4_index':x['scores']['index']}
                for x in shortlist],'exclusions':excluded}
            best_seed=None
            for candidate in shortlist:
                v,training=optimize_xyz(candidate['vertices'],faces,target,args,
                    steps=args.short_steps,kind='dual',progress=progress)
                label=f'seeded_{candidate["method"]}_{candidate["seed"]}_step{args.short_steps}'
                scores=save_step(label,v,faces)
                stages[label]=training
                if best_seed is None or scores['dual']['index']>best_seed[0]:
                    best_seed=(scores['dual']['index'],v,label)
            if best_seed is not None and args.seeded_full_steps:
                sv,st=optimize_xyz(best_seed[1],faces,target,args,
                    steps=args.seeded_full_steps,kind='dual',progress=progress,
                    snapshot=checkpoint('seeded_full'))
                stages['seeded_full']=st
                save_step('seeded_full',sv,faces)
        full=dual_start.copy()
        if args.full_steps:
            full,train=optimize_xyz(full,faces,target,args,steps=args.full_steps,
                 kind='dual',progress=progress,snapshot=checkpoint('coarse_dual_full'))
            stages['coarse_dual_full']=train
            save_step('coarse_dual_after_full_refinement',full,faces)
        hard_geometry(full,faces,args)
        plate,pfaces=build_plate(full,faces,args.columns,args.rows)
        if not mesh_is_watertight(pfaces):raise RuntimeError('Final STL is not watertight')
        save_obj(root/'v5_ot_free'/'optimized_surface.obj',full,faces)
        save_obj(root/'v5_ot_free'/'optimized_plate.obj',plate,pfaces)
        save_stl(root/'v5_ot_free'/'optimized_plate.stl',plate,pfaces)
        final_score,image=_score(full,faces,target,args)
        np.save(root/'v5_ot_free'/'target_flux.npy',target/target.sum())
        np.save(root/'v5_ot_free'/'optimized_flux.npy',image)
        save_image(root/'v5_ot_free'/'prepared_target.png',target/target.sum(),exposure)
        save_image(root/'v5_ot_free'/'optimized_flux_projection.png',image,exposure)
        # Historical references are read-only and never enter V5 generation.
        if getattr(args,'saved_run_dir',None):
            from experiments.ot_free_xyz.legacy_saved_1c import _read_obj,discover_saved_1c
            run=Path(args.saved_run_dir)
            native_paths={'ot_ceres_native_reference':run/'optimized_surface.obj'}
            old=discover_saved_1c(run)
            if old is not None:native_paths['saved_1c_native_reference']=old
            for name,path in native_paths.items():
                vertices,faces_native=_read_obj(path)
                vertices[:,0]+=args.x_offset_m;vertices[:,1]+=args.y_offset_m
                result=independent_flux(vertices,faces_native,
                   width_m=args.width_m,height_m=args.height_m,
                   detector_columns=args.detector_columns,detector_rows=args.detector_rows,
                   distance_m=args.distance_m,n_glass=args.n_glass)
                m=all_scores(result.image,target)
                scores={'v4':m['v4_edge_background'],'dual':m['dual_v3']}
                arms[name]={'scores':scores,'ot_free':False,'reference_only':True,
                             'path':str(path),'native_vertices':len(vertices)}
                save_image(root/'v5_ot_free'/(name+'.png'),result.image,exposure)
        _final_csv(root,arms)
        report={**info,'status':'complete','arms':arms,'stages':stages,
                'final_score':final_score,'elapsed_seconds':time.perf_counter()-start,
                'actual_geometry':{'mesh_vertices':[args.columns,args.rows],
                  'detector_pixels':[args.detector_columns,args.detector_rows],
                  'source_aperture_mm':[args.source_width_m*1000,args.source_height_m*1000],
                  'physical_detector_mm':[args.width_m*1000,args.height_m*1000],
                  'distance_m':args.distance_m,'target_layout':layout}}
        (root/'report.json').write_text(json.dumps(_convert(report),indent=2)+'\n')
        (root/'run_status.json').write_text(json.dumps({'status':'complete','report':'report.json'})+'\n')
        return report
    except BaseException as exc:
        (root/'run_status.json').write_text(json.dumps({'status':'error','error':str(exc),'note':'Earlier stage OBJ/PNG/CSV and checkpoint files remain saved','initial_configuration':info})+'\n')
        raise


def parser():
    p=old_parser()
    for action in p._actions:
        if action.dest in ('target','output_dir'):
            action.required=False
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--latest',action='store_true')
    p.add_argument('--run-dir',type=Path)
    p.add_argument('--portrait-comparison',action='store_true',
                   help='Use the future 5:7 portrait 256x358 target/detector, rather than historical square raster')
    p.add_argument('--allow-small-test',action='store_true',
                   help='Explicitly permit small grids for tests only; never implicit')
    p.add_argument('--lens-steps',type=int,default=100)
    p.add_argument('--basis-steps',type=int,default=100)
    p.add_argument('--basis-count',type=int,default=24)
    p.add_argument('--ablation-steps',type=int,default=30)
    p.add_argument('--lens-learning-rate',type=float,default=.02)
    p.add_argument('--basis-learning-rate',type=float,default=.008)
    p.add_argument('--lens-parameter-um',type=float,default=1000.)
    p.add_argument('--basis-parameter-um',type=float,default=500.)
    p.add_argument('--initial-clearance-um',type=float,default=1000.)
    p.add_argument('--coefficient-regularization',type=float,default=.0002)
    p.add_argument('--trust-window',type=int,default=10)
    p.add_argument('--local-xy-pitch',type=float,default=.35)
    p.add_argument('--local-z-um',type=float,default=100.)
    p.add_argument('--physical-slope-limit',type=float,default=.65)
    p.add_argument('--save-every',type=int,default=50)
    p.add_argument('--compare-seeded',action='store_true',default=True,
                   help='Run the retained seven-initializer comparison (default on)')
    p.add_argument('--skip-seeded',dest='compare_seeded',action='store_false')
    p.add_argument('--v4-full-steps',type=int,default=0,
                   help='Optional equal-budget long run of the historical V4 training objective')
    p.add_argument('--seeded-full-steps',type=int,default=0,
                   help='Optional matched long XYZ run from the strongest legacy initializer')
    p.set_defaults(output_dir=Path('build/ot_free_xyz_v5_legacy_comparison'),
        detector_columns=256,detector_rows=256,margin_percent=0.,
        strict_aspect=False,target_layout_mode='legacy_square_raster',
        full_steps=1000,z_update_scale=8.)
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.latest and args.run_dir:raise SystemExit('Use --latest OR --run-dir')
    if args.latest or args.run_dir:
        from experiments.ot_free_xyz.legacy_saved_1c import latest_saved_run
        run=Path(args.run_dir).resolve() if args.run_dir else latest_saved_run(Path(args.repo).resolve())
        cfg=json.loads((run/'run.json').read_text())
        args.target=run.parent.parent/'targets'/cfg['target_id']/'density.txt'
        args.saved_run_dir=run
        args.width_m=float(cfg.get('width_mm',63.5))*.001
        args.height_m=float(cfg.get('height_mm',88.9))*.001
        args.distance_m=float(cfg['distance_m'])
        args.n_glass=float(cfg.get('n_glass',1.4585))
        if not Path(args.target).is_file():raise FileNotFoundError(args.target)
    if args.portrait_comparison:
        args.detector_columns=256;args.detector_rows=358;args.margin_percent=5.
        args.strict_aspect=True;args.target_layout_mode='portrait_contain'
    run_v5(args)

if __name__=='__main__':main()
