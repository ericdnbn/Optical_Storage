#!/usr/bin/env python3
"""Rune Studio V6 controlled 4x3 initialization-vs-optimization experiment.

Four initializations: deterministic Poisson seed 0 WITHOUT any corrections;
that exact Poisson seed AFTER ten attempted weighted irradiance corrections;
native OT/Ceres surface regridded to the common mesh; and saved 1C refined
surface regridded likewise.

Three prescribed refinement methods, **200 attempted refinement updates each**:
  A: 200 full-resolution XYZ updates
  B: 25/25/25 Z-basis updates (24/48/64 modes), then 125 XYZ updates
  C: 50/50/100 XYZ updates at 64x88/128x176/256x352 vertices.

Twelve pairwise runs; correction preparation is measured and recorded
outside the matched 200-update refinement budget. Production code and existing
experiments are never changed; both historical meshes are read-only.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from experiments.ot_free_xyz.benchmark_v5 import _score, _convert, parser as v5_parser
from experiments.ot_free_xyz.v3 import configure_geometry, target_on_detector
from experiments.ot_free_xyz.v5_optimizer import hard_geometry, optimize_xyz, forward_training
from experiments.ot_free_xyz.optimize import rectangular_mesh, save_obj, save_image
from optics.ot_free_initialization import make_height_seeds
from experiments.ot_free_xyz.v6_irradiance import apply_correction

INITIALIZERS = ('poisson', 'poisson_corrected', 'ot_ceres', 'saved_1c')
METHODS = ('A', 'B', 'C')
FULL_BUDGET = 200
FULL_PLANS = {'A': (200,), 'B': (25,25,25,125), 'C': (50,50,100)}


def plan(method, budget=200):
    """Exact requested plan; smaller budget permitted ONLY for synthetic tests."""
    if method not in METHODS: raise ValueError('Unknown V6 method')
    if budget == FULL_BUDGET: return FULL_PLANS[method]
    if budget < 12 or budget > 24 or budget % 12:
        raise ValueError('Test-only budget must be 12 or 24; production budget is 200')
    # Preserve structure in tiny synthetic integration tests.
    if method == 'A': return (budget,)
    if method == 'B': return (budget//6,budget//6,budget//6,budget-budget//2)
    return (budget//4,budget//4,budget//2)


def stage_sizes(columns, rows, *, allow_small_test=False):
    if (columns,rows) == (256,352):
        return ((64,88),(128,176),(256,352))
    if not allow_small_test: raise ValueError('V6 requires 256x352; no implicit coarsening')
    if min(columns,rows) < 12: raise ValueError('Synthetic mesh must be at least 12x12')
    return ((max(4,columns//4),max(4,rows//4)),
            (max(6,columns//2),max(6,rows//2)),(columns,rows))


def interpolate_vertices(vertices,src_cols,src_rows,dst_cols,dst_rows,width,height,
                         x_offset=0.,y_offset=0.):
    """Resample all physical XYZ displacements, rather than only interpolating Z.

    Boundaries have fixed source aperture coordinates and remain pinned after
    transfer. For historical references the initial regrid is separately logged.
    """
    a=np.asarray(vertices,float).reshape(src_rows,src_cols,3)
    yy,xx=np.meshgrid(np.linspace(0,1,dst_rows),np.linspace(0,1,dst_cols),indexing='ij')
    positions=np.stack((yy.ravel(),xx.ravel()),axis=1)
    srcxy,_=rectangular_mesh(src_cols,src_rows,width,height)
    dstxy,_=rectangular_mesh(dst_cols,dst_rows,width,height)
    srcxy+=np.array((x_offset,y_offset));dstxy+=np.array((x_offset,y_offset))
    displacements=a.copy(); displacements[:,:,:2]-=srcxy.reshape(src_rows,src_cols,2)
    v=np.column_stack((dstxy,np.zeros(len(dstxy))))
    sy=np.linspace(0,1,src_rows);sx=np.linspace(0,1,src_cols)
    for channel in range(3):
        v[:,channel]+=RegularGridInterpolator((sy,sx),displacements[:,:,channel],
                            bounds_error=True)(positions)
    rv=v.reshape(dst_rows,dst_cols,3);ref=dstxy.reshape(dst_rows,dst_cols,2)
    rv[0,:,:2]=ref[0];rv[-1,:,:2]=ref[-1]
    rv[:,0,:2]=ref[:,0];rv[:,-1,:2]=ref[:,-1]
    return v


def basis_surfaces_v6(columns,rows,count):
    """Nested low-frequency 2D cosine basis, including 64 *distinct* modes."""
    if count not in (24,48,64):raise ValueError('Basis count must be 24, 48, or 64')
    modes=sorted(((kx*kx+ky*ky,kx,ky) for ky in range(9)
                 for kx in range(9) if kx+ky>0),key=lambda x:(x[0],x[1],x[2]))[:count]
    y,x=np.meshgrid(np.linspace(0,1,rows),np.linspace(0,1,columns),indexing='ij')
    return np.stack([np.cos(kx*np.pi*x)*np.cos(ky*np.pi*y)
                     for _,kx,ky in modes]),[(kx,ky) for _,kx,ky in modes]


def fit_basis_v6(initial,faces,target,args,*,count,steps,lr,snapshot=None,progress=None):
    """Preserves previous physical geometry when expanding 24 -> 48 -> 64."""
    import torch
    basis,modes=basis_surfaces_v6(args.columns,args.rows,count)
    b=torch.as_tensor(basis,dtype=torch.float64)
    base=torch.as_tensor(initial,dtype=torch.float64)
    ft=torch.as_tensor(faces,dtype=torch.int64)
    tt=torch.as_tensor(target/target.sum(),dtype=torch.float64)
    c=torch.nn.Parameter(torch.zeros(len(b),dtype=torch.float64))
    scale=float(args.basis_parameter_um)*1e-6
    def geometry():
        dz=torch.einsum('k,kij->ij',c,b)*scale
        return torch.cat((base[:,:2],base[:,2,None]+dz.reshape(-1,1)),dim=1)
    def loss():
        flux_loss,_=forward_training(geometry(),ft,tt,args,kind='dual')
        return flux_loss+args.coefficient_regularization*c.square().mean()
    hist=[]
    for i in range(1,steps+1):
        c.grad=None
        before_t=loss();before=float(before_t.detach())
        if not np.isfinite(before):raise FloatingPointError('Nonfinite basis training loss')
        before_t.backward()
        grad=c.grad.detach().clone()
        if not bool(torch.isfinite(grad).all()):raise FloatingPointError('Nonfinite basis gradient')
        delta=-grad/grad.abs().max().clamp_min(1e-15)
        old=c.detach().clone();accepted=False;attempts=0;reason='nondecreasing loss'
        for trial in range(args.backtracks):
            attempts+=1
            with torch.no_grad():c.copy_(old+lr*0.5**trial*delta)
            try:
                proposal=geometry().detach().numpy()
                hard_geometry(proposal,faces,args)
                with torch.no_grad():after=float(loss().detach())
                if np.isfinite(after) and after<before-max(1e-12,1e-12*abs(before)):
                    accepted=True;reason='accepted';break
            except (ValueError,RuntimeError,FloatingPointError) as exc:
                reason=str(exc)
        if not accepted:
            with torch.no_grad():c.copy_(old)
        with torch.no_grad():v=geometry().detach().numpy().copy();val=float(loss().detach())
        row={'step':i,'accepted':accepted,'reason':reason,'attempts':attempts,
             'training_loss':val,'basis_count':count}
        hist.append(row)
        if progress and (i==1 or i==steps or i%10==0):
            progress(f'basis_{count} {i}/{steps}: loss={val:.6g} accepted={accepted}')
        if snapshot and (i%args.save_every==0 or i==steps):snapshot(i,v,row)
    result=geometry().detach().numpy().copy();hard_geometry(result,faces,args)
    return result,{'history':hist,'accepted_steps':sum(int(r['accepted']) for r in hist),
                   'count':count,'modes':modes}


def _native_scores(vertices,faces,target,args):
    from experiments.ot_free_xyz.optimize import independent_flux
    from experiments.ot_free_xyz.v5_objectives import all_scores
    r=independent_flux(vertices,faces,width_m=args.width_m,height_m=args.height_m,
        distance_m=args.distance_m,n_glass=args.n_glass,
        detector_columns=args.detector_columns,detector_rows=args.detector_rows)
    return all_scores(r.image,target)


def _initializers(args,root,target,faces,progress):
    """Create raw Poisson, corrected Poisson, and two historical starting surfaces.

    Geometry Z datum shifts for historical surfaces also shift screen Z by the
    same amount. Original sources remain read only. No OT/Ceres execution.
    """
    xy,_=rectangular_mesh(args.columns,args.rows,args.source_width_m,args.source_height_m)
    xy[:,0]+=args.x_offset_m;xy[:,1]+=args.y_offset_m
    allseeds=make_height_seeds(target,columns=args.columns,rows=args.rows,
        width_m=args.source_width_m,height_m=args.source_height_m,
        distance_m=args.distance_m,n_glass=args.n_glass,
        backing_m=args.backing_mm*.001,max_sag_um=args.initial_sag_um,
        max_slope=args.initial_slope,smooth_pixels=args.seed_smoothing,
        lens_sag_cap_um=args.lens_sag_cap_um)
    raw_poisson=np.column_stack((xy,allseeds['poisson'].ravel()))
    hard_geometry(raw_poisson,faces,args)
    save_obj(root/'poisson_uncorrected.obj',raw_poisson,faces)
    # The raw arm must NOT inherit even a single irradiance-correction proposal.
    # Use a copy for the corrected arm and keep both starting meshes immutable.
    corrected=raw_poisson.copy()
    info={'poisson':{'initial_vertices':raw_poisson.copy(),'args':copy.copy(args),
                     'meta':{'method':'Poisson seed 0, no irradiance correction',
                             'preconditioning_attempts':0}},
          'poisson_corrected':{'initial_vertices':None,'args':copy.copy(args),
                     'meta':{'method':'Same Poisson seed 0, then ten attempted weighted-Poisson irradiance corrections',
                             'preconditioning_attempts':args.poisson_feedback_steps}}}
    feedback=[]
    correction_metrics=[]
    def correction_metric(pass_number, scores, accepted=None):
        v4=scores['v4'];dual=scores['dual']
        return {'pass':pass_number,'accepted':accepted,
                'v5_index':float(dual['index']),
                'v4_index':float(v4['index']),
                'v5_photometric':float(dual['photometric_score']),
                'raw_correlation':float(v4['raw']),
                'bright_received':float(v4['bright_feature_flux_incident_fraction']),
                'bright_target':float(v4['bright_feature_target_flux_fraction']),
                'background_excess':float(v4['background_excess_incident_fraction'])}
    initial_scores,_=_score(corrected,faces,target,args)
    correction_metrics.append(correction_metric(0,initial_scores))
    for i in range(args.poisson_feedback_steps):
        try:
            corrected,new=apply_correction(corrected,faces,target,args,
                floor=args.feedback_floor,max_shift_pixels=args.feedback_max_shift_pixels,
                smooth_px=args.feedback_smoothing,max_sag_um=args.feedback_max_sag_um,
                backtracks=args.feedback_backtracks)
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            new={'accepted':False,'reason':f'solver/geometry failure: {exc}'}
        feedback.append({'attempt':i+1,**new})
        # Score the actual retained surface, never the rejected proposal.
        current_scores,_=_score(corrected,faces,target,args)
        correction_metrics.append(correction_metric(i+1,current_scores,
                                                  bool(new.get('accepted'))))
        progress(f'Poisson-feedback {i+1}/{args.poisson_feedback_steps}: '
                 f'accepted={new.get("accepted")} {new.get("reason", "")}')
    hard_geometry(corrected,faces,args)
    info['poisson_corrected']['initial_vertices']=corrected.copy()
    with (root/'poisson_feedback_by_pass.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(correction_metrics[0]))
        writer.writeheader();writer.writerows(correction_metrics)
    info['poisson_corrected']['meta'].update({
        'feedback_history':feedback,
        'feedback_scores_by_pass':correction_metrics,
        'accepted_correction_passes':sum(bool(r['accepted']) for r in feedback),
        'identical_source_sha256':hashlib.sha256(raw_poisson.tobytes()).hexdigest()})
    save_obj(root/'poisson_after_feedback.obj',corrected,faces)
    if not args.saved_run_dir:
        raise ValueError('V6 4x3 comparison requires --latest or --run-dir for both references')
    from experiments.ot_free_xyz.legacy_saved_1c import (
        _read_obj,discover_saved_1c,regrid_saved_mesh)
    historical=Path(args.saved_run_dir)
    sources={'ot_ceres':historical/'optimized_surface.obj',
             'saved_1c':discover_saved_1c(historical)}
    cfg=json.loads((historical/'run.json').read_text())
    for name,path in sources.items():
        if path is None or not path.is_file():
            raise FileNotFoundError(f'Historical {name} mesh missing: {path}')
        vnative,fnative=_read_obj(path)
        nscore=_native_scores(vnative,fnative,target,args) if args.rescore_native else None
        v,fg,meta=regrid_saved_mesh(path,args.columns,args.rows,
                args.source_width_m,args.source_height_m,
                original_columns=int(cfg['columns']),original_rows=int(cfg['rows']))
        if not np.array_equal(fg,faces):raise RuntimeError('Historical regrid face layout mismatch')
        v[:,:2]+=np.array((args.x_offset_m,args.y_offset_m))
        offset=max(0.,args.backing_mm*.001+1e-5-float(v[:,2].min()))
        rargs=copy.copy(args)
        if offset:
            v[:,2]+=offset;rargs.distance_m+=offset
        hard_geometry(v,faces,rargs)
        scores,_=_score(v,faces,target,rargs)
        meta.update({'source_path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                     'native_scores':nscore,'regridded_scores':scores,
                     'z_datum_shift_m':offset,'screen_z_shift_m':offset,
                     'physical_screen_throw_preserved':True,
                     'geometry_conversion':'source optical OBJ (mm) -> regular physical XYZ grid (m); same XY aperture'})
        save_obj(root/(name+'_regridded.obj'),v,faces)
        info[name]={'initial_vertices':v,'args':rargs,'meta':meta}
        progress(f'{name} regridded: V5={scores["dual"]["index"]:.3f}, '
                 f'V4={scores["v4"]["index"]:.3f}; shift={offset*1e3:.3f}mm')
    return info


def run_v6(args,progress=print):
    start=time.perf_counter()
    if args.budget!=200 and not (args.allow_small_test and args.budget in (12,24)):
        raise ValueError('V6 4x3 runs exactly 200 refinement updates; only synthetic test permits 12/24')
    if not args.saved_run_dir:raise ValueError('Use --latest or --run-dir for 4x3 historical controls')
    if not args.allow_small_test and ((args.columns,args.rows)!=(256,352) or
        (args.detector_columns,args.detector_rows) not in ((256,256),(256,358))):
        raise ValueError('Full-size V6 requires 256x352 vertices and explicit detector layout')
    if not args.allow_small_test and args.poisson_feedback_steps!=10:
        raise ValueError('Production V6 4x3 requires exactly 10 attempted Poisson correction passes')
    if not (0<=args.poisson_feedback_steps<=24):raise ValueError('Invalid Poisson feedback count')
    if args.poisson_feedback_steps>0 and args.feedback_floor<=0:raise ValueError('Feedback floor must be positive')
    selected=[]
    if args.only:
        for token in args.only.split(','):
            token=token.strip().lower()
            if token not in (f'{seed}_{method.lower()}' for seed in INITIALIZERS for method in METHODS):
                raise ValueError('Invalid --only pair '+token)
            if token in selected:raise ValueError('Duplicate --only pair')
            selected.append(token)
    else:selected=[f'{seed}_{method.lower()}' for seed in INITIALIZERS for method in METHODS]
    root=Path(args.output_dir).resolve()
    if root.exists() and any(root.iterdir()):raise FileExistsError('Output directory must be new or empty')
    configure_geometry(args)
    root.mkdir(parents=True,exist_ok=True)
    report={'status':'running','workflow':'rune_ot_free_xyz_v6_4x3',
            'comparison':'4 initializers x 3 refinement methods (12 total)',
            'selected_runs':selected,'budget_per_run':args.budget,
            'initialization_policy':'Poisson seed 0 is evaluated BOTH uncorrected and after exactly 10 independently logged attempted weighted irradiance correction passes; 3 arms per Poisson variant receive their own common starting geometry. Correction passes are excluded from each matched 200-step refinement budget. Historical OT/Ceres/1C references are read-only and explicitly regridded.',
            'schedules':{method:plan(method,args.budget) for method in METHODS},
            'configuration':{},'source_hashes':{},'initializers':{},'runs':{},'records':[]}
    (root/'run_status.json').write_text(json.dumps({'status':'running'})+'\n')
    csvpath=root/'comparison_by_step.csv'
    summary_path=root/'summary.csv'
    columns=('run','initializer','method','step','stage','local_step','stage_mesh',
             'v5_index','v4_index','v5_photometric','raw_corr','edge_corr','highpass_corr',
             'bright_received','bright_expected','background_excess','capture','mse',
             'tv_distance','accepted','training_loss','seconds_since_run_start')
    rows=[]
    def persist():
        with csvpath.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
        summaries=[]
        for rid,entry in report['runs'].items():
            if entry.get('status')!='complete':continue
            observed=[r for r in rows if r['run']==rid]
            if not observed:continue
            base=next((r for r in observed if r['step']==0),None)
            final=entry['final_record']
            summaries.append({'run':rid,'initializer':entry['initializer'],
                'method':entry['method'],'refinement_attempts':entry['attempted_refinement_updates'],
                'v5_initial':base['v5_index'],'v5_final':final['v5_index'],
                'v5_gain':final['v5_index']-base['v5_index'],
                'v4_initial':base['v4_index'],'v4_final':final['v4_index'],
                'raw_initial':base['raw_corr'],'raw_final':final['raw_corr'],
                'bright_initial':base['bright_received'],'bright_final':final['bright_received'],
                'bright_target':final['bright_expected'],
                'background_initial':base['background_excess'],
                'background_final':final['background_excess'],
                'elapsed_seconds':entry['elapsed_seconds']})
        if summaries:
            with summary_path.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
        (root/'report.json').write_text(json.dumps(_convert(report),indent=2)+'\n')
    try:
        target,layout=target_on_detector(args.target,args)
        target=target.astype(np.float64)
        if not np.isfinite(target).all() or target.sum()<=0:raise ValueError('Invalid target flux')
        report['configuration']=_convert(vars(args));report['target_layout']=layout
        report['source_hashes']['target_sha256']=hashlib.sha256(Path(args.target).read_bytes()).hexdigest()
        exposure=float(np.percentile(target/target.sum(),99.5))
        np.save(root/'target_flux.npy',target/target.sum());save_image(root/'target.png',target/target.sum(),exposure)
        _,faces=rectangular_mesh(args.columns,args.rows,args.source_width_m,args.source_height_m)
        starts=_initializers(args,root,target,faces,progress)
        for name,data in starts.items():
            initial=data['initial_vertices'];own_args=data['args']
            scores,img=_score(initial,faces,target,own_args)
            save_image(root/(name+'_start.png'),img,exposure)
            report['initializers'][name]={**data['meta'],
                    'vertex_sha256':hashlib.sha256(initial.tobytes()).hexdigest(),
                    'initial_scores':scores,
                    'max_z_m':float(initial[:,2].max()),'min_z_m':float(initial[:,2].min())}
        # Both Poisson start variants are scored and saved independently above.
        # They intentionally share the same uncorrected source, NOT the same
        # potentially corrected surface.
        persist()
        for run_id in selected:
            seed,method_code=run_id.rsplit('_',1)
            method=method_code.upper()
            origin=starts[seed]['initial_vertices'].copy()
            own_args=copy.copy(starts[seed]['args'])
            own_args.save_every=25 if args.budget==200 else max(1,args.budget//6)
            run_start=time.perf_counter()
            hist=[]
            report['runs'][run_id]={'initializer':seed,'method':method,
                 'starting_sha256':hashlib.sha256(origin.tobytes()).hexdigest(),
                 'schedule':plan(method,args.budget),'history':hist,'status':'running'}
            folder=root/run_id;folder.mkdir(exist_ok=True)
            def checkpoint(step,stage,local_step,v,*,cols=args.columns,rs=args.rows,
                           accepted=None,training_loss=None):
                if (cols,rs)==(args.columns,args.rows):evaluated=v.copy()
                else:evaluated=interpolate_vertices(v,cols,rs,args.columns,args.rows,
                    args.source_width_m,args.source_height_m,args.x_offset_m,args.y_offset_m)
                hard_geometry(evaluated,faces,own_args)
                scores,flux=_score(evaluated,faces,target,own_args)
                s=scores['v4'];d=scores['dual']
                record={'run':run_id,'initializer':seed,'method':method,'step':step,
                    'stage':stage,'local_step':local_step,'stage_mesh':f'{cols}x{rs}',
                    'v5_index':d['index'],'v4_index':s['index'],
                    'v5_photometric':d['photometric_score'],'raw_corr':s['raw'],
                    'edge_corr':s['edge'],'highpass_corr':s['highpass'],
                    'bright_received':s['bright_feature_flux_incident_fraction'],
                    'bright_expected':s['bright_feature_target_flux_fraction'],
                    'background_excess':s['background_excess_incident_fraction'],
                    'capture':s['capture'],'mse':s['mse'],'tv_distance':s['tv_distance'],
                    'accepted':accepted,'training_loss':training_loss,
                    'seconds_since_run_start':round(time.perf_counter()-run_start,2)}
                rows.append(record);report['records'].append(record)
                stem=f'step_{step:03d}'
                np.save(folder/(stem+'.npy'),evaluated)
                save_image(folder/(stem+'.png'),flux,exposure)
                (folder/(stem+'.json')).write_text(json.dumps({'record':record,'scores':scores},indent=2)+'\n')
                progress(f'{run_id} {step}/{args.budget} {stage}: '
                    f'V5={d["index"]:.3f} V4={s["index"]:.3f} '
                    f'bright={s["bright_feature_flux_incident_fraction"]:.2%}')
                persist()
            def callback(offset,stage,cols,rs):
                def writer(local_step,v,row):
                    checkpoint(offset+local_step,stage,local_step,v,
                        cols=cols,rs=rs,accepted=row.get('accepted'),
                        training_loss=row.get('training_loss'))
                return writer
            try:
                checkpoint(0,'initial_surface',0,origin)
                if method=='A':
                    cur,h=optimize_xyz(origin,faces,target,own_args,
                        steps=args.budget,kind='dual',progress=progress,
                        snapshot=callback(0,'full_xyz',args.columns,args.rows))
                    hist.append({'stage':'full_xyz','history':h})
                elif method=='B':
                    cur=origin.copy();off=0
                    for count,n in zip((24,48,64),plan('B',args.budget)[:3]):
                        cur,h=fit_basis_v6(cur,faces,target,own_args,count=count,steps=n,
                            lr=own_args.basis_learning_rate,
                            snapshot=callback(off,f'basis_{count}',args.columns,args.rows),
                            progress=progress)
                        hist.append({'stage':f'basis_{count}','history':h})
                        off+=n
                    n=plan('B',args.budget)[3]
                    cur,h=optimize_xyz(cur,faces,target,own_args,steps=n,kind='dual',
                        progress=progress,snapshot=callback(off,'full_xyz',args.columns,args.rows))
                    hist.append({'stage':'full_xyz','history':h})
                else:
                    cur=origin.copy();cols=args.columns;rs=args.rows;off=0
                    for (dstc,dstr),n in zip(stage_sizes(args.columns,args.rows,
                        allow_small_test=args.allow_small_test),plan('C',args.budget)):
                        cur=interpolate_vertices(cur,cols,rs,dstc,dstr,
                              args.source_width_m,args.source_height_m,
                              args.x_offset_m,args.y_offset_m)
                        stage_args=copy.copy(own_args);stage_args.columns=dstc;stage_args.rows=dstr
                        _,stage_faces=rectangular_mesh(dstc,dstr,args.source_width_m,args.source_height_m)
                        hard_geometry(cur,stage_faces,stage_args)
                        cur,h=optimize_xyz(cur,stage_faces,target,stage_args,
                            steps=n,kind='dual',progress=progress,
                            snapshot=callback(off,f'mesh_{dstc}x{dstr}',dstc,dstr))
                        hist.append({'stage':f'mesh_{dstc}x{dstr}','history':h})
                        cols=dstc;rs=dstr;off+=n
                hard_geometry(cur,faces,own_args)
                save_obj(folder/'final_surface.obj',cur,faces)
                run_info=report['runs'][run_id]
                run_info.update({'status':'complete','elapsed_seconds':time.perf_counter()-run_start,
                                 'final_sha256':hashlib.sha256(cur.tobytes()).hexdigest(),
                                 'attempted_refinement_updates':args.budget,
                                 'initial_preconditioning_excluded':True,
                                 'final_record':rows[-1]})
                persist()
            except BaseException as exc:
                report['runs'][run_id].update({'status':'error','error':str(exc)})
                persist();raise
        report['status']='complete';report['elapsed_seconds']=time.perf_counter()-start
        persist();(root/'run_status.json').write_text(json.dumps({'status':'complete','report':'report.json'})+'\n')
        return report
    except BaseException as exc:
        report['status']='error';report['error']=str(exc)
        persist();(root/'run_status.json').write_text(json.dumps({'status':'error','error':str(exc)})+'\n')
        raise


def parser():
    p=v5_parser()
    p.description=__doc__
    p.set_defaults(output_dir=Path('build/ot_free_xyz_v6_twelve_way'),
        full_steps=0,v4_full_steps=0,seeded_full_steps=0,compare_seeded=False)
    p.add_argument('--budget',type=int,default=200,
        help='Exactly 200 refinement attempts per run (12/24 only with --allow-small-test)')
    p.add_argument('--only',default='',help='Optional comma-separated run IDs, e.g. poisson_a,poisson_corrected_b,ot_ceres_c')
    p.add_argument('--poisson-feedback-steps',type=int,default=10,
        help='10 attempted weighted-Poisson corrections for separate poisson_corrected initializer; excluded from 200 refinement steps')
    p.add_argument('--feedback-floor',type=float,default=.05)
    p.add_argument('--feedback-max-shift-pixels',type=float,default=.5)
    p.add_argument('--feedback-smoothing',type=float,default=2.)
    p.add_argument('--feedback-max-sag-um',type=float,default=80.)
    p.add_argument('--feedback-backtracks',type=int,default=9)
    p.add_argument('--rescore-native',action='store_true',
        help='Expensive extra independent flux scoring on full native historical meshes; regridded reference scoring always runs')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.latest and args.run_dir:raise SystemExit('Use --latest OR --run-dir')
    if not (args.latest or args.run_dir):
        raise SystemExit('Twelve-way comparison requires --latest or --run-dir')
    from experiments.ot_free_xyz.legacy_saved_1c import latest_saved_run
    run=Path(args.run_dir).resolve() if args.run_dir else latest_saved_run(Path(args.repo).resolve())
    cfg=json.loads((run/'run.json').read_text())
    args.target=run.parent.parent/'targets'/cfg['target_id']/'density.txt'
    args.saved_run_dir=run
    args.width_m=float(cfg.get('width_mm',63.5))*.001
    args.height_m=float(cfg.get('height_mm',88.9))*.001
    args.distance_m=float(cfg['distance_m'])
    args.n_glass=float(cfg.get('n_glass',1.4585))
    if args.portrait_comparison:
        args.detector_columns=256;args.detector_rows=358;args.margin_percent=5.
        args.strict_aspect=True;args.target_layout_mode='portrait_contain'
    if not Path(args.target).is_file():raise FileNotFoundError(args.target)
    return run_v6(args)


if __name__=='__main__':main()
