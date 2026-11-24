#!/usr/bin/env python3
"""Rune Studio V4, independent OT-free seeded XYZ caustic design (research only).

Physical aperture: 63.5 x 88.9 mm; intended image: 1x portrait card;
measured detector: same 5:7 aspect ratio, 5% external margin per side;
array: 256 x 358 detector; 256 x 352 surface vertices.

Seven methods x three reproducible initialization perturbations; independently
rank 21 physical surfaces by official flux edge-first optical index; discard
only effectively exact geometry AND projection duplicates; optimize the top five
under IDENTICAL joint XYZ corrections; re-evaluate at step 30 (not best prior
checkpoint), continue the winner on explicit --full-steps request.

The official index is a *ranking tool*, not a guarantee of visual legibility.
This pipeline does not compute, import, or obtain OT initial geometry.
Patent-clearance is NOT asserted.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageOps

from experiments.ot_free_xyz.optimize import (
    rectangular_mesh, seeded_height_variation, restart_seed_ids, independent_flux,
    optimize, save_image, save_obj, save_stl, build_plate, mesh_is_watertight,
    image_metrics, load_target,
)
from optics.ot_free_initialization import make_height_seeds, normalized_target
from refinement_quality import optical_index, WEIGHTS
from forward_raytrace_image import quality_diagnostics

METHODS=(
    'poisson','poisson_inverted','multiscale_poisson',
    'heightmap','lowpass_heightmap','fourier_low_frequency','quadratic_freeform',
)
CHECKPOINTS=(0,10,20,30)


def configure_geometry(args):
    """Never silently change surface/detector resolution or target dimensions."""
    if min(args.columns,args.rows)<4 or min(args.detector_columns,args.detector_rows)<16:
        raise ValueError('Invalid explicit mesh/detector grid; no automatic fallback')
    if args.columns>1024 or args.rows>1024:
        raise ValueError('Surface mesh >1024 unsupported; no automatic fallback')
    if not 0 <= args.margin_percent < 40 or args.magnification<=0:
        raise ValueError('Invalid detector margin or projection magnification')
    if args.width_m<=0 or args.height_m<=0 or args.distance_m<=args.backing_mm*.001:
        raise ValueError('Invalid physical dimensions or backing/distance')
    if (getattr(args,'xy_update_scale',1.)<=0 or getattr(args,'z_update_scale',1.)<=0
        or getattr(args,'lens_sag_cap_um',1.)<=0):
        raise ValueError('Invalid XYZ update scales or lens sag limit')
    if args.learning_rate<=0 or args.short_steps!=30 or args.steps!=30 or args.shortlist!=5:
        raise ValueError('V3 selection protocol requires exactly 5 candidates and 30 short steps')
    if args.full_steps<0 or args.full_steps>10000 or args.backtracks<1:
        raise ValueError('Invalid optimization settings')
    if args.detector_columns/args.detector_rows>0 and args.strict_aspect:
        # Detector ROW count should approximate image physical ratio (± one raster pixel)
        expected=args.detector_columns*args.height_m/args.width_m
        if abs(args.detector_rows-expected)>1.0:
            raise ValueError(f'Detector array distorts image-plane sampling: desired ~{expected:.1f} rows')
    ids=restart_seed_ids(args)
    if len(ids)!=3 or 0 not in ids:
        raise ValueError('V3 requires exactly 3 unique seeds, including unperturbed seed 0')
    args.source_width_m=args.width_m
    args.source_height_m=args.height_m
    args.projected_width_m=args.width_m*args.magnification
    args.projected_height_m=args.height_m*args.magnification
    frac=args.margin_percent/100.
    args.width_m=args.projected_width_m*(1+2*frac)  # physical detector extent
    args.height_m=args.projected_height_m*(1+2*frac)
    args.x_offset_m=(args.width_m-args.source_width_m)/2.
    args.y_offset_m=(args.height_m-args.source_height_m)/2.
    if args.detector_columns>4096 or args.detector_rows>4096:
        raise ValueError('Detector >4096 unsupported; no automatic fallback')
    return args


def _image_density(path, inverted):
    path=Path(path)
    if path.suffix.lower() in ('.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'):
        with Image.open(path) as im:
            a=np.asarray(im.convert('L'),np.float64)
    else:
        # Official Rune Studio immutable target density: n followed by n*n values
        with path.open() as f:
            side=int(f.readline().strip())
            a=np.fromstring(f.read(),sep=' ')
        if len(a)!=side*side:
            raise ValueError('Saved density file has wrong number of entries')
        a=a.reshape(side,side)
    if inverted: a=float(a.max())-a
    if not np.isfinite(a).all() or np.any(a<0) or np.max(a)<=0:
        raise ValueError('Image must contain finite positive target irradiance')
    return a


def target_on_detector(target_path, args):
    """Preserve the image's aspect ratio; zero-pad empty space and 5% border.

    The detector's physical dimensions are separate from the card aperture.
    Effective pixel shape reflects real physical millimeter sampling. The
    desired projection itself is 5:7; arbitrary source images are contained,
    NEVER stretched into a different aspect ratio.
    """
    image=_image_density(target_path,args.invert)
    cols,rows=args.detector_columns,args.detector_rows
    frac=args.margin_percent/100.
    active_w=max(1,round(cols/(1+2*frac)))
    active_h=max(1,round(rows/(1+2*frac)))
    # Preserve relative intensity and genuine zeros through Float-mode PIL.
    pil=Image.fromarray(image.astype('float32'),mode='F')
    layout_mode=getattr(args,'target_layout_mode','portrait_contain')
    if layout_mode=='legacy_square_raster':
        if cols!=rows or args.margin_percent!=0:
            raise ValueError('Legacy square-raster comparison needs square detector raster and zero margin')
        # This reproduces the prior square-raster target mapping onto the full
        # physical (possibly rectangular) screen, without adding new letterboxing.
        contained=pil.resize((cols,rows),resample=Image.Resampling.BILINEAR)
    elif layout_mode=='portrait_contain':
        contained=ImageOps.contain(pil,(active_w,active_h),method=Image.Resampling.BILINEAR)
    else:raise ValueError(f'Unknown target layout: {layout_mode}')
    canvas=np.zeros((rows,cols),dtype=np.float64)
    l=(cols-contained.width)//2; b=(rows-contained.height)//2
    canvas[b:b+contained.height,l:l+contained.width]=np.asarray(contained,dtype=float)
    # Arrays are bottom-up for optical +y; ordinary PNG files are top-down.
    if Path(target_path).suffix.lower()!='.txt': canvas=np.flipud(canvas)
    return normalized_target(canvas),{
        'original_pixels':[int(image.shape[1]),int(image.shape[0])],
        'contained_pixels':[contained.width,contained.height],
        'detector_pixels':[cols,rows],
        'image_roi_pixels':[l,b,contained.width,contained.height],
        'transform':('historical square raster / rectangular physical bounds; reproduces prior non-square pixel pitch'
                     if layout_mode=='legacy_square_raster' else
                     'aspect-preserving containment and black padding; no image stretching'),
        'layout_mode':layout_mode,
        'target_background_floor':0.0,
    }


def official_score(image,target):
    """Version 2: edge-first + real dark-region leakage penalty.

    Legacy 45/30/15/10 is retained alongside V2 for meaningful comparisons.
    Correlation zero earns ZERO similarity points in V2, not half credit.
    """
    target=np.asarray(target,dtype=float)/np.asarray(target,dtype=float).sum()
    observed=np.asarray(image,dtype=float)
    diag=quality_diagnostics(observed.copy(),target.copy())
    comps={'edge':diag['edge_correlation_raw'],
           'raw':diag['multiscale_correlation']['0.0'],
           'highpass':diag['highpass_correlation_raw'],
           'capture':float(observed.sum())}
    legacy=(optical_index(comps) if all(v is not None and np.isfinite(v)
            for v in comps.values()) else None)
    dark=target<(target.min()+.15*(target.max()-target.min()))
    background_excess=float(np.maximum(observed-target,0)[dark].sum())
    background_flux=float(observed[dark].sum())
    bright=~dark
    bright_received=float(observed[bright].sum())
    bright_expected=float(target[bright].sum())
    # Bounded: 40% edges, 25% overall, 15% details, 10% captured power,
    # 10% light NOT spilled above the desired dark-region target.
    weights={'edge':.40,'raw':.25,'highpass':.15,'capture':.10,'background':.10}
    if all(v is not None and np.isfinite(v) for v in comps.values()):
        components={k:max(0.,min(1.,float(comps[k]))) for k in ('edge','raw','highpass')}
        components['capture']=max(0.,min(1.,comps['capture']))
        components['background']=max(0.,1.-background_excess)
        index=100.*sum(weights[k]*components[k] for k in weights)
    else:index=None
    return {**comps,'index':index,'legacy_index':legacy,**image_metrics(observed,target),
        'background_excess_incident_fraction':background_excess,
        'background_flux_incident_fraction':background_flux,
        'bright_feature_flux_incident_fraction':bright_received,
        'bright_feature_target_flux_fraction':bright_expected,
        'index_weights':weights,
        'index_version':'rune-flux-edge-background-v2',
        'legacy_index_version':'rune-detail-v1',
        'forward_model':'independent_forward_only_triangle_flux',
        'normalization':'incident_flux_not_captured_flux',
    }


def score_geometry(v,faces,target,args):
    validate_geometry(v,faces,args)
    result=independent_flux(v,faces,pixels=None, width_m=args.width_m,
        height_m=args.height_m,distance_m=args.distance_m,n_glass=args.n_glass,
        detector_columns=args.detector_columns,detector_rows=args.detector_rows)
    return official_score(result.image,target),result.image


def validate_geometry(v,faces,args):
    v=np.asarray(v,dtype=float)
    if v.shape!=(args.rows*args.columns,3) or not np.isfinite(v).all():
        raise ValueError('Invalid XYZ vertices')
    if v[:,2].min()<args.backing_mm*.001-1e-9 or v[:,2].max()>=args.distance_m:
        raise ValueError('Optical face violates glass backing or screen distance')
    tri=v[faces]
    twice=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2]
    base=(args.source_width_m/(args.columns-1)*args.source_height_m/(args.rows-1))
    if not np.isfinite(twice).all() or np.min(twice)<.35*base:
        raise ValueError('XY triangle inverted or too small')
    if np.any(v[:,0]<-1e-9) or np.any(v[:,0]>args.width_m+1e-9) or np.any(v[:,1]<-1e-9) or np.any(v[:,1]>args.height_m+1e-9):
        raise ValueError('Surface outside measured detector coordinate frame')
    if abs(twice.sum()/2-args.source_width_m*args.source_height_m)>args.source_width_m*args.source_height_m*1e-7:
        raise ValueError('Incident area changed; source aperture boundary must remain fixed')


def _correlation(a,b):
    av=np.asarray(a,dtype=float).ravel();bv=np.asarray(b,dtype=float).ravel()
    av=av-av.mean(); bv=bv-bv.mean()
    den=np.linalg.norm(av)*np.linalg.norm(bv)
    return float(np.dot(av,bv)/den) if den>1e-15 else (1. if np.allclose(a,b,rtol=0,atol=1e-15) else -1.)


def is_near_duplicate(a,b,*,threshold=.999,geom_relative=1e-7):
    """Only reject if BOTH images and actual 3D coordinates essentially agree.

    Projection correlation by itself never suppresses geometrically distinct
    seeds, regardless of how similar their illumination patterns may look.
    """
    if _correlation(a['image'],b['image'])<threshold:
        return False
    va,vb=a['vertices'],b['vertices']
    if va.shape!=vb.shape:return False
    # Real 3D discrepancy in units of physical card dimensions, not arbitrary
    # image normalization: 1e-7 m = 100 nm in physical XYZ coordinates.
    return float(np.max(np.abs(va-vb)))<=geom_relative


def _rank_key(item):
    value=item['scores']['index']
    return (-float(value) if value is not None else float('inf'),
            item['method'],item['seed'])


def initial_candidates(target,args,progress=None):
    xy,faces=rectangular_mesh(args.columns,args.rows,args.source_width_m,args.source_height_m)
    xy[:,0]+=args.x_offset_m;xy[:,1]+=args.y_offset_m
    seeds=make_height_seeds(target,columns=args.columns,rows=args.rows,
        width_m=args.source_width_m,height_m=args.source_height_m,
        distance_m=args.distance_m,n_glass=args.n_glass,
        backing_m=args.backing_mm/1000,max_sag_um=args.initial_sag_um,
        max_slope=args.initial_slope,smooth_pixels=args.seed_smoothing)
    if set(METHODS)!=set(seeds)-{'flat'}:
        raise RuntimeError('Unexpected initializer family set; check implementation')
    ranking=[];all_results=[]
    for method in METHODS:
        for seed in restart_seed_ids(args):
            v=np.column_stack((xy,seeded_height_variation(seeds[method],seed,args).ravel()))
            rec={'method':method,'seed':seed,'candidate_id':f'{method}__seed_{seed}'}
            try:
                metrics,image=score_geometry(v,faces,target,args)
                rec.update(valid=True,scores=metrics,vertices=v,image=image)
                ranking.append(rec)
                if progress:progress(f'INITIAL {method} seed {seed}: index={metrics["index"]} MSE={metrics["mse"]:.6g}')
            except (ValueError,FloatingPointError) as err:
                rec.update(valid=False,error=str(err))
                if progress:progress(f'INITIAL {method} seed {seed}: INVALID {err}')
            all_results.append(rec)
    ranking.sort(key=_rank_key)
    chosen=[];excluded=[]
    for candidate in ranking:
        if candidate['scores']['index'] is None:
            excluded.append({'candidate_id':candidate['candidate_id'],'reason':'undefined optical index'});continue
        match=next((s for s in chosen if is_near_duplicate(candidate,s,
            threshold=args.duplicate_correlation,geom_relative=args.duplicate_geometry_m)),None)
        if match:
            excluded.append({'candidate_id':candidate['candidate_id'],
                'reason':'near-exact image AND XYZ geometry match',
                'matches':match['candidate_id']})
        else:chosen.append(candidate)
    shortlist=chosen[:args.shortlist]
    if len(shortlist)!=args.shortlist:
        raise RuntimeError(f'Only {len(shortlist)} valid distinct candidates; need {args.shortlist}')
    return shortlist,all_results,excluded,faces


def _summary(r):
    return {k:v for k,v in r.items() if k not in ('vertices','image')}


def short_trials(shortlist,faces,target,args,out,progress=None):
    trials=[]
    for candidate in shortlist:
        id=candidate['candidate_id']
        start=candidate['vertices']
        folder=out/'short_trials'/id
        folder.mkdir(parents=True,exist_ok=False)
        save_obj(folder/'initial.obj',start,faces)
        checkpoints=[{'step':0,'scores':candidate['scores']}]
        def snap(step,verts):
            valid_error=None
            try:
                metric,image=score_geometry(verts,faces,target,args)
            except (ValueError,FloatingPointError) as e:
                valid_error=str(e);metric={'index':None}
            checkpoints.append({'step':step,'scores':metric,'invalid_reason':valid_error})
            if progress:progress(f'  {id}: step {step} flux index={metric.get("index")}')
        result,train=optimize(start,faces,target,args,force_full_steps=True,
            snapshot=snap,validate_candidate=validate_geometry,progress=lambda row:progress(f'  {id}: optimizer step {row["step"]}, accepted={row["accepted"]}, loss={row["loss"]:.5g}') if progress else None)
        validate_geometry(result,faces,args)
        final,projection=score_geometry(result,faces,target,args)
        if train['attempted_steps']!=args.short_steps:
            raise RuntimeError('Short trial did not execute all 30 attempted steps')
        # Even if an earlier checkpoint was better, ONLY the step-30 geometry is retained.
        if checkpoints[-1]['step']!=args.short_steps:raise RuntimeError('Missing final step checkpoint')
        save_obj(folder/'step_30.obj',result,faces)
        save_image(folder/'step_30_flux.png',projection,float(np.percentile(target/target.sum(),99.5)))
        (folder/'trial.json').write_text(json.dumps({'initial':candidate['scores'],
            'final_step_30':final,'checkpoints':checkpoints,'training':train},indent=2)+'\n')
        trials.append({'candidate_id':id,'method':candidate['method'],'seed':candidate['seed'],
            'initial':candidate['scores'],'final':final,'checkpoints':checkpoints,
            'training':train,'vertices':result,'image':projection})
    trials.sort(key=lambda r:(-r['final']['index'] if r['final']['index'] is not None else float('inf'),r['candidate_id']))
    if trials[0]['final']['index'] is None:raise RuntimeError('All shortlisted finals have undefined scores')
    return trials


def run_v3(args,progress=print):
    started=time.perf_counter()
    configure_geometry(args)
    if args.target is None:raise ValueError('--target is required')
    target,layout=target_on_detector(args.target,args)
    out=Path(args.output_dir)
    if out.exists() and any(out.iterdir()):raise FileExistsError('Output directory must be empty')
    # No mutation to saved project files, optimizer source, or project backups.
    out.mkdir(parents=True,exist_ok=True)
    metadata={'status':'running','workflow':'rune_ot_free_xyz_v4',
       'source_sha256':hashlib.sha256(Path(args.target).read_bytes()).hexdigest(),
       'options':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
       'target_layout':layout,'simulation':'ideal +Z monochromatic collimated',
       'no_optimal_transport':True,
       'primary_metric':'independent deterministic edge-background index v2; historical 45/30/15/10 separately retained',
       'selection':'five globally ranked distinct initializers; step-30 score only',
       'limitations':['No patent legal clearance claimed',
          'Source target layout explicitly recorded; portrait mode contains/pads, benchmark legacy mode reproduces square raster',
          'Ray-trace verification not automatically executed in this research experiment']}
    (out/'run_status.json').write_text(json.dumps(metadata,indent=2)+'\n')
    try:
        shortlist,all_candidates,excluded,faces=initial_candidates(target,args,progress)
        trials=short_trials(shortlist,faces,target,args,out,progress)
        winner=trials[0]
        score30=winner['final']
        final=winner['vertices'].copy()
        full=None
        if args.full_steps:
            full_args=SimpleNamespace(**vars(args));full_args.steps=args.full_steps
            progress(f'FULL XYZ starting from {winner["candidate_id"]}, steps={full_args.steps}')
            source_seed=next(c['vertices'] for c in shortlist if c['candidate_id']==winner['candidate_id'])
            def validate_cumulative(v,f,config):
                validate_geometry(v,f,config)
                pitch_x=config.source_width_m/(config.columns-1)
                pitch_y=config.source_height_m/(config.rows-1)
                if np.max(np.abs(v[:,0]-source_seed[:,0])) > config.max_xy_pitch*pitch_x+1e-10:
                    raise ValueError('Full refinement exceeded cumulative X bound')
                if np.max(np.abs(v[:,1]-source_seed[:,1])) > config.max_xy_pitch*pitch_y+1e-10:
                    raise ValueError('Full refinement exceeded cumulative Y bound')
                if np.max(np.abs(v[:,2]-source_seed[:,2])) > config.max_z_change_um*1e-6+1e-10:
                    raise ValueError('Full refinement exceeded cumulative Z bound')
            final,full=optimize(final,faces,target,full_args,force_full_steps=True,
                validate_candidate=validate_cumulative,progress=lambda r:progress(f'  FULL step {r["step"]}, loss {r["loss"]:.6g}'))
        validate_geometry(final,faces,args)
        final_score,final_flux=score_geometry(final,faces,target,args)
        plate,plate_faces=build_plate(final,faces,args.columns,args.rows)
        if not mesh_is_watertight(plate_faces):raise ValueError('Exported solid is not watertight')
        save_obj(out/'selected_step_30_surface.obj',winner['vertices'],faces)
        save_obj(out/'optimized_surface.obj',final,faces)
        save_obj(out/'optimized_plate.obj',plate,plate_faces)
        save_stl(out/'optimized_plate.stl',plate,plate_faces)
        exposure=float(np.percentile(target/target.sum(),99.5))
        save_image(out/'prepared_target.png',target/target.sum(),exposure)
        save_image(out/'optimized_flux_projection.png',final_flux,exposure)
        np.save(out/'target_flux.npy',target/target.sum())
        np.save(out/'optimized_flux.npy',final_flux)
        report={**metadata,'status':'complete','candidate_count':len(all_candidates),
            'valid_candidate_count':sum(x['valid'] for x in all_candidates),
            'all_candidates':[_summary(x) for x in all_candidates],
            'duplicate_exclusions':excluded,
            'shortlist':[_summary(x) for x in shortlist],
            'short_trials':[_summary(x) for x in trials],
            'winner':winner['candidate_id'],
            'winner_index_at_step30':score30['index'],
            'final_flux_score':final_score,
            'full_training':full,
            'elapsed_seconds':time.perf_counter()-started,
            'actual_geometry':{'surface_vertices':[args.columns,args.rows],
              'surface_triangles':len(faces),'detector_pixels':[args.detector_columns,args.detector_rows],
              'physical_aperture_mm':[args.source_width_m*1000,args.source_height_m*1000],
              'desired_projection_mm':[args.projected_width_m*1000,args.projected_height_m*1000],
              'detector_mm':[args.width_m*1000,args.height_m*1000],
              'margin_percent_each_side':args.margin_percent,
              'target_layout_mode':getattr(args,'target_layout_mode','portrait_contain'),
              'magnification':args.magnification,'coordinate_frame':'detector lower-left = (0,0); card aperture centered'},
        }
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        with (out/'candidate_scores.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['method','seed','valid','initial_index','mse','reason'])
            for c in all_candidates:
                sc=c.get('scores',{});writer.writerow([c['method'],c['seed'],c['valid'],sc.get('index'),sc.get('mse'),c.get('error','')])
        with (out/'short_trials.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['candidate_id','step0_index','step30_index','step30_mse','attempted_steps'])
            for t in trials:writer.writerow([t['candidate_id'],t['initial']['index'],t['final']['index'],t['final']['mse'],t['training']['attempted_steps']])
        (out/'run_status.json').write_text(json.dumps({'status':'complete','report':'report.json'},indent=2)+'\n')
        progress(f'V4 WINNER: {winner["candidate_id"]}, index at STEP 30: {score30["index"]:.4f}; final index {final_score["index"]:.4f}')
        return report
    except BaseException as error:
        (out/'run_status.json').write_text(json.dumps({'status':'error','error':str(error),'initial_configuration':metadata},indent=2)+'\n')
        raise


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--columns',type=int,default=256)
    p.add_argument('--rows',type=int,default=352)
    p.add_argument('--detector-columns',type=int,default=256)
    p.add_argument('--detector-rows',type=int,default=358)
    p.add_argument('--width-m',type=float,default=.0635)
    p.add_argument('--height-m',type=float,default=.0889)
    p.add_argument('--margin-percent',type=float,default=5.0)
    p.add_argument('--magnification',type=float,default=1.0)
    p.add_argument('--distance-m',type=float,default=.30)
    p.add_argument('--n-glass',type=float,default=1.4585)
    p.add_argument('--backing-mm',type=float,default=3.0)
    p.add_argument('--restart-seeds',default='0,17,29')
    p.add_argument('--restart-perturbation',type=float,default=.008)
    p.add_argument('--restart-smooth',type=float,default=8.)
    p.add_argument('--seed-smoothing',type=float,default=1.0)
    p.add_argument('--initial-sag-um',type=float,default=250.0)
    p.add_argument('--lens-sag-cap-um',type=float,default=4000.0)
    p.add_argument('--initial-slope',type=float,default=.12)
    p.add_argument('--shortlist',type=int,default=5)
    p.add_argument('--short-steps',type=int,default=30)
    p.add_argument('--steps',type=int,default=30,help='Internal short-trial steps, fixed at 30')
    p.add_argument('--full-steps',type=int,default=0,help='Extra full XYZ steps after winner selection; 0 means selection only')
    p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--backtracks',type=int,default=12)
    p.add_argument('--patience',type=int,default=8)
    p.add_argument('--max-xy-pitch',type=float,default=.15)
    p.add_argument('--max-z-change-um',type=float,default=200.)
    p.add_argument('--edge-weight',type=float,default=.10)
    p.add_argument('--edge-corr-weight',type=float,default=.5)
    p.add_argument('--raw-corr-weight',type=float,default=.4)
    p.add_argument('--detail-corr-weight',type=float,default=.2)
    p.add_argument('--xy-update-scale',type=float,default=12.)
    p.add_argument('--z-update-scale',type=float,default=4.)
    p.add_argument('--target-layout-mode',choices=('portrait_contain','legacy_square_raster'),default='portrait_contain')
    p.add_argument('--background-weight',type=float,default=.35)
    p.add_argument('--capture-weight',type=float,default=2.0)
    p.add_argument('--offscreen-weight',type=float,default=1.)
    p.add_argument('--shape-weight',type=float,default=.0005)
    p.add_argument('--smooth-weight',type=float,default=.0001)
    p.add_argument('--barrier-weight',type=float,default=5.)
    p.add_argument('--duplicate-correlation',type=float,default=.999)
    p.add_argument('--duplicate-geometry-m',type=float,default=1e-7)
    p.add_argument('--invert',action='store_true')
    p.add_argument('--strict-aspect',action='store_true',default=True)
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    run_v3(args)


if __name__=='__main__':main()
