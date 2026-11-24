"""Rune Studio V7: 7 relief gains x 3 correction schedules x 2 loss splits.

Research-only additive benchmark. Deterministic Poisson seed 0, no OT/Ceres
initialization, exact independent forward-only flux scoring. Restartable after
ANY completed preparation/correction/XYZ BLOCK; no hidden geometry coarsening.
Existing V5, V6 and production files are never modified.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np

from experiments.ot_free_xyz.benchmark_v6 import parser as v6_parser, interpolate_vertices
from experiments.ot_free_xyz.benchmark_v5 import _score, _convert
from experiments.ot_free_xyz.v3 import configure_geometry, target_on_detector
from experiments.ot_free_xyz.v5_optimizer import hard_geometry
from experiments.ot_free_xyz.v7_optimizer import optimize_xyz_weighted
from experiments.ot_free_xyz.optimize import rectangular_mesh, save_obj, save_image
from experiments.ot_free_xyz.v6_irradiance import apply_correction
from optics.ot_free_initialization import make_height_seeds

GAINS=(1,2,4,8,12,16,24)
STRATEGIES=('upfront','interleave_xyz','interleave_mesh')
PHOTO_WEIGHTS=(.70,.80)
BUDGET=200
INITIAL_CORRECTIONS=10
TOTAL_CORRECTIONS=20
SCHEMA_VERSION=2
STEP_FIELDS=('run','gain','strategy','photo_weight','xyz_steps','correction_attempts',
             'phase','mesh','v5_index','v5_structure','v5_photometric','v4_index',
             'v1_legacy_index','raw_correlation','edge_correlation','highpass_correlation',
             'bright_received','bright_target','bright_deficit','background_excess',
             'capture','mse','tv_distance','relief_mm','max_axis_slope','elapsed_seconds')
CORRECTION_FIELDS=('run','gain','photo_weight','attempt','xyz_step','phase','mesh',
                   'accepted','reason','accepted_fraction','proposed_height_range_um',
                   'actual_peak_z_change_um','photometric_before','photometric_after',
                   'bright_after','v5_after','elapsed_seconds')
SUMMARY_FIELDS=('run','gain','strategy','photo_weight','status','xyz_attempted',
                'corrections_attempted','corrections_accepted','v5_final','v4_final',
                'raw_final','edge_final','highpass_final','bright_final','bright_target',
                'bright_deficit_final','background_final','photometric_final',
                'relief_mm_final','max_axis_slope_final','elapsed_seconds','reason')


def amplify_relief(vertices,gain):
    """Amplitude of sag only; min Z (physical backing) remains unchanged."""
    v=np.asarray(vertices,dtype=np.float64)
    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all():
        raise ValueError('Expected finite (N,3) vertices')
    if not np.isfinite(gain) or gain<1:
        raise ValueError('Relief gain must be finite and >=1')
    w=v.copy()
    w[:,2]=float(v[:,2].min())+gain*(v[:,2]-v[:,2].min())
    return w


def run_id(gain,strategy,photo_weight):
    if int(round(photo_weight*100)) not in (70,80):raise ValueError('Not a permitted objective')
    return f'g{gain:g}_{strategy}_p{int(round(photo_weight*100))}'


def arm_specifications(gains=GAINS):
    return [(gain,strategy,weight,run_id(gain,strategy,weight))
            for gain in gains for strategy in STRATEGIES for weight in PHOTO_WEIGHTS]


def schedule(strategy,*,small=False):
    if strategy not in STRATEGIES:raise ValueError(f'Invalid strategy {strategy}')
    if not small:
        if strategy!='interleave_mesh':return [(256,352,20)]*10
        return [(64,88,25)]*2+[(128,176,25)]*2+[(256,352,n) for n in (16,17,17,17,17,16)]
    if strategy!='interleave_mesh':return [(16,24,n) for n in (1,1,1,1,1,1,1,1,1,3)]
    return [(4,6,1)]*2+[(8,12,1)]*2+[(16,24,n) for n in (1,1,1,1,1,3)]


def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.tmp')
    with tmp.open('w') as f:
        json.dump(_convert(obj),f,indent=2,allow_nan=False)
        f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def atomic_npy(path,array):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,vertices=np.asarray(array,dtype=np.float64))
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def load_npy(root,rel):
    p=Path(root)/rel
    if not p.is_file():raise FileNotFoundError(f'Missing durable checkpoint {p}')
    with np.load(p,allow_pickle=False) as d:
        return d['vertices'].copy()


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def current_sources():
    here=Path(__file__).resolve().parent
    paths={name:here/name for name in ('benchmark_v7.py','v7_optimizer.py',
             'v5_optimizer.py','v5_objectives.py','v6_irradiance.py')}
    return {name:digest(path) for name,path in paths.items()}


def record(arm,gain,strategy,weight,xyz,corrections,phase,mesh,vertices,faces,target,args,elapsed):
    s,img=_score(vertices,faces,target,args)
    a=s['v4'];b=s['dual']
    bright=float(a['bright_feature_flux_incident_fraction'])
    goal=float(a['bright_feature_target_flux_fraction'])
    geometry=hard_geometry(vertices,faces,args)
    r={'run':arm,'gain':gain,'strategy':strategy,'photo_weight':weight,
       'xyz_steps':xyz,'correction_attempts':corrections,'phase':phase,
       'mesh':f'{mesh[0]}x{mesh[1]}',
       'v5_index':float(b['index']),
       'v5_structure':float(b['structure_score']),
       'v5_photometric':float(b['photometric_score']),
       'v4_index':float(a['index']),'v1_legacy_index':float(a['legacy_index']),
       'raw_correlation':float(a['raw']),'edge_correlation':float(a['edge']),
       'highpass_correlation':float(a['highpass']),
       'bright_received':bright,'bright_target':goal,'bright_deficit':max(0.,goal-bright),
       'background_excess':float(a['background_excess_incident_fraction']),
       'capture':float(a['capture']),'mse':float(a['mse']),
       'tv_distance':float(a['tv_distance']),
       'relief_mm':float(np.ptp(vertices[:,2])*1e3),
       'max_axis_slope':float(geometry['max_axis_slope']),
       'elapsed_seconds':float(elapsed)}
    return r,img


def write_csv(path,fieldnames,rows):
    path=Path(path);tmp=path.with_name('.'+path.name+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fieldnames,extrasaction='ignore')
        w.writeheader();w.writerows(rows)
    os.replace(tmp,path)


def with_size(args,cols,rows):
    copy_args=copy.copy(args);copy_args.columns=int(cols);copy_args.rows=int(rows)
    return copy_args


def to_size(v,src,dst,args):
    if tuple(src)==tuple(dst):return np.asarray(v,dtype=np.float64).copy()
    return interpolate_vertices(v,src[0],src[1],dst[0],dst[1],
              args.source_width_m,args.source_height_m,args.x_offset_m,args.y_offset_m)


def valid_feedback(current,native_size,full_faces,target,args):
    """Try global correction, reproject to native mesh, validate independent score."""
    full=(args.columns,args.rows)
    before_full=to_size(current,native_size,full,args)
    hard_geometry(before_full,full_faces,args)
    b,_=_score(before_full,full_faces,target,args)
    bphoto=float(b['dual']['photometric_score'])
    metadata={'accepted':False,'reason':'no candidate',
              'fraction':0.,'before_photometric':bphoto,'after_photometric':bphoto}
    candidate=current.copy()
    try:
        updated,meta=apply_correction(before_full,full_faces,target,args,
               floor=args.feedback_floor,max_shift_pixels=args.feedback_max_shift_pixels,
               smooth_px=args.feedback_smoothing,max_sag_um=args.feedback_max_sag_um,
               backtracks=args.feedback_backtracks)
        metadata.update(meta)
        if meta.get('accepted'):
            native=to_size(updated,full,native_size,args)
            stage_args=with_size(args,*native_size)
            _,stage_faces=rectangular_mesh(native_size[0],native_size[1],
                            args.source_width_m,args.source_height_m)
            hard_geometry(native,stage_faces,stage_args)
            final_full=to_size(native,native_size,full,args)
            hard_geometry(final_full,full_faces,args)
            score,_=_score(final_full,full_faces,target,args)
            photo=float(score['dual']['photometric_score'])
            if photo>bphoto+1e-7:
                candidate=native
                metadata['accepted']=True
                metadata['after_photometric']=photo
            else:
                metadata.update(accepted=False,fraction=0.,
                                reason='post-resampling photometric score did not improve',
                                after_photometric=bphoto)
        else:
            metadata['after_photometric']=bphoto
    except (ValueError,RuntimeError,FloatingPointError) as exc:
        metadata.update(accepted=False,fraction=0.,
                        reason=f'weighted-Poisson candidate rejected: {exc}',
                        after_photometric=bphoto)
    return candidate,metadata


class Runner:
    def __init__(self,args,progress=print):
        self.a=args;self.progress=progress
        self.root=Path(args.output_dir).resolve()
        self.full=(args.columns,args.rows)
        self.root.mkdir(parents=True,exist_ok=True)
        self.state_path=self.root/'state.json'
        self.target,self.layout=target_on_detector(args.target,args)
        self.target=np.asarray(self.target,dtype=np.float64)
        if not np.isfinite(self.target).all() or self.target.sum()<=0:raise ValueError('Invalid target')
        self.target_sha=digest(args.target)
        self.exposure=float(np.percentile(self.target/self.target.sum(),99.5))
        self.xy,self.faces=rectangular_mesh(args.columns,args.rows,
                                            args.source_width_m,args.source_height_m)
        self.xy[:,0]+=args.x_offset_m;self.xy[:,1]+=args.y_offset_m
        excluded={'output_dir','only','resume','previous_v6_root'}
        cfg={k:v for k,v in vars(args).items() if k not in excluded}
        self.cfg=_convert(cfg)
        self.signature=hashlib.sha256(json.dumps(self.cfg,sort_keys=True).encode()).hexdigest()
        self.source_hashes=current_sources()
        if args.resume:
            if not self.state_path.is_file():raise FileNotFoundError('Cannot resume: state.json absent')
            self.state=json.loads(self.state_path.read_text())
            if (self.state.get('schema_version')!=SCHEMA_VERSION or
                self.state.get('configuration_signature')!=self.signature or
                self.state.get('target_sha256')!=self.target_sha or
                self.state.get('source_hashes')!=self.source_hashes):
                raise ValueError('Resume rejected: code, configuration or target differs')
            self.progress('Verified matching target, versioned source code and experiment settings.')
        else:
            if any(self.root.iterdir()):raise FileExistsError('Use a new/empty output dir or --resume')
            np.save(self.root/'target_flux.npy',self.target/self.target.sum())
            save_image(self.root/'target.png',self.target/self.target.sum(),self.exposure)
            self.state={'schema_version':SCHEMA_VERSION,'status':'running',
                'workflow':'rune_ot_free_xyz_v7_42_arm',
                'configuration_signature':self.signature,'configuration':self.cfg,
                'target_sha256':self.target_sha,'target_layout':_convert(self.layout),
                'source_hashes':self.source_hashes,'gains':{},'arms':{},'error':None,
                'sampling':'explicit historical detector sampling; full 256x352 independent score',
                'optical_model':'ideal +Z collimated monochromatic single refractive surface'}
            self.persist()
        self.begin=time.perf_counter()

    def persist(self, exports=False):
        # Commit resume state at every checkpoint; rebuild the heavier CSVs at
        # each completed arm and on interruption to avoid quadratic I/O cost.
        all_arm=self.state['arms']
        atomic_json(self.state_path,self.state)
        atomic_json(self.root/'run_status.json',{'status':self.state['status'],
                      'completed':sum(e.get('status')=='complete' for e in all_arm.values()),
                      'expected':len(arm_specifications(self.a.gains)),
                      'error':self.state.get('error')})
        if not exports:return
        all_rows=[r for item in all_arm.values() for r in item.get('rows',[])]
        all_corr=[r for item in self.state['gains'].values() for r in item.get('corrections',[])]
        all_corr += [r for item in all_arm.values() for r in item.get('corrections',[])]
        summaries=[]
        for gain,strategy,w,uid in arm_specifications(self.a.gains):
            e=all_arm.get(uid,{})
            if e.get('status')=='complete':last=e['rows'][-1]
            else:last=e['rows'][-1] if e.get('rows') else {}
            summaries.append({'run':uid,'gain':gain,'strategy':strategy,'photo_weight':w,
               'status':e.get('status','pending'), 'xyz_attempted':e.get('xyz_steps',0),
               'corrections_attempted':e.get('correction_attempts',0),
               'corrections_accepted':e.get('accepted_corrections',0),
               'v5_final':last.get('v5_index'), 'v4_final':last.get('v4_index'),
               'raw_final':last.get('raw_correlation'),
               'edge_final':last.get('edge_correlation'),
               'highpass_final':last.get('highpass_correlation'),
               'bright_final':last.get('bright_received'),
               'bright_target':last.get('bright_target'),
               'bright_deficit_final':last.get('bright_deficit'),
               'background_final':last.get('background_excess'),
               'photometric_final':last.get('v5_photometric'),
               'relief_mm_final':last.get('relief_mm'),
               'max_axis_slope_final':last.get('max_axis_slope'),
               'elapsed_seconds':e.get('elapsed_seconds',0.),
               'reason':e.get('reason','')})
        write_csv(self.root/'summary.csv',SUMMARY_FIELDS,summaries)
        write_csv(self.root/'comparison_by_step.csv',STEP_FIELDS,all_rows)
        write_csv(self.root/'correction_by_pass.csv',CORRECTION_FIELDS,all_corr)
        atomic_json(self.root/'report.json',{'workflow':self.state['workflow'],
                    'status':self.state['status'],'configuration':self.cfg,
                    'target_sha256':self.target_sha,'gains':self.state['gains'],
                    'arms':{k:{j:v for j,v in e.items() if j!='rows'}
                            for k,e in all_arm.items()},
                    'selected':self.a.only or 'all'})

    def saved(self,entry,group_dir,phase,vertices,native_size,*,row=None,image=None):
        """A durable snapshot precedes the atomic manifest update."""
        seq=entry.get('sequence',0)+1
        name=f'checkpoint_{seq:04d}_{phase}'
        path=Path(group_dir)/f'{name}.npz'
        rel=str(path.relative_to(self.root))
        atomic_npy(path,vertices)
        entry['current_vertices']=rel
        entry['native_size']=list(native_size)
        entry['sequence']=seq
        if row is not None:
            entry.setdefault('rows',[]).append(row)
        if image is not None:
            save_image(Path(group_dir)/f'{name}.png',image,self.exposure)
        self.persist()

    def base(self):
        path=self.root/'poisson_unamplified.npz'
        if path.exists():return load_npy(self.root,path.relative_to(self.root))
        seeds=make_height_seeds(self.target,columns=self.a.columns,rows=self.a.rows,
              width_m=self.a.source_width_m,height_m=self.a.source_height_m,
              distance_m=self.a.distance_m,n_glass=self.a.n_glass,
              backing_m=self.a.backing_mm*.001,max_sag_um=self.a.initial_sag_um,
              max_slope=self.a.initial_slope,smooth_pixels=self.a.seed_smoothing,
              lens_sag_cap_um=self.a.lens_sag_cap_um)
        base=np.column_stack((self.xy,seeds['poisson'].ravel()))
        hard_geometry(base,self.faces,self.a)
        atomic_npy(path,base)
        save_obj(self.root/'poisson_unamplified.obj',base,self.faces)
        return base

    def gain_start(self,gain):
        key=f'g{gain:g}'
        p=self.root/'starting_surfaces'/key
        p.mkdir(parents=True,exist_ok=True)
        if key not in self.state['gains']:
            base=self.base()
            try:
                v=amplify_relief(base,gain)
                hard_geometry(v,self.faces,self.a)
            except (ValueError,RuntimeError,FloatingPointError) as exc:
                e={'status':'invalid','gain':gain,'reason':str(exc),'corrections':[]}
                self.state['gains'][key]=e;self.persist()
                self.progress(f'Gain {gain:g} INVALID: {exc}')
                return None
            scores,im=_score(v,self.faces,self.target,self.a)
            e={'status':'preparing','gain':gain,'corrections_done':0,
               'corrections':[],'initial_scores':_convert(scores),
               'elapsed_seconds':0.,'sequence':0}
            self.state['gains'][key]=e
            self.saved(e,p,'unamplified_seed' if gain==1 else 'amplified_seed',v,self.full,image=im)
            save_obj(p/'initial_surface.obj',v,self.faces)
        e=self.state['gains'][key]
        if e['status']=='invalid':return None
        v=load_npy(self.root,e['current_vertices'])
        while e['corrections_done']<INITIAL_CORRECTIONS:
            tick=time.perf_counter()
            previous=v.copy()
            v,meta=valid_feedback(v,self.full,self.faces,self.target,self.a)
            actual_peak_um=float(np.max(np.abs(v[:,2]-previous[:,2]))*1e6)
            scores,im=_score(v,self.faces,self.target,self.a)
            e['corrections_done']+=1
            idx=e['corrections_done']
            row={'run':f'{key}_shared','gain':gain,'photo_weight':'shared',
                'attempt':idx,'xyz_step':0,'phase':'shared_initial','mesh':f'{self.full[0]}x{self.full[1]}',
                'accepted':bool(meta.get('accepted')),'reason':meta.get('reason'),
                'accepted_fraction':float(meta.get('fraction',0.)),
                'proposed_height_range_um':meta.get('proposed_height_range_um'),
                'actual_peak_z_change_um':actual_peak_um,
                'photometric_before':float(meta.get('before_photometric',0)),
                'photometric_after':float(scores['dual']['photometric_score']),
                'bright_after':float(scores['v4']['bright_feature_flux_incident_fraction']),
                'v5_after':float(scores['dual']['index']),
                'elapsed_seconds':float(e['elapsed_seconds']+time.perf_counter()-tick)}
            e['corrections'].append(row)
            e['elapsed_seconds']+=time.perf_counter()-tick
            self.saved(e,p,f'feedback_{idx:02}',v,self.full,image=im)
            self.progress(f'{key} shared Poisson correction {idx}/10: accepted={meta.get("accepted")}')
        if e['status']!='complete':
            e['status']='complete'
            scores,im=_score(v,self.faces,self.target,self.a)
            e['after_ten_scores']=_convert(scores)
            save_obj(p/'after_ten_corrections.obj',v,self.faces)
            self.persist()
        return v.copy()

    def snapshot_arm(self,arm,e,v,mesh,phase):
        full_v=to_size(v,mesh,self.full,self.a)
        hard_geometry(full_v,self.faces,self.a)
        row,image=record(arm,e['gain'],e['strategy'],e['photo_weight'],
             e['xyz_steps'],e['correction_attempts'],phase,mesh,
             full_v,self.faces,self.target,self.a,e['elapsed_seconds'])
        folder=self.root/'arms'/arm;folder.mkdir(parents=True,exist_ok=True)
        self.saved(e,folder,phase,v,mesh,row=row,image=image)
        self.progress(f'{arm}: XYZ={e["xyz_steps"]:3d}/200 feedback={e["correction_attempts"]:2d}/20 '
                      f'V5={row["v5_index"]:.3f} bright={100*row["bright_received"]:.2f}%')
        return row

    def make_arm(self,gain,strategy,weight,arm,start):
        if arm in self.state['arms']:
            e=self.state['arms'][arm]
            if e.get('status')=='complete':return e
            if e.get('status')=='invalid_gain':return e
            return e
        key=f'g{gain:g}'
        e={'gain':gain,'strategy':strategy,'photo_weight':weight,
           'status':'running','xyz_steps':0,'correction_attempts':10,
           'accepted_corrections':sum(bool(r['accepted']) for r in self.state['gains'][key]['corrections']),
           'sequence':0,'upfront_done':0,'block_index':0,'pending_feedback':False,
           'elapsed_seconds':0.,'rows':[],'corrections':[],
           'optimizer_blocks':[],'schedule':schedule(strategy,small=self.a.allow_small_test)}
        self.state['arms'][arm]=e
        self.snapshot_arm(arm,e,start,self.full,'initial_after_10_shared')
        return e

    def feedback_arm(self,arm,e,phase):
        native=tuple(e['native_size']);v=load_npy(self.root,e['current_vertices'])
        t=time.perf_counter()
        new,meta=valid_feedback(v,native,self.faces,self.target,self.a)
        actual_peak_um=float(np.max(np.abs(new[:,2]-v[:,2]))*1e6)
        e['elapsed_seconds']+=time.perf_counter()-t
        e['correction_attempts']+=1
        e['accepted_corrections']+=int(bool(meta.get('accepted')))
        # A rejected candidate retains every bit of the original surface.
        full_v=to_size(new,native,self.full,self.a)
        scores,_=_score(full_v,self.faces,self.target,self.a)
        e['corrections'].append({'run':arm,'gain':e['gain'],
           'photo_weight':e['photo_weight'],'attempt':e['correction_attempts'],
           'xyz_step':e['xyz_steps'],'phase':phase,
           'mesh':f'{native[0]}x{native[1]}',
           'accepted':bool(meta.get('accepted')),'reason':meta.get('reason'),
           'accepted_fraction':float(meta.get('fraction',0)),
           'proposed_height_range_um':meta.get('proposed_height_range_um'),
           'actual_peak_z_change_um':actual_peak_um,
           'photometric_before':float(meta['before_photometric']),
           'photometric_after':float(scores['dual']['photometric_score']),
           'bright_after':float(scores['v4']['bright_feature_flux_incident_fraction']),
           'v5_after':float(scores['dual']['index']),
           'elapsed_seconds':e['elapsed_seconds']})
        if phase=='upfront':e['upfront_done']+=1
        else:e['pending_feedback']=False
        self.snapshot_arm(arm,e,new,native,'after_'+phase+'_correction')

    def xyz_block(self,arm,e):
        spec=e['schedule'][e['block_index']]
        cols,rows,steps=spec;native=(cols,rows)
        original=tuple(e['native_size']);v=load_npy(self.root,e['current_vertices'])
        v=to_size(v,original,native,self.a)
        stage_args=with_size(self.a,cols,rows)
        _,faces=rectangular_mesh(cols,rows,self.a.source_width_m,self.a.source_height_m)
        hard_geometry(v,faces,stage_args)
        t=time.perf_counter()
        result,logs=optimize_xyz_weighted(v,faces,self.target,stage_args,
                        steps=steps,kind='dual',photo_weight=e['photo_weight'],
                        progress=self.progress if self.a.verbose_steps else None)
        e['elapsed_seconds']+=time.perf_counter()-t
        e['xyz_steps']+=steps
        e['block_index']+=1
        e['pending_feedback']=(e['strategy']!='upfront')
        e['optimizer_blocks'].append({'block':e['block_index'],
           'mesh':f'{cols}x{rows}','steps':steps,
           'accepted_steps':logs['accepted_steps'],
           'training_loss_last':logs['history'][-1]['training_loss'],
           'last_xyz_move_um':logs['history'][-1]['max_xy_from_original_um'],
           'backtracks_total':sum(x['attempts'] for x in logs['history'])})
        self.snapshot_arm(arm,e,result,native,'after_xyz')

    def run_arm(self,gain,strategy,weight,start):
        arm=run_id(gain,strategy,weight)
        e=self.make_arm(gain,strategy,weight,arm,start)
        if e['status']=='complete':
            self.progress('Skipping completed '+arm);return
        if e['status']=='invalid_gain':return
        while strategy=='upfront' and e['upfront_done']<10:
            self.feedback_arm(arm,e,'upfront')
        while e['block_index']<len(e['schedule']) or e['pending_feedback']:
            if e['pending_feedback']:
                self.feedback_arm(arm,e,'interleaved')
            else:
                self.xyz_block(arm,e)
        if e['xyz_steps']!=(12 if self.a.allow_small_test else BUDGET):
            raise AssertionError('Refinement budget not consumed')
        if e['correction_attempts']!=TOTAL_CORRECTIONS:
            raise AssertionError('Correction budget not consumed')
        v=load_npy(self.root,e['current_vertices'])
        v=to_size(v,tuple(e['native_size']),self.full,self.a)
        hard_geometry(v,self.faces,self.a)
        final=self.snapshot_arm(arm,e,v,self.full,'final')
        path=self.root/'arms'/arm
        save_obj(path/'final_surface.obj',v,self.faces)
        atomic_npy(path/'final_surface.npz',v)
        e['status']='complete';e['final_record']=final
        e['final_vertex_sha256']=hashlib.sha256(v.tobytes()).hexdigest()
        self.persist(exports=True)

    def run(self):
        selected=[uid for gain,strategy,w,uid in arm_specifications(self.a.gains)
                  if not self.a.only or uid in self.a.only]
        if not selected:raise ValueError('No arms selected')
        self.state['status']='running';self.state['error']=None;self.persist()
        try:
            for gain in self.a.gains:
                group_specs=[(g,s,w,uid) for g,s,w,uid in arm_specifications(self.a.gains)
                             if g==gain and uid in selected]
                if not group_specs:continue
                start=self.gain_start(gain)
                for g,strategy,weight,uid in group_specs:
                    if start is None:
                        self.state['arms'][uid]={'status':'invalid_gain','gain':g,
                            'strategy':strategy,'photo_weight':weight,
                            'reason':self.state['gains'][f'g{gain:g}']['reason']}
                        self.persist();continue
                    self.run_arm(g,strategy,weight,start)
            outcomes=[self.state['arms'].get(uid,{}).get('status') for _,_,_,uid in arm_specifications(self.a.gains)]
            self.state['status']='complete' if all(x in ('complete','invalid_gain') for x in outcomes) else 'partial_complete'
            self.state['error']=None;self.persist(exports=True)
            if self.a.previous_v6_root:self.compare_v6()
            return self.state
        except BaseException as exc:
            # Roll back any in-memory counters advanced after the last *durably*
            # committed geometry checkpoint. Otherwise a failed save could
            # serialize new step counts with stale vertex geometry.
            if self.state_path.is_file():
                self.state=json.loads(self.state_path.read_text())
            self.state['status']='interrupted';self.state['error']=repr(exc)
            self.persist(exports=True)
            raise

    def compare_v6(self):
        root=Path(self.a.previous_v6_root)
        old=json.loads((root/'report.json').read_text())
        if old['source_hashes']['target_sha256']!=self.target_sha:
            raise ValueError('Historical V6 target SHA mismatch')
        cfg=old['configuration'];keys=('columns','rows','detector_columns','detector_rows',
                 'width_m','height_m','distance_m','n_glass','target_layout_mode')
        for k in keys:
            if cfg.get(k)!=getattr(self.a,k):
                raise ValueError(f'Historical V6 mismatch: {k}')
        with (root/'summary.csv').open(newline='') as f: prior=list(csv.DictReader(f))
        out=[]
        for r in prior:
            out.append({'experiment':'V6 historical','run':r['run'],
                'v5_final':r['v5_final'],'bright_final':r['bright_final'],
                'background_final':r['background_final'],
                'raw_final':r['raw_final'],'note':'Historical 200 XYZ + 0 or 10 pre-corrections'})
        for g,s,w,uid in arm_specifications(self.a.gains):
            e=self.state['arms'].get(uid)
            if e and e.get('status')=='complete':
                r=e['final_record'];out.append({'experiment':'V7 42-arm','run':uid,
                  'v5_final':r['v5_index'],'bright_final':r['bright_received'],
                  'background_final':r['background_excess'],'raw_final':r['raw_correlation'],
                  'note':'200 XYZ + 20 attempted pre/interleaved corrections'})
        write_csv(self.root/'combined_with_v6.csv',
                 ('experiment','run','v5_final','bright_final','background_final','raw_final','note'),out)


def parser():
    p=v6_parser();p.description=__doc__
    p.set_defaults(output_dir=Path('build/ot_free_xyz_v7_42_way'),
                   budget=BUDGET,compare_seeded=False)
    p.add_argument('--gains',default='1,2,4,8,12,16,24',
                   help='Seven explicit relief factors; all combinations run (unless --only)')
    p.add_argument('--resume',action='store_true',help='Continue from last durable phase checkpoint')
    p.add_argument('--previous-v6-root',default='',help='Optional V6 twelve-way historical summary')
    p.add_argument('--verbose-steps',action='store_true')
    return p


def _parse_gains(txt):
    vals=tuple(float(x.strip()) for x in txt.split(','))
    if (not vals or len(vals)!=len(set(vals)) or
        any(not np.isfinite(v) or v<1 or v>30 for v in vals)):
        raise ValueError('Gains must be unique finite factors between 1 and 30')
    return vals


def run_v7(args,progress=print):
    if args.budget!=(12 if args.allow_small_test else BUDGET):
        raise ValueError('Exactly 200 XYZ updates required (12 for test-only smoke mode)')
    if args.poisson_feedback_steps!=INITIAL_CORRECTIONS:
        raise ValueError('Exactly 10 shared correction passes required')
    if not args.allow_small_test:
        if (args.columns,args.rows)!=(256,352):raise ValueError('Full resolution must be 256x352')
        if (args.detector_columns,args.detector_rows) not in ((256,256),(256,358)):
            raise ValueError('Invalid detector raster, no implicit resampling')
    else:
        if (args.columns,args.rows)!=(16,24):raise ValueError('Test-only mesh must be 16x24')
    if args.feedback_floor<=0 or args.feedback_max_shift_pixels<=0 or args.feedback_max_sag_um<=0:
        raise ValueError('Invalid correction settings')
    gains=_parse_gains(args.gains)
    args.gains=gains
    allids={uid for _,_,_,uid in arm_specifications(gains)}
    selection=[s.strip() for s in args.only.split(',') if s.strip()]
    if len(selection)!=len(set(selection)) or any(s not in allids for s in selection):
        raise ValueError('Invalid/duplicate run ID in --only')
    args.only=selection
    configure_geometry(args)
    runner=Runner(args,progress)
    return runner.run()


def main(argv=None):
    args=parser().parse_args(argv)
    if args.latest==bool(args.run_dir):
        raise SystemExit('Supply exactly one of --latest or --run-dir')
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
    run_v7(args)


if __name__=='__main__':main()
