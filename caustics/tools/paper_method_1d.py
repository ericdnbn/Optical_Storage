#!/usr/bin/env python3
"""Independent paper-method research solver (Sun/Deng/Zhang, TOG 2025).

Flat mesh -> continuous per-face power OT -> XY/Z correspondence update ->
XY/Z exact-flux rendering optimization -> repeat SIX times -> subdivide -> repeat.
Weingarten variables and paper-style barriers are active in both updates.
This tool does not call the old Ceres or 1C refinement optimizer, nor any web/API.
Geometric-optics research only; not manufacturing-certified.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image,ImageDraw
from scipy.optimize import minimize
import torch
from optics.continuous_power_ot import ContinuousPowerTransport
from optics.paper_flux_xy import xy_flux_image,physical_footprints
from optics.paper_geometry import topology,signed_source_areas,geometric_barriers,weingarten_energy
from optics.flux_render import render_flux

DTYPE=torch.float64


def grid_faces(rows,cols):
    F=[]
    for y in range(rows-1):
        for x in range(cols-1):
            a=y*cols+x;b=a+1;c=a+cols;d=c+1
            F.extend(((a,b,c),(c,b,d)))
    return np.asarray(F,dtype=np.int64)


def flat_mesh(rows,cols,width,height,thickness):
    x,y=np.meshgrid(np.linspace(0,width,cols),np.linspace(0,height,rows))
    return np.column_stack((x.ravel(),y.ravel(),np.full(x.size,thickness)))


def subdivide(vertices,old_shape,new_shape):
    import torch.nn.functional as F
    old_rows,old_cols=old_shape;new_rows,new_cols=new_shape
    inp=torch.from_numpy(vertices.reshape(old_rows,old_cols,3)).permute(2,0,1).unsqueeze(0)
    out=F.interpolate(inp,size=(new_rows,new_cols),mode='bilinear',align_corners=True)
    return out.squeeze().permute(1,2,0).contiguous().numpy().reshape(-1,3)


def rebin_mass(img,rows,cols):
    """Area-integrate a piecewise-constant target; preserve positive flux."""
    a=np.asarray(img,dtype=np.float64)
    if a.ndim!=2 or not np.isfinite(a).all() or a.min()<=0:raise ValueError('Target density must be finite/positive')
    def matrix(ni,no):
        starts=np.arange(ni)/ni;stops=(np.arange(ni)+1)/ni
        outstarts=np.arange(no)/no;outstops=(np.arange(no)+1)/no
        return np.maximum(0,np.minimum(outstops[:,None],stops[None,:])-np.maximum(outstarts[:,None],starts[None,:]))*no
    b=matrix(a.shape[0],rows)@a@matrix(a.shape[1],cols).T
    return b/b.sum()


def generate_target(kind,rows=24,cols=24):
    y,x=np.mgrid[:rows,:cols];u=(x+.5)/cols;v=(y+.5)/rows
    if kind=='bars':
        img=np.full((rows,cols),.08); img[(u>.20)&(u<.38)] = 1.
        img[(u>.55)&(u<.67)&(v>.1)&(v<.9)] = 1.
    elif kind=='letters':
        img=np.full((rows,cols),.08)
        img[(u>.18)&(u<.25)&(v>.2)&(v<.8)]=1.
        img[(u>.2)&(u<.48)&(v>.72)&(v<.8)]=1.
        img[(u>.6)&(u<.67)&(v>.2)&(v<.8)]=1.
        img[(u>.6)&(u<.85)&(v>.72)&(v<.8)]=1.
        img[(u>.6)&(u<.82)&(v>.45)&(v<.53)]=1.
    else:raise ValueError('Unknown synthetic target')
    return img


def metric(pred,target):
    p=np.asarray(pred,dtype=float);t=np.asarray(target,dtype=float)
    cap=p.sum();q=p/max(cap,1e-30);t=t/t.sum()
    aa=q.ravel()-q.mean();bb=t.ravel()-t.mean()
    denom=np.linalg.norm(aa)*np.linalg.norm(bb)
    return {'mse':float(np.mean((q-t)**2)),
            'tv_distance':float(.5*np.abs(q-t).sum()),
            'correlation':float(aa@bb/denom) if denom>1e-20 else None,
            'captured_fraction':float(cap)}


def independent_image(vertices,faces,target,options):
    return render_flux(vertices,faces,width_m=options.width,height_m=options.height,
       distance_m=options.distance,n_glass=options.n_glass,rows=target.shape[0],columns=target.shape[1]).image


def save_obj(path,v,f):
    with path.open('w') as fd:
        fd.write('# Units: millimeters; Rune Studio 1D research output (NOT manufacturing certified)\n')
        for xyz in v*1000.:fd.write('v %.12g %.12g %.12g\n'%tuple(xyz))
        for tri in f:fd.write('f %d %d %d\n'%tuple(tri+1))


def closed_plate(top,faces,rows,cols):
    n=len(top)
    bottom=top.copy();bottom[:,2]=0.
    vert=np.concatenate((top,bottom),axis=0)
    out=[tuple(map(int,f)) for f in faces]
    out.extend((int(f[0]+n),int(f[2]+n),int(f[1]+n)) for f in faces)
    rim=list(range(cols))
    rim.extend(y*cols+cols-1 for y in range(1,rows))
    rim.extend((rows-1)*cols+x for x in range(cols-2,-1,-1))
    rim.extend(y*cols for y in range(rows-2,0,-1))
    for j,a in enumerate(rim):
        b=rim[(j+1)%len(rim)]
        out.extend(((a,a+n,b),(b,a+n,b+n)))
    return vert,np.asarray(out,dtype=np.int64)


def visualize(out,truth,pred):
    figures=[]
    level=max(np.percentile(truth,99.5),1e-12)
    for name,ary in [('TARGET',truth),('INDEPENDENT EXACT FLUX',pred),('ABSOLUTE DIFFERENCE',abs(pred-truth))]:
        arr=np.uint8(np.rint(np.clip(ary/level,0,1)*255))
        part=Image.fromarray(np.flipud(arr),'L').convert('RGB').resize((384,384),Image.Resampling.NEAREST)
        tile=Image.new('RGB',(384,410),'#16222c');tile.paste(part,(0,26))
        ImageDraw.Draw(tile).text((8,7),name,fill='white');figures.append(tile)
    big=Image.new('RGB',(384*3,410),'#16222c')
    for j,x in enumerate(figures):big.paste(x,(384*j,0))
    big.save(out)


def boundary_restricted_mask(rows,cols):
    mask=np.ones((rows,cols,3),dtype=bool)
    # All physical border X/Y coordinates anchored; interior X and Y can move.
    mask[0,:,:2]=False;mask[-1,:,:2]=False
    mask[:,0,:2]=False;mask[:,-1,:2]=False
    return mask.reshape(-1,3)


def update_geometry(start,faces,shape,desired,flux_before,target,options,phase,nu,steps,previous_M=None):
    """Joint L-BFGS-B over free XYZ vertices and per-face symmetric Weingarten maps."""
    if phase not in ('guide','render'):raise ValueError(phase)
    rows,cols=shape
    vert=torch.tensor(start,dtype=DTYPE)
    F=torch.as_tensor(faces,dtype=torch.long)
    edge,ns,nd=topology(faces,len(start))
    source0=signed_source_areas(vert,F,options.width,options.height).detach()
    pos_mask=boundary_restricted_mask(rows,cols)
    free_idx=np.flatnonzero(pos_mask.ravel())
    pitch=min(options.width/(cols-1),options.height/(rows-1))
    pitch_tensor=torch.tensor((pitch,pitch,pitch),dtype=DTYPE)
    original_flat=vert.reshape(-1)
    d_target=torch.as_tensor(target,dtype=DTYPE)
    d_desired=torch.as_tensor(desired,dtype=DTYPE) if desired is not None else None
    d_mass=torch.as_tensor(flux_before,dtype=DTYPE) if flux_before is not None else None
    m_initial=(np.zeros((len(faces),3),dtype=float) if previous_M is None
               else np.asarray(previous_M,dtype=float).copy())
    if m_initial.shape!=(len(faces),3):raise ValueError('Weingarten shape does not match mesh faces')
    initial=np.concatenate((np.zeros(len(free_idx),dtype=np.float64),m_initial.reshape(-1)))
    z_bound = options.max_z_pitch
    lower=[];upper=[]
    for index in free_idx:
        coordinate=index%3
        if coordinate==2:
            dz_min=max(-z_bound,(options.min_thickness-start[index//3,2]) / pitch)
            dz_max=min(z_bound,(options.distance*.8-start[index//3,2]) / pitch)
            lower.append(dz_min);upper.append(dz_max)
        else:
            lower.append(-options.max_xy_pitch);upper.append(options.max_xy_pitch)
    if np.any(np.asarray(lower)>=np.asarray(upper)):
        raise RuntimeError('Insufficient valid vertex coordinate bounds')
    bounds=list(zip(lower,upper))+[(-options.max_weingarten,options.max_weingarten)]*m_initial.size
    # Weingarten maps are expressed in the same normalized physical coordinates
    # as the geometry, not on a detached high-resolution height grid.
    def compute(x,need_gradient):
        a=torch.tensor(x,dtype=DTYPE,requires_grad=need_gradient)
        delta=torch.zeros(len(original_flat),dtype=DTYPE).index_add(0,
             torch.as_tensor(free_idx,dtype=torch.long),a[:len(free_idx)]*pitch)
        v=(original_flat+delta).reshape(-1,3)
        M=a[len(free_idx):].reshape(-1,3)
        barr,limits=geometric_barriers(v,F,source0,width_m=options.width,
                 height_m=options.height,n_glass=options.n_glass)
        smooth,_=weingarten_energy(v,F,M,edge,ns,nd,
                 nu=nu,scale_length=options.length_scale,width_m=options.width,
                 height_m=options.height,tau1=options.tau1,tau2=options.tau2)
        footprint,_,mass,center=physical_footprints(v,F,distance_m=options.distance,
             width_m=options.width,height_m=options.height,n_glass=options.n_glass,
             columns=target.shape[1],rows=target.shape[0])
        xyscale=v.new_tensor((options.width,options.height))
        # E_bdr: distance of all projected vertices to the screen rectangle.
        pix=footprint/v.new_tensor((target.shape[1],target.shape[0]))
        border=((pix-pix.clamp(0,1))**2).sum()
        if phase=='guide':
            align=(((center/xyscale)-d_desired)**2).sum()
            flux_term=((mass-d_mass)**2).sum()
            loss=(options.gamma_align*align+options.gamma_flux*flux_term+
                  options.gamma_smooth*smooth+options.gamma_barrier*barr)
            terms={'align':align,'flux':flux_term,'smooth':smooth,'barrier':barr}
        else:
            img,_,_,_=xy_flux_image(v,F,distance_m=options.distance,
                  width_m=options.width,height_m=options.height,n_glass=options.n_glass,
                  columns=target.shape[1],rows=target.shape[0])
            # The input density is LINEAR flux. Equations 2 and 5 apply an
            # inverse display gamma to rendered and target linear flux.
            scale=target.size
            inv_gamma=1/options.gamma
            estimate=(img*scale).clamp_min(1e-14).pow(inv_gamma)
            expected=(d_target*scale).clamp_min(1e-14).pow(inv_gamma)
            e_img=((estimate-expected)**2).sum()
            e_grad=((estimate[:,1:]-estimate[:,:-1]-expected[:,1:]+expected[:,:-1])**2).sum()+\
                   ((estimate[1:,:]-estimate[:-1,:]-expected[1:,:]+expected[:-1,:])**2).sum()
            loss=(options.lambda_img*e_img+options.lambda_grad*e_grad+
                  options.lambda_bdr*border+options.lambda_smooth*smooth+
                  options.lambda_barrier*barr)
            terms={'image':e_img,'gradient':e_grad,'boundary':border,'smooth':smooth,'barrier':barr}
        val=float(loss.detach())
        if not np.isfinite(val):raise ValueError('Nonfinite optimization objective')
        if need_gradient:
            grad=torch.autograd.grad(loss,a)[0].detach().numpy()
            if not np.isfinite(grad).all():raise ValueError('Nonfinite optical gradient')
            return val,grad,{key:float(v.detach()) for key,v in terms.items()}
        return val,None,{key:float(v.detach()) for key,v in terms.items()}
    evaluations=0;best=(np.inf,None)
    def objective(x):
        nonlocal evaluations,best
        evaluations+=1
        try:
            loss,grad,terms=compute(x,True)
            if loss<best[0]:best=(loss,x.copy())
            return loss,grad
        except (RuntimeError,ValueError,FloatingPointError) as error:
            # L-BFGS-B linesearch points outside physical domain are rejected.
            # This is a large penalty, not a fabricated valid image. Gradient
            # directed toward safe center encourages the solver to retreat.
            return 1.e14+np.dot(x,x),2*x
    v0,g0,t0=compute(initial,True)
    outcome=minimize(objective,initial,method='L-BFGS-B',jac=True,bounds=bounds,
        options={'maxiter':steps,'maxls':15,'maxcor':12,'ftol':1e-11,'gtol':1e-10})
    valid_candidates=[(float(outcome.fun),outcome.x),(v0,initial)]
    if best[1] is not None:valid_candidates.append(best)
    _,chosen=min(valid_candidates,key=lambda item:item[0])
    end,_,term=compute(chosen,False)
    corrected=start.copy()
    change=np.zeros(len(original_flat),dtype=float)
    change[free_idx]=chosen[:len(free_idx)]*pitch
    corrected+=change.reshape(-1,3)
    m_chosen=chosen[len(free_idx):].reshape(-1,3).copy()
    return corrected,m_chosen,{'start_objective':v0,'end_objective':end,'iterations':int(outcome.nit),
       'evaluations':evaluations,'terms':term,'max_xy_shift_mm':float(np.abs(change.reshape(-1,3)[:,:2]).max()*1000),
       'max_z_shift_um':float(np.abs(change.reshape(-1,3)[:,2]).max()*1e6),
       'stopping':str(outcome.message)}


def run_solver(target,stages,config,output):
    output.mkdir(parents=True,exist_ok=False)
    manifest={'solver':'independent_paper_method_1d','paper':'Sun Deng Zhang, ACM TOG 2025 DOI:10.1145/3732284',
       'algorithm':'continuous per-face power OT, guided XY/Z+Weingarten, exact flux XY/Z+Weingarten, six cycles/stage',
       'no_old_ceres_initialization':True,'no_existing_1c_refinement':True,
       'assumptions':['collimated +Z light','flat entrance','no Fresnel, scattering, wave or solar blur'],
       'timestamp_utc':datetime.now(timezone.utc).isoformat(),
       'stages':stages,'cycles_per_resolution':config.cycles,
       'target_sha256':sha256(np.ascontiguousarray(target,dtype=np.float64).tobytes()).hexdigest(),
       'model_geometry_m':{'width':config.width,'height':config.height,'distance':config.distance,'n_glass':config.n_glass},
       'weights':{k:getattr(config,k) for k in ('lambda_img','lambda_grad','lambda_bdr','lambda_smooth','lambda_barrier',
                        'gamma_align','gamma_flux','gamma_smooth','gamma_barrier','tau1','tau2')},
       'warning':'Research implementation; mathematical fidelity is tested but high-resolution scalability and manufacturability not established'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    past=None;past_shape=None
    history=[]
    chosen_final=None
    chosen_final_record=None
    for level,(cols,rows,pixels) in enumerate(stages):
        face=grid_faces(rows,cols)
        shape=(rows,cols)
        v=flat_mesh(rows,cols,config.width,config.height,config.thickness) if past is None else subdivide(past,past_shape,shape)
        goal=rebin_mass(target,pixels,pixels)
        stage_dir=output/f'stage_{level+1:02d}_{cols}x{rows}_{pixels}px';stage_dir.mkdir()
        initial_image=independent_image(v,face,goal,config)
        stage_record={'mesh':[cols,rows],'detector':[pixels,pixels],'cycles':[],
                      'initial':metric(initial_image,goal)}
        best_stage_v=v.copy();best_stage_cycle=0
        best_stage_score=stage_record['initial']['tv_distance']
        # Per-face auxiliary W matrices are persisted across the six cycles.
        # A refined mesh has a new face topology, so its auxiliaries restart.
        M=np.zeros((len(face),3),dtype=np.float64)
        # Lower nu towards final resolution to admit piecewise-smooth creases.
        nu=config.welsch_max*((config.welsch_min/config.welsch_max)**(level/max(1,len(stages)-1)))
        for cy in range(config.cycles):
            tic=time.monotonic()
            vt=torch.as_tensor(v,dtype=DTYPE)
            ft=torch.as_tensor(face,dtype=torch.long)
            with torch.no_grad():
                _,_,mass,centroids=physical_footprints(vt,ft,distance_m=config.distance,
                    width_m=config.width,height_m=config.height,n_glass=config.n_glass,
                    columns=pixels,rows=pixels)
                sites=(centroids/vt.new_tensor((config.width,config.height))).numpy()
                weights=mass.numpy()
            if np.abs(weights.sum()-1)>1.e-7:raise RuntimeError('Incomplete source aperture mass')
            ot=ContinuousPowerTransport(sites,weights,goal,initial_neighbors=config.neighbors)
            transport=ot.solve(maxiter=config.ot_iterations,l1_tolerance=config.mass_tolerance)
            diagnostics={'ot_l1':transport.mass_l1,'ot_linf':transport.mass_max,
                         'ot_iterations':transport.iterations,'ot_evaluations':transport.evaluations,
                         'ot_converged':transport.converged,'ot_reason':transport.reason,
                         'ot_mass_sum':transport.mass_sum}
            # Do not pretend low-mass-error correspondence was achieved.
            if not transport.converged:
                (stage_dir/f'cycle_{cy+1:02d}_failed.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
                raise RuntimeError(f'OT mass constraints failed at stage {level+1} cycle {cy+1}: L1={transport.mass_l1:.5g}; '+transport.reason)
            new_v,M,guide=update_geometry(v,face,shape,transport.centroids,weights,goal,config,'guide',nu,config.guide_steps,M)
            new_v,M,render=update_geometry(new_v,face,shape,None,None,goal,config,'render',nu,config.render_steps,M)
            before=independent_image(v,face,goal,config)
            after=independent_image(new_v,face,goal,config)
            record={'cycle':cy+1,'ot':diagnostics,'guided_update':guide,'render_update':render,
                    'independent_before':metric(before,goal),'independent_after':metric(after,goal),
                    'seconds':time.monotonic()-tic}
            stage_record['cycles'].append(record)
            v=new_v
            # Save independently best checkpoint without altering the paper's
            # uninterrupted six-cycle progression or its final iterate.
            if record['independent_after']['tv_distance'] < best_stage_score:
                best_stage_score=record['independent_after']['tv_distance']
                best_stage_cycle=cy+1
                best_stage_v=v.copy()
            np.save(stage_dir/f'cycle_{cy+1:02d}_xyz_m.npy',v)
            np.save(stage_dir/f'cycle_{cy+1:02d}_weingarten.npy',M)
            (stage_dir/'history.json').write_text(json.dumps(stage_record,indent=2)+'\n')
            print(f'Level {level+1}/{len(stages)} cycle {cy+1}/{config.cycles}: '
                  f'OT L1={transport.mass_l1:.4g} independent TV={record["independent_after"]["tv_distance"]:.5f} '
                  f'corr={record["independent_after"]["correlation"]}',flush=True)
        stage_record['final']=record['independent_after']
        stage_record['best_cycle_by_independent_tv']=best_stage_cycle
        stage_record['best_tv_at_stage_resolution']=best_stage_score
        history.append(stage_record)
        if level==len(stages)-1:
            chosen_final=best_stage_v.copy()
            chosen_final_record={'cycle':best_stage_cycle,'tv_at_stage_resolution':best_stage_score}
        save_obj(stage_dir/'surface.obj',v,face)
        past,past_shape=v,shape
    assert past is not None
    final_target=rebin_mass(target,config.validate_pixels,config.validate_pixels)
    independent=independent_image(past,face,final_target,config)
    np.save(output/'final_flux_incident.npy',independent)
    assert chosen_final is not None
    best_image=independent_image(chosen_final,face,final_target,config)
    np.save(output/'best_checkpoint_flux_incident.npy',best_image)
    save_obj(output/'best_checkpoint_surface.obj',chosen_final,face)
    np.save(output/'final_target_flux.npy',final_target)
    visualize(output/'comparison.png',final_target,independent)
    save_obj(output/'final_surface.obj',past,face)
    plate,platefaces=closed_plate(past,face,*past_shape)
    save_obj(output/'final_plate.obj',plate,platefaces)
    report={'manifest':manifest,'levels':history,'final':metric(independent,final_target),
            'best_checkpoint':{'selection':chosen_final_record,
                 'metrics_at_final_validation_resolution':metric(best_image,final_target)}}
    if config.baseline_plate:
        from forward_raytrace_image import read_mesh
        from tools.benchmark_flux_render import digest
        path=Path(config.baseline_plate).expanduser().resolve()
        original_v,original_f=read_mesh(path)
        # The companion top-surface mesh provides exact topology and vertex count.
        surface_path=(Path(config.baseline_surface).expanduser().resolve() if config.baseline_surface
                      else path.with_name('refined_surface.obj'))
        if not surface_path.is_file():raise ValueError('Missing companion --baseline-surface for baseline plate')
        surface,top_faces=read_mesh(surface_path)
        top_len=len(surface)
        if len(original_v)<top_len or not np.array_equal(original_v[:top_len,:2],surface[:,:2]):
            raise ValueError('Baseline plate/surface geometry mismatch')
        base=independent_image(original_v[:top_len],top_faces,final_target,config)
        report['existing_1c_baseline']={'plate':str(path),'sha256':digest(path),'metrics':metric(base,final_target)}
        report['delta_final_vs_existing_1c']={k:(report['final'][k]-report['existing_1c_baseline']['metrics'][k]
                             if report['final'][k] is not None and report['existing_1c_baseline']['metrics'][k] is not None else None)
                              for k in report['final']}
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print('COMPLETE: research outputs at',output)
    return report


def parse_stages(text):
    stages=[]
    for s in text.split(','):
        grid,pixel=s.strip().split(':')
        cols,rows=(int(x) for x in grid.lower().split('x'))
        d=int(pixel)
        if not (3<=cols<=1024 and 3<=rows<=1024 and 16<=d<=1024):raise ValueError('Invalid stage shape or detector pixels')
        if stages and (cols<=stages[-1][0] or rows<=stages[-1][1] or d<stages[-1][2]):
            raise ValueError('Mesh resolution must increase and detector resolution must not decrease')
        stages.append((cols,rows,d))
    return stages


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument('--synthetic',choices=('bars','letters'))
    src.add_argument('--run-dir',type=Path,help='Use only saved target and physical metadata; not existing surface')
    src.add_argument('--density',type=Path,help='density.txt of existing target')
    p.add_argument('--stages',default='3x3:16,5x5:16')
    p.add_argument('--cycles',type=int,default=6)
    p.add_argument('--ot-iterations',type=int,default=70)
    p.add_argument('--mass-tolerance',type=float,default=.08)
    p.add_argument('--guide-steps',type=int,default=3)
    p.add_argument('--render-steps',type=int,default=3)
    p.add_argument('--neighbors',type=int,default=12)
    p.add_argument('--width-mm',type=float,default=63.5)
    p.add_argument('--height-mm',type=float,default=88.9)
    p.add_argument('--distance-m',type=float,default=.3)
    p.add_argument('--n-glass',type=float,default=1.4585)
    p.add_argument('--thickness-mm',type=float,default=4.)
    p.add_argument('--minimum-thickness-mm',type=float,default=1.)
    p.add_argument('--max-xy-pitch',type=float,default=.18)
    p.add_argument('--max-z-pitch',type=float,default=.3)
    p.add_argument('--max-weingarten',type=float,default=20.)
    p.add_argument('--welsch-max',type=float,default=1.)
    p.add_argument('--welsch-min',type=float,default=.12)
    p.add_argument('--gamma',type=float,default=2.2,help='inverse-gamma display target matching')
    p.add_argument('--lambda-img',type=float,default=1e2)
    p.add_argument('--lambda-grad',type=float,default=1e3)
    p.add_argument('--lambda-bdr',type=float,default=1e-3)
    p.add_argument('--lambda-smooth',type=float,default=2e1)
    p.add_argument('--lambda-barrier',type=float,default=1e-8)
    p.add_argument('--gamma-align',type=float,default=1.)
    p.add_argument('--gamma-flux',type=float,default=10.)
    p.add_argument('--gamma-smooth',type=float,default=20.)
    p.add_argument('--gamma-barrier',type=float,default=1e-14)
    p.add_argument('--tau1',type=float,default=3.)
    p.add_argument('--tau2',type=float,default=.2)
    p.add_argument('--baseline-plate',type=Path,help='Optional existing refined_plate.obj for a matched independent comparison')
    p.add_argument('--baseline-surface',type=Path,help='Corresponding refined_surface.obj (needed for plate topology)')
    p.add_argument('--validate-pixels',type=int,default=64,help='Final independent exact-flux evaluation resolution; 256 matches the 1C benchmark')
    p.add_argument('--output-dir',type=Path)
    a=p.parse_args(argv)
    if a.cycles!=6:
        p.error('The full paper-method test requires exactly six cycles per resolution')
    a.width=a.width_mm*.001;a.height=a.height_mm*.001
    a.distance=a.distance_m;a.thickness=a.thickness_mm*.001;a.min_thickness=a.minimum_thickness_mm*.001
    a.length_scale=max(a.width,a.height)
    if a.min_thickness<=0 or a.thickness<=a.min_thickness or a.distance<=a.thickness*2 or a.n_glass<=1:
        p.error('Invalid physical thickness or optical geometry')
    if min(a.guide_steps,a.render_steps,a.ot_iterations)<1 or not (0<a.mass_tolerance<1):
        p.error('Invalid iteration/balance budget')
    if a.synthetic:
        density=generate_target(a.synthetic)
    elif a.run_dir:
        from tools.benchmark_flux_render import resolve_run
        from forward_raytrace_image import read_density
        info=resolve_run(a.run_dir.expanduser().resolve())
        density=read_density(info['density'])
        a.width=info['width_mm']*.001;a.height=info['height_mm']*.001
        a.distance=info['distance_m'];a.n_glass=info['n_glass'];a.length_scale=max(a.width,a.height)
        if not a.baseline_plate:
            candidate=a.run_dir.expanduser().resolve()/'refinement'/'refined_plate.obj'
            if candidate.is_file():
                a.baseline_plate=candidate
                candidate_surface=candidate.with_name('refined_surface.obj')
                if candidate_surface.is_file():a.baseline_surface=candidate_surface
    else:
        from forward_raytrace_image import read_density
        density=read_density(a.density.expanduser().resolve())
    if not (16<=a.validate_pixels<=512):p.error('validate-pixels must be in 16..512')
    stages=parse_stages(a.stages)
    output=(a.output_dir or ROOT/'rune_studio_benchmarks'/('paper_1d_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).expanduser().resolve()
    if not output.is_relative_to(ROOT/'rune_studio_benchmarks') or output.exists():
        p.error('Output must be a new directory under caustics/rune_studio_benchmarks/')
    run_solver(density,stages,a,output)

if __name__=='__main__':main()
