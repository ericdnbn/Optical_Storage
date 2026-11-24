#!/usr/bin/env python3
"""OT-free, XYZ-capable Rune Studio experimental inverse caustic design.

Research isolation is deliberate. This module neither imports nor invokes the
production OT/Ceres generation path. The new process constructs a regular
aperture mesh, derives *candidate* heights by linearized irradiance Poisson
inversion or height-map heuristics, selects by independently rendered flux,
and optimizes all XYZ coordinates by differentiating exact facet/pixel overlap.

Geometric optics / ideal +Z illumination only. No patent clearance is implied.
All input/output measurements are SI internally; OBJ/STL outputs are mm.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from optics.ot_free_initialization import make_height_seeds, normalized_target


def rectangular_mesh(columns, rows, width_m, height_m):
    if min(columns, rows) < 4:
        raise ValueError('Mesh requires >=4 vertices in each direction')
    xx, yy = np.meshgrid(np.linspace(0.,width_m,columns), np.linspace(0.,height_m,rows))
    xy = np.stack((xx,yy),axis=-1).reshape(-1,2)
    faces=[]
    for y in range(rows-1):
        for x in range(columns-1):
            a=y*columns+x; b=a+1; c=a+columns; d=c+1
            faces.extend(((a,b,c),(c,b,d)))
    return xy,np.asarray(faces,dtype=np.int64)


def build_plate(surface, faces, columns, rows):
    """Create watertight two-sided solid. Top optical surface, flat back at z=0."""
    n=len(surface)
    if n!=columns*rows or not np.isfinite(surface).all() or np.min(surface[:,2])<=0:
        raise ValueError('Invalid optical surface for solid construction')
    bottom=surface.copy(); bottom[:,2]=0.
    vertices=np.concatenate((surface,bottom),axis=0)
    triangles=[tuple(map(int,f)) for f in faces]
    triangles += [tuple(int(n+i) for i in reversed(f)) for f in faces]
    perimeter=[]
    perimeter.extend(range(columns))
    perimeter.extend(y*columns+columns-1 for y in range(1,rows))
    perimeter.extend((rows-1)*columns+x for x in range(columns-2,-1,-1))
    perimeter.extend(y*columns for y in range(rows-2,0,-1))
    for a,b in zip(perimeter,perimeter[1:]+perimeter[:1]):
        triangles.extend(((a,n+b,b),(a,n+a,n+b)))
    return vertices,np.asarray(triangles,dtype=np.int64)


def mesh_is_watertight(faces):
    # Each undirected edge must be paired, with opposing directed orientations.
    edges={}
    for a,b,c in np.asarray(faces, dtype=int):
        for u,v in ((a,b),(b,c),(c,a)):
            key=tuple(sorted((u,v)))
            edges.setdefault(key,[]).append((u,v))
    return all(len(p)==2 and p[0]==p[1][::-1] for p in edges.values())


def save_obj(path, vertices, faces):
    with Path(path).open('w') as out:
        out.write('# Rune Studio OT-free experiment; vertex units: millimeters\n')
        for v in vertices*1000:
            out.write('v %.12g %.12g %.12g\n' % tuple(v))
        for f in faces+1:
            out.write('f %d %d %d\n' % tuple(f))


def save_stl(path, vertices, faces):
    with Path(path).open('wb') as file:
        file.write(b'Rune Studio OT-free XYZ prototype'.ljust(80,b'\0'))
        file.write(struct.pack('<I',len(faces)))
        for i in range(0,len(faces),4096):
            triangles=vertices[faces[i:i+4096]]*1000
            normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
            norm=np.linalg.norm(normal,axis=1)
            if np.any(norm<=1e-15): raise ValueError('Degenerate STL triangle')
            normal/=norm[:,None]
            record=np.zeros(len(triangles),dtype=np.dtype([
                ('normal','<f4',(3,)),('triangle','<f4',(3,3)),('extra','<u2')]))
            record['normal']=normal;record['triangle']=triangles
            file.write(record.tobytes())


def load_target(path: Path, pixels: int, invert=False):
    if path.suffix.lower() in ('.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'):
        with Image.open(path) as image:
            image=image.convert('L').resize((pixels,pixels),Image.Resampling.LANCZOS)
            data=np.flipud(np.asarray(image,dtype=float))  # model y-axis points upward
        if invert: data=255.-data
    else:
        with path.open() as source:
            n=int(source.readline())
            data=np.fromstring(source.read(),sep=' ')
        if data.size!=n*n: raise ValueError('Density file must contain n*n values')
        data=data.reshape(n,n)
        if invert: data=data.max()-data
        data=np.asarray(Image.fromarray(data.astype('float32')).resize(
            (pixels,pixels),Image.Resampling.BILINEAR),dtype=float)
    return normalized_target(data)


def independent_flux(vertices, faces, *, pixels=None, width_m, height_m, distance_m, n_glass, detector_columns=None, detector_rows=None):
    from optics.flux_render import render_flux
    if detector_columns is None: detector_columns=pixels
    if detector_rows is None: detector_rows=pixels
    if detector_columns is None or detector_rows is None:
        raise ValueError('Detector columns/rows must be specified')
    return render_flux(vertices,faces,distance_m=distance_m,width_m=width_m,
                       height_m=height_m,columns=detector_columns,rows=detector_rows,n_glass=n_glass)


def image_metrics(image, target):
    """Comparable incident-normalized error. This is NOT the 0–100 optical index."""
    p=np.asarray(image,float)
    t=np.asarray(target,float)
    if p.shape!=t.shape: raise ValueError('Image and target dimensions differ')
    p=p*p.size; t=t*t.size
    ac=p-p.mean();bc=t-t.mean()
    denom=np.linalg.norm(ac)*np.linalg.norm(bc)
    return {'mse':float(np.mean((p-t)**2)),
            'correlation':float(np.dot(ac.ravel(),bc.ravel())/denom) if denom>1e-20 else 0.,
            'tv_distance':float(.5*np.abs(p-t).sum()/p.size),
            'capture':float(np.asarray(image).sum())}


def seeded_height_variation(z, seed_id, args):
    """Independent, reproducible stochastic restart within a method family.

    The zero seed is the unperturbed candidate. Nonzero seeds perturb only
    interior Z, never initialize XY with unverified or folded geometry.
    The flux evaluator is DETERMINISTIC; these seeds vary the initial object.
    """
    from scipy.ndimage import gaussian_filter
    if seed_id == 0:
        return np.asarray(z, dtype=float).copy()
    rng = np.random.default_rng(seed_id)
    noise = rng.standard_normal((args.rows,args.columns))
    noise = gaussian_filter(noise, sigma=max(3.,args.restart_smooth), mode='reflect')
    noise -= noise.mean()
    noise /= max(float(np.max(np.abs(noise))),1e-12)
    y,x=np.indices(noise.shape)
    edge=np.minimum.reduce((x,args.columns-1-x,y,args.rows-1-y)).clip(0,2)/2
    noise *= edge
    # Relative to the actual seeded sag, capped by a fraction of max sag.
    # This is not a Monte Carlo forward-rendering seed.
    amplitude = min(args.restart_perturbation * args.initial_sag_um * 1e-6,
                    args.restart_perturbation * max(np.ptp(z), 1e-9))
    varied=np.asarray(z,float)+amplitude*noise
    return np.maximum(varied,args.backing_mm*1e-3)


def restart_seed_ids(args):
    try:
        ids=[int(x.strip()) for x in args.restart_seeds.split(',')]
    except (ValueError,AttributeError):
        raise ValueError('Restart seeds must be a comma-separated list of integers')
    if not ids or len(ids)>32 or len(ids)!=len(set(ids)) or any(x<0 or x>=2**32 for x in ids):
        raise ValueError('Provide 1–32 unique nonnegative integer restart seeds')
    return ids


def choose_seed(target, args):
    """Select INITIALIZER FAMILY by mean deterministic-flux error across restarts.

    Then select the best actual physical realization in that winning family.
    Flat is a control and cannot win automatic nonflat selection.
    """
    xy,faces=rectangular_mesh(args.columns,args.rows,args.width_m,args.height_m)
    seeds=make_height_seeds(target,columns=args.columns,rows=args.rows,
        width_m=args.width_m,height_m=args.height_m,distance_m=args.distance_m,
        n_glass=args.n_glass,backing_m=args.backing_mm/1000,
        max_sag_um=args.initial_sag_um,max_slope=args.initial_slope,
        smooth_pixels=args.seed_smoothing)
    ids=restart_seed_ids(args)
    options={}
    for name,z in seeds.items():
        trials=[]
        # Flat is strictly an unperturbed CONTROL.
        trial_ids=([0] if name=='flat' else ids)
        for seed_id in trial_ids:
            v=np.column_stack((xy,seeded_height_variation(z,seed_id,args).ravel()))
            try:
                result=independent_flux(v,faces,pixels=args.pixels,width_m=args.width_m,
                    height_m=args.height_m,distance_m=args.distance_m,n_glass=args.n_glass)
                metrics=image_metrics(result.image,target/target.sum())
                trials.append({'seed_id':seed_id,'valid':True,'scores':metrics,
                               'vertices':v,'image':result.image})
            except ValueError as exc:
                trials.append({'seed_id':seed_id,'valid':False,'reason':str(exc)})
        valid=[trial for trial in trials if trial['valid']]
        if valid:
            # Require all requested restarts valid to prevent a selectively
            # invalid family winning through survivor bias.
            complete=len(valid)==len(trial_ids)
            average=float(np.mean([trial['scores']['mse'] for trial in valid]))
            best_trial=min(valid,key=lambda trial:trial['scores']['mse'])
            options[name]={'valid':complete,'mean_mse':average,
                'std_mse':float(np.std([trial['scores']['mse'] for trial in valid])),
                'scores':{'mse':average},'selected_restart':best_trial['seed_id'],
                'vertices':best_trial['vertices'],'image':best_trial['image'],
                'trials':trials,
                'reason':None if complete else 'Not all restart surfaces were valid'}
        else:
            options[name]={'valid':False,'reason':'No valid restart surface','trials':trials}
    names=[args.seed] if args.seed!='best' else [n for n in options if n!='flat']
    good=[(options[n]['mean_mse'],n) for n in names if options[n]['valid']]
    if not good:
        raise ValueError('No fully valid initializer family; reduce --initial-sag-um or --restart-perturbation')
    _,best=min(good)
    return options[best]['vertices'].copy(),faces,best,options


def initializer_summary(options):
    """JSON-safe family/restart diagnostics, including dispersion and failures."""
    return {name:{key:value for key,value in candidate.items() if key not in ('vertices','image','trials')}
      | {'trials':[{k:v for k,v in trial.items() if k not in ('vertices','image')}
                   for trial in candidate['trials']]}
      for name,candidate in options.items()}

def build_xyz_objective(initial_vertices, faces, target, args):
    """Full XY and Z gradients, with exact differentiation of XY face flux.

    Fixed XY perimeter preserves the total illuminated aperture and ensures
    face flux is source area / physical aperture, with no detached weights.
    """
    import torch
    from optics.paper_flux_xy import xy_flux_image
    import torch.nn.functional as F

    torch.set_num_threads(min(4,max(1,torch.get_num_threads())))
    dtype=torch.float64
    initial=torch.as_tensor(initial_vertices,dtype=dtype)
    faces_t=torch.as_tensor(faces,dtype=torch.long)
    target_t=torch.as_tensor(target/target.sum(),dtype=dtype)
    source_xy=initial[:,:2].reshape(args.rows,args.columns,2)
    initial_z=initial[:,2].reshape(args.rows,args.columns)
    params=torch.nn.Parameter(torch.zeros((3,args.rows,args.columns),dtype=dtype))
    x_edge=torch.minimum(torch.arange(args.columns,dtype=dtype),
                         torch.arange(args.columns-1,-1,-1,dtype=dtype)).clamp(0,2)/2
    y_edge=torch.minimum(torch.arange(args.rows,dtype=dtype),
                         torch.arange(args.rows-1,-1,-1,dtype=dtype)).clamp(0,2)/2
    mask=y_edge[:,None]*x_edge[None,:]
    source_w=getattr(args,'source_width_m',args.width_m)
    source_h=getattr(args,'source_height_m',args.height_m)
    max_dx=args.max_xy_pitch * source_w/(args.columns-1)
    max_dy=args.max_xy_pitch * source_h/(args.rows-1)
    max_dz=args.max_z_change_um*1e-6
    t_scaled=target_t*target_t.numel()
    dark=(t_scaled < t_scaled.amin()+.15*(t_scaled.amax()-t_scaled.amin())).to(dtype)

    def coordinates():
        xy=source_xy+torch.stack((max_dx*torch.tanh(params[0])*mask,
                                 max_dy*torch.tanh(params[1])*mask),dim=-1)
        z=initial_z+max_dz*torch.tanh(params[2])*mask
        return torch.cat((xy.reshape(-1,2),z.reshape(-1,1)),dim=1)

    def corr(a,b):
        aa=(a-a.mean()).flatten();bb=(b-b.mean()).flatten()
        den=torch.linalg.vector_norm(aa)*torch.linalg.vector_norm(bb)
        return (aa*bb).sum()/den.clamp_min(1e-20)

    def objective():
        v=coordinates()
        # No use of the Z-only flux renderer: it detaches source-area weights.
        pred,_,weights,centers=xy_flux_image(v,faces_t,distance_m=args.distance_m,
            width_m=args.width_m,height_m=args.height_m,n_glass=args.n_glass,
            columns=getattr(args,'detector_columns',args.pixels if hasattr(args,'pixels') else None),
            rows=getattr(args,'detector_rows',args.pixels if hasattr(args,'pixels') else None))
        # The differentiable XY renderer normalizes face weights by DETECTOR
        # area; independent flux normalizes by actual illuminated SOURCE area.
        # Compensate exactly, including capture/edge/background derivatives.
        aperture_area=(getattr(args,'source_width_m',args.width_m)
                        *getattr(args,'source_height_m',args.height_m))
        flux_correction=(args.width_m*args.height_m)/aperture_area
        pred=pred*flux_correction*pred.numel()
        residual=pred-t_scaled
        pix=(residual*residual).mean()
        edge=( (pred[:,1:]-pred[:,:-1]-t_scaled[:,1:]+t_scaled[:,:-1]).square().mean()
              +(pred[1:,:]-pred[:-1,:]-t_scaled[1:,:]+t_scaled[:-1,:]).square().mean())
        background=(F.relu(residual).square()*dark).mean()
        raw_corr=corr(pred,t_scaled)
        # Match independent edge/detail correlations while keeping differentiable
        # intensity and geometry penalties to discourage high-index artifacts.
        ep=torch.cat([(pred[:,1:]-pred[:,:-1]).flatten(),
                      (pred[1:,:]-pred[:-1,:]).flatten()])
        et=torch.cat([(t_scaled[:,1:]-t_scaled[:,:-1]).flatten(),
                      (t_scaled[1:,:]-t_scaled[:-1,:]).flatten()])
        edge_corr=corr(ep,et)
        def highpass(a):
            a4=a[None,None]
            return a-F.avg_pool2d(a4,kernel_size=5,stride=1,padding=2)[0,0]
        detail_corr=corr(highpass(pred),highpass(t_scaled))
        cap=pred.sum()/pred.numel()
        # XY and Z regularization is dimensionless in terms of allowed bounds.
        shape=(mask[None]*torch.tanh(params)).square().mean()
        smooth=((params[:,:,1:]-params[:,:,:-1]).square().mean()+
                (params[:,1:,:]-params[:,:-1,:]).square().mean())
        # Penalize fold/near-degenerate area well before the hard check.
        initial_area=(getattr(args,'source_width_m',args.width_m)/(args.columns-1)
                  *getattr(args,'source_height_m',args.height_m)/(args.rows-1))/2
        barrier=F.relu(.35*initial_area - weights*args.width_m*args.height_m).square().mean()/initial_area**2
        offscreen=(F.relu(-centers[:,0]/args.width_m).square()+
                   F.relu(centers[:,0]/args.width_m-1).square()+
                   F.relu(-centers[:,1]/args.height_m).square()+
                   F.relu(centers[:,1]/args.height_m-1).square()).mean()
        loss=(pix+args.edge_weight*edge+args.background_weight*background+
              getattr(args,'edge_corr_weight',.5)*(1-edge_corr)+
              getattr(args,'raw_corr_weight',.4)*(1-raw_corr)+
              getattr(args,'detail_corr_weight',.2)*(1-detail_corr)+
              args.capture_weight*(1-cap).square()+args.offscreen_weight*offscreen+
              args.shape_weight*shape+args.smooth_weight*smooth+args.barrier_weight*barrier)
        return loss, {'mse':pix,'edge':edge,'background':background,'capture':cap,
                      'raw_corr':raw_corr,'edge_corr':edge_corr,'detail_corr':detail_corr,
                      'shape':shape,'offscreen':offscreen,'barrier':barrier}

    return params,coordinates,objective


def optimize(initial_vertices, faces, target, args, progress=None, *, force_full_steps=False, snapshot=None, validate_candidate=None):
    """Monotone trust/line-search XYZ descent with per-attempt diagnostics.

    Candidate scores are ALWAYS obtained later from the independent flux
    renderer. This training loss is aligned with the score but not identical.
    """
    import torch
    params,coords,objective=build_xyz_objective(initial_vertices,faces,target,args)
    with torch.no_grad():initial_loss=float(objective()[0])
    best=initial_loss;best_param=params.detach().clone()
    history=[];no_progress=0
    old_vertices=torch.as_tensor(initial_vertices,dtype=torch.float64)
    for step in range(1,args.steps+1):
        params.grad=None
        loss,detail=objective()
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training objective')
        loss.backward()
        if params.grad is None or not bool(torch.isfinite(params.grad).all()):
            raise RuntimeError('Nonfinite gradient in XYZ optimizer')
        grad=params.grad.detach()
        grad_l2=[float(torch.linalg.vector_norm(grad[k])) for k in range(3)]
        grad_peak=[float(grad[k].abs().max()) for k in range(3)]
        base=-grad.clone()
        for k in range(3):base[k]/=grad[k].abs().max().clamp_min(1e-20)
        base[0]*=getattr(args,'xy_update_scale',12.)
        base[1]*=getattr(args,'xy_update_scale',12.)
        base[2]*=getattr(args,'z_update_scale',4.)
        old=params.detach().clone()
        accepted=False; accepted_alpha=0.; accepted_direction='none'
        rejection_counts={'geometry':0,'nonfinite_loss':0,'nondecreasing_loss':0,'exception':0}
        last_trial_loss=None;last_geometry_reason=None
        attempts=0
        # Differentiable piecewise-overlap gradients can fail at a pixel boundary.
        # Try full XYZ, then Z-only and XY-only directions, without relaxing
        # geometry constraints or accepting increased training loss.
        for label,active in [('XYZ',(0,1,2)),('Z',(2,)),('XY',(0,1))]:
            direction=base.clone()
            for k in range(3):
                if k not in active:direction[k].zero_()
            if not bool(torch.any(direction!=0)):continue
            alpha=args.learning_rate
            for trial in range(args.backtracks):
                attempts+=1
                if alpha<1e-11:break
                with torch.no_grad():params.copy_(old+alpha*direction)
                try:
                    if validate_candidate is not None:
                        validate_candidate(coords().detach().numpy(),faces,args)
                    with torch.no_grad():candidate=float(objective()[0])
                    last_trial_loss=candidate
                    if not np.isfinite(candidate):
                        rejection_counts['nonfinite_loss']+=1
                    elif candidate<best-max(1e-13,abs(best)*1e-12):
                        accepted=True;best=candidate;best_param=params.detach().clone()
                        accepted_alpha=alpha;accepted_direction=label
                        break
                    else:rejection_counts['nondecreasing_loss']+=1
                except ValueError as err:
                    rejection_counts['geometry']+=1
                    last_geometry_reason=str(err)
                except (FloatingPointError,RuntimeError) as err:
                    rejection_counts['exception']+=1
                    last_geometry_reason=str(err)
                alpha*=.5
            if accepted:break
        if not accepted:
            with torch.no_grad():params.copy_(old)
            no_progress+=1
        else:no_progress=0
        xyz=coords().detach()
        row={'step':step,'loss':best,'accepted':accepted,
             'step_size':accepted_alpha,'accepted_direction':accepted_direction,
             'attempted_line_searches':attempts,'rejection_counts':rejection_counts,
             'last_candidate_loss':last_trial_loss,'last_rejection_reason':last_geometry_reason,
             'raw_gradient_norm':float(torch.linalg.vector_norm(grad)),
             'xyz_gradient_l2':grad_l2,'xyz_gradient_peak':grad_peak,
             'max_xy_displacement_um':float((xyz[:,:2]-old_vertices[:,:2]).abs().max())*1e6,
             'max_z_change_um':float((xyz[:,2]-old_vertices[:,2]).abs().max())*1e6,
             'training_components':{k:float(v.detach()) for k,v in detail.items()}}
        history.append(row)
        if progress and (step==1 or step%5==0 or step==args.steps):progress(row)
        if snapshot is not None and (step%10==0 or step==args.steps):
            snapshot(step,xyz.numpy().copy())
        if no_progress>=args.patience and not force_full_steps:break
    if not force_full_steps:
        with torch.no_grad():params.copy_(best_param)
    return coords().detach().numpy(),{'initial_loss':initial_loss,'best_loss':best,
        'attempted_steps':len(history),'accepted_steps':sum(row['accepted'] for row in history),
        'returned_checkpoint':'final_attempted_step' if force_full_steps else 'best_training_loss',
        'history':history}


def save_image(path, image, exposure):
    data=np.clip(np.asarray(image,float)/max(exposure,1e-15),0,1)
    Image.fromarray(np.rint(np.flipud(data)*255).astype('uint8')).save(path)


def run(args):
    import time
    clock=time.perf_counter()
    target=load_target(Path(args.target),args.pixels,args.invert)
    initial,faces,selected,candidates=choose_seed(target,args)
    print('Initializer candidates:',flush=True)
    for name,c in candidates.items():
        print(' ',name,'mean MSE:',c.get('mean_mse'), 'std:',c.get('std_mse'), 'best restart:',c.get('selected_restart'), 'valid:',c['valid'],flush=True)
    print('Selected seed:',selected,flush=True)
    result,training=optimize(initial,faces,target,args,progress=lambda item:print(
        'XYZ step {step}: loss={loss:.6g}, accepted={accepted}, xy={max_xy_displacement_um:.3g} µm, z={max_z_change_um:.3g} µm'.format(**item),flush=True))
    baseline=independent_flux(initial,faces,pixels=args.pixels,width_m=args.width_m,height_m=args.height_m,
        distance_m=args.distance_m,n_glass=args.n_glass)
    final=independent_flux(result,faces,pixels=args.pixels,width_m=args.width_m,height_m=args.height_m,
        distance_m=args.distance_m,n_glass=args.n_glass)
    # Flux image corresponds to the unchanged physical aperture; no per-image power normalization.
    target=target/target.sum()
    start=image_metrics(baseline.image,target);end=image_metrics(final.image,target)
    plate,plate_faces=build_plate(result,faces,args.columns,args.rows)
    if not mesh_is_watertight(plate_faces):raise RuntimeError('Nonmanifold/wrong-winding exported plate')
    out=Path(args.output_dir)
    if out.exists() and any(out.iterdir()):raise FileExistsError('Output folder must not contain files')
    out.mkdir(parents=True,exist_ok=True)
    save_obj(out/'initial_surface.obj',initial,faces)
    save_obj(out/'optimized_surface.obj',result,faces)
    save_obj(out/'optimized_plate.obj',plate,plate_faces)
    save_stl(out/'optimized_plate.stl',plate,plate_faces)
    np.save(out/'target_incident_normalized.npy',target)
    np.save(out/'initial_flux.npy',baseline.image)
    np.save(out/'optimized_flux.npy',final.image)
    exposure=float(np.percentile(target,99.5))
    save_image(out/'target.png',target,exposure)
    save_image(out/'initial_projection.png',baseline.image,exposure)
    save_image(out/'optimized_projection.png',final.image,exposure)
    meta={'workflow':'ot_free_poisson_xyz_flux_v1','no_ot_calls':True,
        'provenance':'regular XY aperture + linearized irradiance Poisson / heightmap candidates + exact differentiable XYZ flux',
        'model':'ideal +Z collimated, mono-index Snell, single exit surface',
        'parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'input_sha256':hashlib.sha256(Path(args.target).read_bytes()).hexdigest(),
        'selected_seed':selected,
        'seed_beats_flat_mse':bool(candidates[selected]['scores']['mse'] < candidates['flat']['scores']['mse']),
        'candidate_seeds':initializer_summary(candidates),
        'training':training,'independent_flux_before':start,'independent_flux_after':end,
        'seconds':round(time.perf_counter()-clock,3)}
    (out/'report.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Independent flux MSE: %.7g -> %.7g; capture %.6f -> %.6f' %
          (start['mse'],end['mse'],start['capture'],end['capture']))
    print('Saved:',out)
    return meta


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',type=Path,required=True,help='Prepared grayscale image or square density .txt')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--columns',type=int,default=22)
    p.add_argument('--rows',type=int,default=30)
    p.add_argument('--pixels',type=int,default=32)
    p.add_argument('--width-m',type=float,default=.0635)
    p.add_argument('--height-m',type=float,default=.0889)
    p.add_argument('--distance-m',type=float,default=.30)
    p.add_argument('--n-glass',type=float,default=1.4585)
    p.add_argument('--backing-mm',type=float,default=3.)
    p.add_argument('--seed',choices=['best','flat','poisson','poisson_inverted','heightmap','multiscale_poisson','lowpass_heightmap','fourier_low_frequency','quadratic_freeform'],default='best')
    p.add_argument('--restart-seeds',default='0,17,29',help='Initial geometry perturbation seeds, NOT renderer seeds')
    p.add_argument('--restart-perturbation',type=float,default=.04,help='Relative initial height perturbation fraction; 0 means no perturbation')
    p.add_argument('--restart-smooth',type=float,default=1.2)
    p.add_argument('--seed-smoothing',type=float,default=1.)
    p.add_argument('--initial-sag-um',type=float,default=250.)
    p.add_argument('--initial-slope',type=float,default=.12)
    p.add_argument('--max-xy-pitch',type=float,default=.15)
    p.add_argument('--max-z-change-um',type=float,default=200.)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--learning-rate',type=float,default=.035)
    p.add_argument('--backtracks',type=int,default=8)
    p.add_argument('--patience',type=int,default=8)
    p.add_argument('--edge-weight',type=float,default=.10)
    p.add_argument('--background-weight',type=float,default=.35)
    p.add_argument('--capture-weight',type=float,default=2.)
    p.add_argument('--offscreen-weight',type=float,default=1.)
    p.add_argument('--shape-weight',type=float,default=.0005)
    p.add_argument('--smooth-weight',type=float,default=.0001)
    p.add_argument('--barrier-weight',type=float,default=5.)
    p.add_argument('--invert',action='store_true')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if not (4<=args.columns<=512 and 4<=args.rows<=512 and 16<=args.pixels<=512 and
            0<args.backing_mm/1000<args.distance_m and 0<args.max_xy_pitch<=.2 and
            0<args.max_z_change_um<=1000 and 0<args.initial_slope<=.25 and
            1<=args.steps<=10000 and 0<args.learning_rate<=.25 and args.backtracks>=1 and
            0<=args.restart_perturbation<=.2 and args.restart_smooth>=.5):
        raise SystemExit('Invalid geometry or training settings')
    restart_seed_ids(args)
    run(args)


if __name__=='__main__':
    # Rune Studio V3 is the supported experimental entrypoint.
    from experiments.ot_free_xyz.v3 import main as v3_main
    v3_main()
