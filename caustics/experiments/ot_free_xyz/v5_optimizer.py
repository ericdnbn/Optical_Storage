"""Rune Studio OT-independent coarse-to-fine 3D optical optimization.

No OT generation/transport call. CPU float64 exact projected-triangle flux.
The full-XYZ trust window REANCHORS to the last accepted geometry after every
window; no cumulative bound to the original initializer is carried forward.
"""
from __future__ import annotations
import numpy as np


def basis_surfaces(columns,rows, count=24):
    """Physical low-frequency DCT-style cosine basis on the full vertex grid."""
    if count<1 or count>64:raise ValueError('Basis count must be 1..64')
    y,x=np.meshgrid(np.linspace(0.,1.,rows),np.linspace(0.,1.,columns),indexing='ij')
    modes=sorted(((kx*kx+ky*ky,kx,ky) for ky in range(7) for kx in range(7)
                  if 0<kx+ky),key=lambda r:(r[0],r[1],r[2]))[:count]
    basis=np.stack([np.cos(kx*np.pi*x)*np.cos(ky*np.pi*y)
                    for _,kx,ky in modes],axis=0)
    return basis,[(kx,ky) for _,kx,ky in modes]


def lens_polynomial_basis(columns,rows):
    y,x=np.meshgrid(np.linspace(-1.,1.,rows),np.linspace(-1.,1.,columns),indexing='ij')
    return np.stack((x*x,y*y,x*y,x,y),axis=0)


def hard_geometry(v,faces,args, *, slope_limit=None):
    from experiments.ot_free_xyz.v3 import validate_geometry
    validate_geometry(v,faces,args)
    if slope_limit is None:slope_limit=getattr(args,'physical_slope_limit',.65)
    rows,cols=args.rows,args.columns
    xyz=np.asarray(v,float).reshape(rows,cols,3)
    dzx=np.diff(xyz[:,:,2],axis=1);dx=np.linalg.norm(np.diff(xyz[:,:,:2],axis=1),axis=-1)
    dzy=np.diff(xyz[:,:,2],axis=0);dy=np.linalg.norm(np.diff(xyz[:,:,:2],axis=0),axis=-1)
    max_slope=max(float(np.max(np.abs(dzx)/np.maximum(dx,1e-12))),
                  float(np.max(np.abs(dzy)/np.maximum(dy,1e-12))))
    if not np.isfinite(max_slope) or max_slope>slope_limit:
        raise ValueError(f'Physical local slope {max_slope:.4g} exceeds limit {slope_limit:.4g}')
    return {'max_axis_slope':max_slope,'minimum_z_mm':float(np.min(v[:,2]))*1000}


def forward_training(v,faces_t,target_t,args,*,kind):
    import torch
    from optics.paper_flux_xy import xy_flux_image
    from experiments.ot_free_xyz.v5_objectives import training_terms
    import torch.nn.functional as F
    pred,tri,weights,centers=xy_flux_image(v,faces_t,
        distance_m=args.distance_m,width_m=args.width_m,height_m=args.height_m,
        n_glass=args.n_glass,columns=args.detector_columns,rows=args.detector_rows)
    # XY-aware renderer normalizes triangle weights by detector area; convert
    # to true illuminated-aperture/incident light, exactly as in V4.
    p=pred*(args.width_m*args.height_m)/(args.source_width_m*args.source_height_m)
    if kind=='dual':
        image_loss,parts=training_terms(p,target_t,objective_kind='dual')
    elif kind=='v4':
        pp=p*p.numel();tt=target_t*p.numel()
        def corr(a,b):
            a=(a-a.mean()).ravel();b=(b-b.mean()).ravel()
            return (a*b).sum()/(torch.linalg.vector_norm(a)*torch.linalg.vector_norm(b)).clamp_min(1e-12)
        residual=pp-tt
        mse=residual.square().mean()
        edge=((pp[:,1:]-pp[:,:-1]-tt[:,1:]+tt[:,:-1]).square().mean()+
              (pp[1:,:]-pp[:-1,:]-tt[1:,:]+tt[:-1,:]).square().mean())
        dark=(tt<tt.amin()+.15*(tt.amax()-tt.amin())).to(tt.dtype)
        bg=(F.relu(residual).square()*dark).mean()
        gx=torch.cat(((pp[:,1:]-pp[:,:-1]).flatten(),(pp[1:,:]-pp[:-1,:]).flatten()))
        gy=torch.cat(((tt[:,1:]-tt[:,:-1]).flatten(),(tt[1:,:]-tt[:-1,:]).flatten()))
        def hp(a):return a-F.avg_pool2d(a[None,None],5,1,2)[0,0]
        e=corr(gx,gy);r=corr(pp,tt);d=corr(hp(pp),hp(tt));capture=p.sum()
        image_loss=(mse+args.edge_weight*edge+args.background_weight*bg+
                 args.edge_corr_weight*(1-e)+args.raw_corr_weight*(1-r)+
                 args.detail_corr_weight*(1-d)+args.capture_weight*(1-capture).square())
        parts={'mse':mse,'edge':edge,'background':bg,'edge_corr':e,
               'raw_corr':r,'detail_corr':d,'capture':capture}
    else:raise ValueError('Loss kind must be dual or v4')
    off=(F.relu(-centers[:,0]/args.width_m).square()+
         F.relu(centers[:,0]/args.width_m-1).square()+
         F.relu(-centers[:,1]/args.height_m).square()+
         F.relu(centers[:,1]/args.height_m-1).square()).mean()
    return image_loss+args.offscreen_weight*off,parts|{'offscreen':off}


def fit_basis(initial,faces,target,args,*,basis,steps,lr,sag_scale_m,stage,progress=None):
    """Autograd fitting of a small number of physical height basis coefficients.

    Lens basis=5 coefficients, freeform basis=24 by default. Full-resolution
    forward renderer throughout, no coarse grid or target correspondences.
    """
    import torch
    if steps<0 or lr<=0 or sag_scale_m<=0:raise ValueError('Invalid parameter fit settings')
    hard_geometry(initial,faces,args)
    initial_t=torch.as_tensor(initial,dtype=torch.float64)
    target_t=torch.as_tensor(target/target.sum(),dtype=torch.float64)
    faces_t=torch.as_tensor(faces,dtype=torch.int64)
    b=torch.as_tensor(basis,dtype=torch.float64)
    params=torch.nn.Parameter(torch.zeros(len(b),dtype=torch.float64))
    def geometry():
        delta=torch.einsum('k,kij->ij',params,b)*sag_scale_m
        return torch.cat((initial_t[:,:2],(initial_t[:,2].reshape(args.rows,args.columns)+delta).reshape(-1,1)),dim=1)
    def value():
        v=geometry()
        loss,comp=forward_training(v,faces_t,target_t,args,kind='dual')
        # A small coefficient penalty suppresses unrealistically large freeform sag.
        return loss+getattr(args,'coefficient_regularization',.0002)*params.square().mean(),comp
    history=[];last_valid=initial.copy()
    for step in range(1,steps+1):
        params.grad=None
        loss,parts=value()
        if not bool(torch.isfinite(loss)):raise RuntimeError(f'Nonfinite {stage} loss')
        loss.backward()
        grad=params.grad.detach().clone()
        if not bool(torch.isfinite(grad).all()):raise RuntimeError(f'Nonfinite {stage} gradient')
        direction=-grad/grad.abs().max().clamp_min(1e-15)
        old=params.detach().clone();before=float(loss.detach())
        accepted=False;reason='no descending valid step';attempts=0
        for i in range(args.backtracks):
            alpha=lr*(.5**i);attempts+=1
            with torch.no_grad():params.copy_(old+alpha*direction)
            try:
                candidate=geometry().detach().numpy()
                hard_geometry(candidate,faces,args)
                with torch.no_grad():after=float(value()[0])
                if np.isfinite(after) and after < before-max(1e-12,abs(before)*1e-12):
                    accepted=True;last_valid=candidate.copy();reason='accepted';break
                reason='nondecreasing loss' if np.isfinite(after) else 'nonfinite loss'
            except (ValueError,RuntimeError,FloatingPointError) as e:reason=str(e)
        if not accepted:
            with torch.no_grad():params.copy_(old)
        row={'step':step,'accepted':accepted,'reason':reason,
             'training_loss':float(value()[0].detach()),'attempts':attempts,
             'learning_rate_accepted':alpha if accepted else 0.,
             'gradient_peak':float(grad.abs().max()),
             'max_coefficient':float(params.detach().abs().max())}
        history.append(row)
        if progress and (step==1 or step%10==0 or step==steps):progress(f'{stage} {step}/{steps}: loss={row["training_loss"]:.6f} accepted={accepted} reason={reason}')
    final=geometry().detach().numpy()
    hard_geometry(final,faces,args)
    return final,{'stage':stage,'steps':steps,'accepted_steps':sum(x['accepted'] for x in history),
                  'history':history,'basis_count':int(len(b)),
                  'sag_scale_um':sag_scale_m*1e6}


def optimize_xyz(initial,faces,target,args,*,steps,kind='dual',progress=None,
                 snapshot=None):
    """Full XYZ with REANCHORED local trust regions (not cumulative seed bounds)."""
    import torch
    if steps<0 or steps>10000:raise ValueError('XYZ refinement steps must be 0..10000')
    anchor=np.asarray(initial,float).copy()
    hard_geometry(anchor,faces,args)
    faces_t=torch.as_tensor(faces,dtype=torch.int64)
    target_t=torch.as_tensor(target/target.sum(),dtype=torch.float64)
    pitch_x=args.source_width_m/(args.columns-1);pitch_y=args.source_height_m/(args.rows-1)
    window=int(getattr(args,'trust_window',10))
    if window<1 or window>100:raise ValueError('Invalid trust window')
    # A *local* per-window movement envelope, never a bound to the initial
    # surface. The accepted geometry becomes the new anchor every window.
    limx=pitch_x*getattr(args,'local_xy_pitch',.35)
    limy=pitch_y*getattr(args,'local_xy_pitch',.35)
    limz=getattr(args,'local_z_um',100.)*1e-6
    yedge=torch.minimum(torch.arange(args.rows,dtype=torch.float64),
            torch.arange(args.rows-1,-1,-1,dtype=torch.float64)).clamp(0,2)/2
    xedge=torch.minimum(torch.arange(args.columns,dtype=torch.float64),
            torch.arange(args.columns-1,-1,-1,dtype=torch.float64)).clamp(0,2)/2
    mask=yedge[:,None]*xedge[None,:]
    history=[];resets=0;previous_loss=None
    for step in range(1,steps+1):
        if step==1 or (step-1)%window==0:
            base=torch.as_tensor(anchor,dtype=torch.float64)
            p=torch.nn.Parameter(torch.zeros((3,args.rows,args.columns),dtype=torch.float64))
            resets+=1
        def vertices():
            diff=torch.stack((limx*torch.tanh(p[0])*mask,
                              limy*torch.tanh(p[1])*mask,
                              limz*torch.tanh(p[2])*mask),dim=-1)
            return base+diff.reshape(-1,3)
        def objective():
            v=vertices();image_loss,parts=forward_training(v,faces_t,target_t,args,kind=kind)
            # Penalize excessive local mesh warping, independently of the
            # global distance already traveled from the initializer.
            shape=(torch.tanh(p)*mask[None]).square().mean()
            smooth=((p[:,:,1:]-p[:,:,:-1]).square().mean()+
                    (p[:,1:,:]-p[:,:-1,:]).square().mean())
            return image_loss+args.shape_weight*shape+args.smooth_weight*smooth,parts
        p.grad=None
        loss,parts=objective();loss.backward()
        grad=p.grad.detach().clone()
        if not bool(torch.isfinite(grad).all()):raise RuntimeError('Nonfinite full-XYZ gradient')
        direction=-grad.clone()
        grad_norms=[]
        for k in range(3):
            norm=grad[k].abs().max().clamp_min(1e-20)
            grad_norms.append(float(torch.linalg.vector_norm(grad[k])))
            direction[k]/=norm
        direction[0]*=getattr(args,'xy_update_scale',12.)
        direction[1]*=getattr(args,'xy_update_scale',12.)
        direction[2]*=getattr(args,'z_update_scale',8.)
        old=p.detach().clone();before=float(loss.detach())
        accepted=False;reason='all directions rejected';last_loss=None;attempts=0;direction_label=None
        for label,axes in [('XYZ',(0,1,2)),('Z',(2,)),('XY',(0,1))]:
            d=direction.clone()
            for j in range(3):
                if j not in axes:d[j].zero_()
            for trial in range(args.backtracks):
                alpha=args.learning_rate*.5**trial;attempts+=1
                with torch.no_grad():p.copy_(old+alpha*d)
                try:
                    candidate=vertices().detach().numpy()
                    hard_geometry(candidate,faces,args)
                    with torch.no_grad():candidate_loss=float(objective()[0])
                    last_loss=candidate_loss
                    if np.isfinite(candidate_loss) and candidate_loss<before-max(1e-12,abs(before)*1e-12):
                        accepted=True;anchor_candidate=candidate.copy();reason='accepted'
                        direction_label=label;break
                    reason='nondecreasing loss' if np.isfinite(candidate_loss) else 'nonfinite loss'
                except (ValueError,RuntimeError,FloatingPointError) as e:reason=str(e)
            if accepted:break
        if not accepted:
            with torch.no_grad():p.copy_(old)
        current=vertices().detach().numpy()
        # At the END of a block, accepted local geometry becomes the new
        # reference. This permits unbounded cumulative progress subject to
        # HARD physical geometry constraints, never original seed limits.
        if step%window==0 or step==steps:anchor=current.copy()
        row={'step':step,'accepted':accepted,'training_loss':float(objective()[0].detach()),
             'loss_kind':kind,'trust_anchor_count':resets,'reason':reason,'direction':direction_label,
             'attempts':attempts,'candidate_loss':last_loss,'xyz_gradient_l2':grad_norms,
             'max_xy_from_original_um':float(np.max(np.abs(current[:,:2]-initial[:,:2])))*1e6,
             'max_z_from_original_um':float(np.max(np.abs(current[:,2]-initial[:,2])))*1e6,
             'local_xy_limit_um':max(limx,limy)*1e6,'local_z_limit_um':limz*1e6}
        history.append(row)
        if progress and (step==1 or step%10==0 or step==steps):
            progress(f'XYZ [{kind}] {step}/{steps} loss={row["training_loss"]:.6f} accepted={accepted} moveXY={row["max_xy_from_original_um"]:.3f}µm')
        if snapshot is not None and (step%getattr(args,'save_every',50)==0 or step==steps):
            snapshot(step,current.copy(),row)
    return anchor,{'objective_kind':kind,'attempted_steps':steps,
                   'accepted_steps':sum(r['accepted'] for r in history),
                   'trust_reanchors':resets,'history':history,
                   'cumulative_displacement_bounds':False,
                   'hard_geometry_validated':True}
