"""V7 isolated 70/30 vs 80/20 training objectives; no changes to V5/V6.

Only the *outer* mixture weight changes. The full physical XYZ optimizer is
a version-locked copy of V5 optimize_xyz with forward loss injection.
Hard geometry, step directions, constraints, and reanchoring are identical.
"""
from __future__ import annotations
import numpy as np
from experiments.ot_free_xyz.v5_optimizer import hard_geometry, forward_training

def forward_training_reweighted(v,faces_t,target_t,args,*,photo_weight):
    total,parts=forward_training(v,faces_t,target_t,args,kind='dual')
    # The inherited loss includes offscreen penalty; preserve it exactly.
    reconstructed=((1.-photo_weight)*parts['structure_loss']+
                   photo_weight*parts['photometric_loss']+
                   args.offscreen_weight*parts['offscreen'])
    return reconstructed,parts

def optimize_xyz_weighted(initial,faces,target,args,*,steps,kind='dual',progress=None,
                 snapshot=None,photo_weight=.70):
    """Full XYZ with REANCHORED local trust regions (not cumulative seed bounds)."""
    import torch
    if kind!='dual':raise ValueError('V7 only uses dual loss, with separately configurable outer weight')
    if not 0<photo_weight<1:raise ValueError('Invalid photo_weight')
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
            v=vertices();image_loss,parts=forward_training_reweighted(v,faces_t,target_t,args,photo_weight=photo_weight)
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
    return anchor,{'objective_kind':f'dual_photo_{photo_weight:.2f}','attempted_steps':steps,
                   'accepted_steps':sum(r['accepted'] for r in history),
                   'trust_reanchors':resets,'history':history,
                   'cumulative_displacement_bounds':False,
                   'hard_geometry_validated':True}
