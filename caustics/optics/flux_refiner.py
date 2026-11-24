"""Image-space objective for exact facet-flux refinement (Update 1C).

Deliberately keeps the existing Rune parameterization, optimizer, original
geometry, and MC validation. Only the differentiable *training renderer* and
image quality terms are replaced. The 1B NumPy integrator is independent.
"""
from __future__ import annotations

from optics.differentiable_flux import render_flux_torch


def build_flux_refiner(args, original_v, faces, density, plate_top_z):
    import torch
    import torch.nn.functional as F
    # This establishes the exact same correction-grid, anchor mask and plate
    # height reference as the existing sampled method, without using its render.
    from render_guided_refinement import build_refiner, correction_grid_shape
    torch,parameters,corrected,_,_,base_z,target = build_refiner(
        args,original_v,faces,density,plate_top_z)
    if args.face_samples:
        raise ValueError('Flux refinement uses ALL faces; set --face-samples 0')
    dtype=base_z.dtype
    xy=torch.as_tensor(original_v[:,:2],dtype=dtype)
    triangles=torch.as_tensor(faces,dtype=torch.long)
    n=args.detector_pixels

    def render(z):
        vertices=torch.cat((xy,z[:,None]),dim=1)
        result=render_flux_torch(vertices,triangles,distance_m=args.distance,
            width_m=args.width_m,height_m=args.height_m,columns=n,rows=n,
            n_glass=args.n_glass,face_batch_size=args.flux_face_batch_size,
            pixel_batch_size=args.flux_pixel_batch_size,
            max_cells_per_face=args.flux_max_cells_per_face,
            checkpoint=args.checkpoint,backend=args.flux_backend)
        return (result['image'].reshape(1,1,n,n)*(n*n),
                result['offscreen_penalty'],result['captured_fraction'])

    # Grayscale values already encode the target density floor. The background
    # loss penalizes EXCESS light above the intended density, not zeroing it.
    baseline=target[0,0]
    gradx=F.pad((baseline[:,1:]-baseline[:,:-1]).abs(),(0,1,0,0))
    grady=F.pad((baseline[1:,:]-baseline[:-1,:]).abs(),(0,0,0,1))
    feature=gradx+grady
    feature=feature/(feature.mean().clamp_min(1e-12)*4)
    feature=feature.clamp(0,8).detach()
    # Consistently dark targets can have no dark/background region; in that
    # case the extra penalty should disappear rather than bias all pixels.
    low=baseline.amin(); high=baseline.amax()
    background=((baseline < low+.15*(high-low)) & (high-low > 1e-6)).detach()
    pitch=min(args.width_m,args.height_m)/n
    mx=pitch/(args.width_m/n);my=pitch/(args.height_m/n)
    ch,cw=correction_grid_shape(args)

    def objective(z):
        pred,capture_pen,cap=render(z)
        diff=pred-target
        pixel=diff.square().mean()
        edge_x=((pred[:,:,:,1:]-pred[:,:,:,:-1])-
                (target[:,:,:,1:]-target[:,:,:,:-1]))*mx
        edge_y=((pred[:,:,1:,:]-pred[:,:,:-1,:])-
                (target[:,:,1:,:]-target[:,:,:-1,:]))*my
        edge=edge_x.square().mean()+edge_y.square().mean()
        # Weighted luminance error near true contours, not just all gradients
        # indiscriminately: discourages broken labels and false edge shifts.
        feature_loss=(diff.square()*feature[None,None]).mean()
        background_loss=(F.relu(diff).square()*background[None,None]).mean()
        delta=(z-base_z).reshape(args.rows,args.columns)/(args.max_delta_um*1e-6)
        # Difference from an arbitrary global Z shift is not a valid roughness
        # statistic. Regularizers apply to actual sag differences/corrections.
        trust=delta.square().mean()
        slope=((delta[:,1:]-delta[:,:-1]).square().mean()+
               (delta[1:,:]-delta[:-1,:]).square().mean())
        curv=((delta[:,2:]-2*delta[:,1:-1]+delta[:,:-2]).square().mean()+
              (delta[2:,:]-2*delta[1:-1,:]+delta[:-2,:]).square().mean())
        shape=slope+curv
        # Genuine exact capture penalty (not a surrogate histogram), plus
        # centroid distance for facets that are entirely off the detector.
        capture=(F.relu(1-cap).square()+capture_pen)
        loss=(pixel+args.edge_weight*edge+
              args.flux_feature_weight*feature_loss+
              args.flux_background_weight*background_loss+
              args.trust_weight*trust+args.smoothness_weight*shape+
              args.loss_weight*capture)
        return loss,{'pixel':pixel,'edge':edge,'feature':feature_loss,
                    'background':background_loss,'trust':trust,'shape':shape,
                    'capture':capture,'fraction':cap}
    return torch,parameters,corrected,objective,render,base_z,target
