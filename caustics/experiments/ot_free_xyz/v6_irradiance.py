"""Research-only weighted-Poisson detector correction mapped to a refractive exit surface.

No OT map is constructed. This is an approximate, damped, nonconvex proposal;
independent forward flux and geometry validation decide acceptance.
"""
from __future__ import annotations
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, LinearOperator
from scipy.ndimage import map_coordinates, gaussian_filter
from optics.ot_free_initialization import _neumann_poisson
from experiments.ot_free_xyz.v5_optimizer import hard_geometry


def weighted_potential(observed, target, pixel_dx, pixel_dy, *, floor=0.05,
                       rtol=5e-6, maxiter=4000):
    """Solve -div((I+floor) grad(phi))=T-I on detector with no-flux edges.

    Both inputs are nonnegative incident-flux pixels. Captured light is
    renormalized ONLY to construct the correction; actual capture is retained
    for independent scoring. Spatial discretization uses face harmonic means.
    """
    a=np.asarray(observed,np.float64); b=np.asarray(target,np.float64)
    if (a.shape!=b.shape or a.ndim!=2 or min(a.shape)<4 or
        not np.isfinite(a).all() or not np.isfinite(b).all() or
        np.any(a<0) or np.any(b<0) or a.sum()<=0 or b.sum()<=0 or
        pixel_dx<=0 or pixel_dy<=0 or floor<=0 or maxiter<1):
        raise ValueError('Invalid weighted Poisson inputs')
    ny,nx=a.shape;n=nx*ny
    inc=a/a.sum()*n; tgt=b/b.sum()*n
    weights=inc+floor
    wx=2*weights[:,:-1]*weights[:,1:]/(weights[:,:-1]+weights[:,1:])/pixel_dx**2
    wy=2*weights[:-1,:]*weights[1:,:]/(weights[:-1,:]+weights[1:,:])/pixel_dy**2
    ix=np.arange(n,dtype=np.int64).reshape(ny,nx)
    i=np.r_[ix[:,:-1].ravel(),ix[:-1,:].ravel()]
    j=np.r_[ix[:,1:].ravel(),ix[1:,:].ravel()]
    w=np.r_[wx.ravel(),wy.ravel()]
    rows=np.r_[i,j,i,j]
    cols=np.r_[i,j,j,i]
    vals=np.r_[w,w,-w,-w]
    A=sparse.coo_matrix((vals,(rows,cols)),shape=(n,n)).tocsr()
    # Fix the constant-potential nullspace with an extremely small ridge.
    A=A+sparse.eye(n,format='csr')*(1e-6/min(pixel_dx,pixel_dy)**2)
    rhs=(tgt-inc);rhs-=rhs.mean();rhs=rhs.ravel()
    diag=A.diagonal()
    preconditioner=LinearOperator((n,n),matvec=lambda v:v/diag)
    try:
        x,info=cg(A,rhs,rtol=rtol,atol=0,maxiter=maxiter,M=preconditioner)
    except TypeError:  # Older SciPy used tol instead of rtol.
        x,info=cg(A,rhs,tol=rtol,maxiter=maxiter,M=preconditioner)
    if info!=0 or not np.isfinite(x).all():
        raise RuntimeError(f'Weighted Poisson CG did not converge (info={info})')
    phi=x.reshape(ny,nx);phi-=phi.mean()
    return phi,{'solver':'cg','iterations_limit':maxiter,'relative_residual':
                float(np.linalg.norm(A@x-rhs)/max(np.linalg.norm(rhs),1e-15)),
                'floor_relative_to_mean':floor}


def _face_exit_map(vertices,faces,args):
    tri=np.asarray(vertices,float)[faces]
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    norm=cross/np.maximum(np.linalg.norm(cross,axis=1)[:,None],1e-20)
    c=norm[:,2]
    tangent=np.array([0.,0.,1.])-c[:,None]*norm
    k=1-args.n_glass**2*np.einsum('ij,ij->i',tangent,tangent)
    if np.any(k<=1e-8) or np.any(c<=0):
        raise ValueError('Invalid refraction domain for detector feedback')
    direction=args.n_glass*tangent+np.sqrt(k)[:,None]*norm
    centroids=tri.mean(axis=1)
    hits=centroids[:,:2]+(args.distance_m-centroids[:,2,None])*direction[:,:2]/direction[:,2,None]
    return hits,centroids


def correction_direction(vertices,faces,target,args,*,floor=.05,max_shift_pixels=.5,
                         smooth_px=2.,max_sag_um=80.,observed=None):
    """Pull back a global detector displacement field using current Snell rays.

    Then project its approximate source-plane slope correction into an
    integrable scalar-height field using a second Poisson solve. Not an exact
    inverse of the nonlinear Snell mapping; line search is essential.
    """
    if floor<=0 or max_shift_pixels<=0 or smooth_px<0 or max_sag_um<=0:
        raise ValueError('Invalid feedback controls')
    from experiments.ot_free_xyz.benchmark_v5 import _score
    hard_geometry(vertices,faces,args)
    if observed is None: _,observed=_score(vertices,faces,target,args)
    dx=args.width_m/args.detector_columns;dy=args.height_m/args.detector_rows
    phi,solver=weighted_potential(observed,target,dx,dy,floor=floor)
    gy,gx=np.gradient(phi,dy,dx)
    # Limit extreme dark-region velocities without eliminating direction.
    speed=np.hypot(gx,gy)
    p95=float(np.percentile(speed,95))
    desired=max_shift_pixels*min(dx,dy)
    scale=desired/max(p95,1e-18)
    gx=np.clip(gx*scale,-2*desired,2*desired)
    gy=np.clip(gy*scale,-2*desired,2*desired)
    hits,centroids=_face_exit_map(vertices,faces,args)
    row=hits[:,1]/dy-.5;col=hits[:,0]/dx-.5
    valid=(row>=0)&(row<=args.detector_rows-1)&(col>=0)&(col<=args.detector_columns-1)
    ux=np.zeros(len(faces));uy=np.zeros(len(faces))
    ux[valid]=map_coordinates(gx,[row[valid],col[valid]],order=1,mode='nearest')
    uy[valid]=map_coordinates(gy,[row[valid],col[valid]],order=1,mode='nearest')
    q=(args.n_glass-1)*np.maximum(args.distance_m-centroids[:,2],1e-8)
    area=0.5*np.cross(vertices[faces[:,1],:2]-vertices[faces[:,0],:2],
                      vertices[faces[:,2],:2]-vertices[faces[:,0],:2])
    # Area-weighted face->vertex pullback. The source is approximately uniform.
    flat=faces.ravel();mass=np.repeat(area,3)
    count=np.bincount(flat,weights=mass,minlength=len(vertices)).clip(1e-25)
    sx=np.bincount(flat,weights=np.repeat(area*ux/q,3),minlength=len(vertices))/count
    sy=np.bincount(flat,weights=np.repeat(area*uy/q,3),minlength=len(vertices))/count
    sx=sx.reshape(args.rows,args.columns);sy=sy.reshape(args.rows,args.columns)
    sdx=args.source_width_m/(args.columns-1);sdy=args.source_height_m/(args.rows-1)
    div=np.gradient(sx,sdx,axis=1)+np.gradient(sy,sdy,axis=0)
    dz=_neumann_poisson(div,sdx,sdy)
    if smooth_px:dz=gaussian_filter(dz,smooth_px,mode='reflect')
    dz-=dz.min() # remain above the existing backing; uniform Z shift is free
    peak=float(np.ptp(dz))
    if peak>max_sag_um*1e-6:dz*=max_sag_um*1e-6/peak
    if not np.isfinite(dz).all():raise FloatingPointError('Nonfinite Poisson correction')
    return dz.reshape(-1),{'weighted_solver':solver,'detector_velocity_p95_m':p95,
                            'detector_displacement_cap_pixels':max_shift_pixels,
                            'active_face_fraction':float(valid.mean()),
                            'proposed_height_range_um':float(np.ptp(dz))*1e6}


def apply_correction(vertices,faces,target,args,*,floor=.05,max_shift_pixels=.5,
                     smooth_px=2.,max_sag_um=80.,backtracks=9):
    """Accept only independently measured improvement in V5 photometric score."""
    from experiments.ot_free_xyz.benchmark_v5 import _score
    before_scores,before_image=_score(vertices,faces,target,args)
    before=before_scores['dual']['photometric_score']
    dz,diagnostics=correction_direction(vertices,faces,target,args,
        floor=floor,max_shift_pixels=max_shift_pixels,smooth_px=smooth_px,
        max_sag_um=max_sag_um,observed=before_image)
    out=np.asarray(vertices,float).copy()
    diagnostics.update({'accepted':False,'before_photometric':before,'after_photometric':before,
                        'attempts':0,'reason':'non-improving independent photometric score'})
    for i in range(backtracks):
        fraction=2.**(-i);candidate=np.asarray(vertices,float).copy()
        candidate[:,2]+=fraction*dz
        diagnostics['attempts']=i+1
        try:
            hard_geometry(candidate,faces,args)
            score,_=_score(candidate,faces,target,args)
            new=score['dual']['photometric_score']
            if np.isfinite(new) and new>before+1e-7:
                diagnostics.update({'accepted':True,'reason':'accepted',
                    'fraction':fraction,'after_photometric':new,'scores':score})
                return candidate,diagnostics
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            diagnostics['reason']=str(exc)
    return out,diagnostics
