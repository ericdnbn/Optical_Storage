import numpy as np
import time
from scipy.sparse import csr_matrix,diags,kron
from scipy.sparse.linalg import LinearOperator,lsmr
from . import conservation as old
from . import spectral as base
from .multigrid import get_preconditioner
ALLOC=.65
COARSE=(23,17)
def seed(eq,allocation=ALLOC):
    """New quadratic using detector/aperture magnification and mean air throw.
    The quadratic is only an approximation; solve the exact uniform PDE first.
    """
    p=eq.p; lo,hi=old.bounds(p)
    x=eq.X-p.x_offset_m-p.width_m/2; y=eq.Y-p.y_offset_m-p.height_m/2
    mx=p.detector_width_m/p.width_m; my=p.detector_height_m/p.height_m
    zmean=lo+allocation*(hi-lo)
    for _ in range(8):
        kx=(mx-1)/((p.n_glass-1)*(p.distance_m-zmean))
        ky=(my-1)/((p.n_glass-1)*(p.distance_m-zmean))
        z=.5*(kx*x*x+ky*y*y); z-=z.min()
        spare=hi-lo-float(np.ptp(z))
        if spare<0: raise ValueError('Uniform quadratic cannot fit physical profile')
        z+=lo+allocation*spare; zmean=float(z.mean())
    return np.column_stack((eq.X.ravel(),eq.Y.ravel(),z.ravel()))

def interp1(n,m):
    t=np.linspace(0,m-1,n); i=np.minimum(t.astype(int),m-2); a=t-i
    return csr_matrix((np.r_[1-a,a],(np.tile(np.arange(n),2),np.r_[i,i+1])),shape=(n,m))

def coarse_basis(eq):
    if not hasattr(eq,'v227_coarse'):
        h,w=eq.shape; hh,ww=min(h,COARSE[0]),min(w,COARSE[1])
        B=kron(interp1(h,hh),interp1(w,ww),format='csr')
        B=B@diags(1/np.sqrt(np.asarray(B.power(2).sum(axis=0)).ravel()))
        eq.v227_coarse=B.tocsr()
    return eq.v227_coarse

def linear_operator(eq,z,f,R):
    """Two-level deflated right preconditioner of the same weighted LS problem.
    Solve the well-resolved coarse subspace exactly, then project its image
    out of the native Krylov system. The DCT/boundary block spans all remaining
    directions (including the weak constant mode). A scale cutoff applies only
    to which coarse modes are eliminated; no optical equation or height variable
    is removed. The projected operator has an exact transpose.
    """
    J=eq.jacobian(z,f); W=base.row_weights(eq); n=J.shape[1]
    P,cn=get_preconditioner(eq,z,J,W)
    p=eq.p; cap=1/((p.n_glass-1)*(p.distance_m-float(z.mean()))*1e-6*min(4*np.sin(np.pi/(2*eq.shape[0]))**2/eq.dy**2,4*np.sin(np.pi/(2*eq.shape[1]))**2/eq.dx**2))
    U=base.boundary_basis(eq); G=(J@U)*W[:,None]
    _,s,Vh=np.linalg.svd(G,full_matrices=False); del G
    Q=(U@Vh.T)/np.maximum(s,1/cap)[None,:]; k=Q.shape[1]
    B=coarse_basis(eq); A=(J@B).multiply(W[:,None]).tocsr()
    gram=(A.T@A).toarray(); ev,V=np.linalg.eigh((gram+gram.T)*.5)
    good=ev>cap**-2; C=V[:,good]/np.sqrt(ev[good])[None,:]
    def coeff(y): return C@(C.T@(A.T@y))
    def project(y): return y-A@coeff(y)
    def p0(t): return P.matvec(t[:n])+Q@t[n:]
    def adj(t): return np.r_[P.rmatvec(t),Q.T@t]
    d0=B@coeff(-W*R)
    def lift(t):
        u=p0(t); return u-B@coeff(W*(J@u))
    K=LinearOperator((J.shape[0],n+k),matvec=lambda t:project(W*(J@p0(t))),rmatvec=lambda t:adj(J.T@(W*project(t))),dtype=np.float64)
    return K,lift,J,W,d0,dict(method='deflated_'+getattr(eq,'preconditioner_name','DCT')+'_boundary',constant_column_norm=cn,preconditioner=dict(eq.preconditioner_info),coarse_modes=B.shape[1],deflated_rank=int(good.sum()),boundary_modes=k,coarse_min_eigenvalue=float(ev.min()),coarse_max_eigenvalue=float(ev.max()),preconditioner_scale_cap=float(cap),coarse_only_relative_residual=float(np.linalg.norm(W*(R+J@d0))/max(np.linalg.norm(W*R),1e-300)))

def direction(K,lift,J,W,d0,R,maxiter,damp,meta):
    t=time.monotonic(); sol=lsmr(K,-W*(R+J@d0),atol=meta.get("linear_atol",1e-7),btol=meta.get("linear_btol",1e-7),maxiter=maxiter,damp=damp)
    d=d0+lift(sol[0]); jd=J@d
    if not np.isfinite(d).all() or not np.isfinite(jd).all(): raise FloatingPointError('Nonfinite Newton direction')
    return d,dict(meta,stop_code=int(sol[1]),iterations=int(sol[2]),norm_A=float(sol[5]),condition_estimate=float(sol[6]),damping=float(damp),weighted_linear_relative_residual=float(np.linalg.norm(W*(R+jd))/max(np.linalg.norm(W*R),1e-300)),weighted_directional_derivative=float((W*R)@(W*jd)),rms_direction_um=float(np.sqrt(np.mean(d*d))),mean_direction_um=float(d.mean()),max_abs_direction_um=float(abs(d).max()),linear_seconds=time.monotonic()-t)

def stats(eq,v,f):
    R,s=eq.residual(v[:,2].reshape(eq.shape),f); s=base.weighted_stats(eq,R,s)
    return R,s

def valid(s): return min(s['min_map_jacobian'],s['min_det_central'])>0

def fields(eq,v,f):
    """Full spatial data for diagnosing disagreement of analytical vs sampled map.
    Discrete cell field = minimum of four edge-pair determinants per cell.
    """
    z=v[:,2].reshape(eq.shape); eq.gauge=float(z[eq.center]); R,fx,fy,det=eq.local(eq.derivatives(z),f)
    xy=np.stack((fx,fy),-1); dx=np.diff(xy,axis=1)/eq.dx; dy=np.diff(xy,axis=0)/eq.dy
    cell=np.minimum.reduce([a[...,0]*b[...,1]-a[...,1]*b[...,0] for a in (dx[:-1],dx[1:]) for b in (dy[:,:-1],dy[:,1:])])
    i,j=map(int,np.unravel_index(np.argmin(det),det.shape)); ci,cj=map(int,np.unravel_index(np.argmin(cell),cell.shape))
    nearby=cell[max(0,i-1):min(cell.shape[0],i+1),max(0,j-1):min(cell.shape[1],j+1)]
    rec=dict(analytic_min=float(det[i,j]),analytic_min_row_column=[i,j],analytic_min_xy_mm=[float(eq.X[i,j]*1000),float(eq.Y[i,j]*1000)],analytic_min_on_boundary=bool(i in (0,det.shape[0]-1) or j in (0,det.shape[1]-1)),discrete_min=float(cell[ci,cj]),discrete_min_cell_row_column=[ci,cj],discrete_min_adjacent_to_analytic_min=float(nearby.min()),analytic_percentiles=np.percentile(det,[0,.01,.1,1,50,99,100]).tolist(),discrete_percentiles=np.percentile(cell,[0,.01,.1,1,50,99,100]).tolist())
    return rec,dict(analytic_det=det,discrete_cell_det=cell,interior_residual=R[:(eq.shape[0]-2)*(eq.shape[1]-2)].reshape(eq.shape[0]-2,eq.shape[1]-2))
