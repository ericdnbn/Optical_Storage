import numpy as np
from scipy.fft import dctn,idctn
from scipy.sparse.linalg import LinearOperator,lsmr
LINEAR_TOL=1e-7
def preconditioner(eq, z, J, *, free=True):
    """Neumann spectral shape modes, plus a separately scaled constant mode.
    DCT is orthonormal. Unlike V22.3, no subtraction of the center value.
    Use the scale of the lowest nonzero spatial frequency for the constant.
    Equilibrating the nearly null optical height column amplifies it by
    orders of magnitude; avoid that ill-conditioning without pinning Z.
    """
    h,w = eq.shape; n=h*w; p=eq.p
    lam=(4*np.sin(np.pi*np.arange(h)/(2*h))**2/eq.dy**2)[:,None]+(4*np.sin(np.pi*np.arange(w)/(2*w))**2/eq.dx**2)[None,:]
    fac=(p.n_glass-1)*(p.distance_m-float(z.mean()))*1e-6
    if not np.isfinite(fac) or fac<=0: raise ValueError('Invalid elliptic scale')
    lam[0,0]=1.; inv=1/(fac*lam)
    norm=float(np.linalg.norm(J@np.full(n,1/np.sqrt(n))))
    inv[0,0]=max(inv[0,1],inv[1,0]) if free else 0.
    def mv(x): return idctn(np.asarray(x).reshape(h,w)*inv,norm='ortho').ravel()
    def rm(y): return (dctn(np.asarray(y).reshape(h,w),norm='ortho')*inv).ravel()
    return LinearOperator((n,n),matvec=mv,rmatvec=rm,dtype=np.float64), norm
def boundary_basis(eq):
    """Smooth edge-lifting modes. These modes have nonzero normal derivatives
    at the boundary, unlike the ideal homogeneous Neumann cosine basis.
    Orthonormalized, mean zero, no pinned vertex or forced zero-mean update.
    """
    if hasattr(eq,'v225_boundary_basis'): return eq.v225_boundary_basis
    h,w=eq.shape; x,y=np.meshgrid(np.linspace(0,1,w),np.linspace(0,1,h))
    modes=[x,y,x*x,y*y,x*y]
    for t,norm in [(x,y),(1-x,y),(y,x),(1-y,x)]:
        for k in (1,2): modes.append(np.exp(-4*t)*np.cos(k*np.pi*norm))
    U=np.stack([a.ravel()-a.mean() for a in modes],axis=1)
    U,_=np.linalg.qr(U,mode='reduced'); eq.v225_boundary_basis=U
    return U

def row_weights(eq):
    ni,nb=((eq.shape[0]-2)*(eq.shape[1]-2),2*sum(eq.shape))
    # Equal aggregate weight for equal RMS in the two normalized blocks.
    # This changes the LS compromise if the discrete equations are incompatible,
    # but does not change their common zero set. Report both norms.
    return np.r_[np.ones(ni),np.full(nb,np.sqrt(ni/nb))]

def merit(R,weights): return float(np.linalg.norm(weights*R)/np.sqrt(len(R)))

def weighted_stats(eq,R,s):
    ni,nb=((eq.shape[0]-2)*(eq.shape[1]-2),2*sum(eq.shape)); W=row_weights(eq); s=dict(s)
    s.update(weighted_rms=merit(R,W),boundary_rms_normalized=float(np.sqrt(np.mean(R[ni:]**2))),interior_mean=float(R[:ni].mean()),boundary_squared_residual_share=float(np.dot(R[ni:],R[ni:])/max(np.dot(R,R),1e-300)))
    return s

def linear(eq,z,f,R,maxiter):
    """Right preconditioner: inherited free-height DCT inverse plus a small
    boundary-lifting block equilibrated with the actual weighted Jacobian.
    The block is an additional numerical basis, not a restriction on the update.
    """
    J=eq.jacobian(z,f); n=J.shape[1]; W=row_weights(eq)
    P,constant_norm=preconditioner(eq,z,J)
    U=boundary_basis(eq); G=(J@U)*W[:,None]
    # Stable small dense SVD; cap the *preconditioner* scale at the inherited
    # low-frequency scale, not the actual displacement. Global height is free in P.
    left,sigma,Vh=np.linalg.svd(G,full_matrices=False)
    del G,left
    p=eq.p; cap=1/((p.n_glass-1)*(p.distance_m-float(z.mean()))*1e-6 * min(4*np.sin(np.pi/(2*eq.shape[0]))**2/eq.dy**2,4*np.sin(np.pi/(2*eq.shape[1]))**2/eq.dx**2))
    inv=1/np.maximum(sigma,1/cap); Q=(U@Vh.T)*inv[None,:]; k=Q.shape[1]
    def lift(t): return P.matvec(t[:n])+Q@t[n:]
    def adj(t): return np.r_[P.rmatvec(t),Q.T@t]
    K=LinearOperator((J.shape[0],n+k),matvec=lambda t:W*(J@lift(t)),rmatvec=lambda t:adj(J.T@(W*t)),dtype=np.float64)
    sol=lsmr(K,-W*R,atol=LINEAR_TOL,btol=LINEAR_TOL,maxiter=maxiter)
    d=lift(sol[0]); jd=J@d
    if not np.isfinite(d).all() or not np.isfinite(jd).all(): raise FloatingPointError('Nonfinite direction')
    return d,dict(stop_code=int(sol[1]),iterations=int(sol[2]),linear_relative_residual=float(np.linalg.norm(jd+R)/max(np.linalg.norm(R),1e-300)),weighted_linear_relative_residual=float(np.linalg.norm(W*(jd+R))/max(np.linalg.norm(W*R),1e-300)),weighted_directional_derivative=float((W*R)@(W*jd)),boundary_block_singular_values=sigma.tolist(),constant_column_norm=constant_norm,mean_direction_um=float(d.mean()),rms_direction_um=float(np.sqrt(np.mean(d*d))),max_abs_direction_um=float(abs(d).max()))
