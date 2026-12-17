"""Right preconditioner only; nonlinear grid and residual are never coarsened.
A symmetric Galerkin V-cycle for a variable-coefficient graph elliptic surrogate
of the actual weighted Jacobian. It is not an inverse of J or a claim of AMG
optimality. LSMR still solves the full rectangular weighted system.
"""
import time
import numpy as np
from scipy.sparse import csr_matrix, diags, kron
from scipy.sparse.linalg import LinearOperator, splu
from .spectral import preconditioner as dct


def transfer(n,m):
    t=np.linspace(0,m-1,n); i=np.minimum(t.astype(int),m-2); a=t-i
    return csr_matrix((np.r_[1-a,a],(np.tile(np.arange(n),2),np.r_[i,i+1])),shape=(n,m))

class Cycle:
    def __init__(self,A,shape):
        self.A=A.tocsr(); self.shape=shape; self.P=None
        # Bound eigenvalues of D^-1/2 A D^-1/2 by row sums of D^-1 A.
        d=A.diagonal(); self.smooth=(.8/max(1.,float((abs(A).sum(axis=1).A1/d).max())))/d
        if A.shape[0]<=196 or min(shape)<=3:
            self.factor=splu(A.tocsc()); return
        h,w=shape; hc,wc=(h+1)//2,(w+1)//2
        self.P=kron(transfer(h,hc),transfer(w,wc),format='csr'); self.P.eliminate_zeros()
        Ac=(self.P.T@A@self.P).tocsr(); Ac=(Ac+Ac.T)*.5
        self.child=Cycle(Ac,(hc,wc))
    def apply(self,b):
        if self.P is None:return self.factor.solve(b)
        x=self.smooth*b
        x=x+self.smooth*(b-self.A@x)
        x=x+self.P@self.child.apply(self.P.T@(b-self.A@x))
        # Same two Jacobi sweeps post-correction: symmetric linear operator.
        x=x+self.smooth*(b-self.A@x)
        x=x+self.smooth*(b-self.A@x)
        return x

class Cache:
    def __init__(self): self.cycle=None;self.signature=None;self.uses=0;self.rebuilds=0
    def get(self,eq,z,J,W):
        n=J.shape[1]; rows=eq.idx[:-1];
        # Accumulate each interior/edge row at its associated vertex; both
        # corner boundary rows contribute. Preserve spatial coefficient variation.
        signature=np.sqrt(np.bincount(rows,weights=np.asarray(J.power(2).sum(axis=1)).ravel()*W**2,minlength=n))
        drift=np.inf if self.signature is None else float(np.linalg.norm(signature-self.signature)/max(np.linalg.norm(self.signature),1e-300))
        start=time.monotonic(); rebuild=self.cycle is None or self.uses>=getattr(eq,'reuse_updates',4) or drift>getattr(eq,'reuse_drift',.15)
        if rebuild:
            S=csr_matrix((W,(rows,np.arange(len(rows)))),shape=(n,len(rows)))@J
            S=abs(S.tocsr()); S.setdiag(0);S.eliminate_zeros(); S=(S+S.T)*.5
            deg=np.asarray(S.sum(axis=1)).ravel(); scale=float(np.median(deg[deg>0]))
            if not np.isfinite(scale) or scale<=0:raise ValueError('Degenerate multigrid surrogate')
            # A positive constant-mode regularization of preconditioner only.
            mass=scale/max(eq.shape)**2
            A=diags(deg+mass)-S
            self.cycle=Cycle(A,eq.shape); self.signature=signature;self.uses=0;self.rebuilds+=1
        self.uses+=1; C=self.cycle
        eq.preconditioner_info=dict(rebuilt=bool(rebuild),rebuilds=self.rebuilds,uses=self.uses,coefficient_drift=None if not np.isfinite(drift) else drift,setup_seconds=time.monotonic()-start)
        return LinearOperator((n,n),matvec=C.apply,rmatvec=C.apply,dtype=np.float64),float(np.linalg.norm(J@np.full(n,1/np.sqrt(n))))

def get_preconditioner(eq,z,J,W):
    eq.preconditioner_name='DCT';eq.preconditioner_info={}
    if getattr(eq,'method','dct')!='multigrid':return dct(eq,z,J)
    if not hasattr(eq,'mg_cache'):eq.mg_cache=Cache()
    try:
        P,cn=eq.mg_cache.get(eq,z,J,W);eq.preconditioner_name='MG';return P,cn
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as e:
        eq.preconditioner_info={'fallback':str(e)};return dct(eq,z,J)
