"""Continuous, per-face, semi-discrete quadratic optimal transport.

Rune Studio's independently implemented Laguerre/power-diagram solver.
Mathematical formulation: Sun, Deng & Zhang, ACM TOG 2025, Sec. 3.4;
not derived from their implementation. No pixel-center transport, Sinkhorn,
face pooling, or k-neighbor approximation.

Each site i represents ONE projected face centroid and has prescribed incident
flux m[i]. For weights w, its cell is the *continuous* polygon
  Omega[i] = [0,1]^2 intersect {x: ||x-c[i]||^2-w[i] <= ||x-c[j]||^2-w[j]}
for ALL j. Target intensity is piecewise constant inside its raster pixels.
Cell mass, first moments, and quadratic cost are integrated analytically over
power-cell / target-pixel polygon intersections (Green's theorem).

An initial 16-neighbor clip speeds things up; the subsequent cKDTree radius
query is a **guaranteed superset of every possible remaining cutter**. Thus the
result is equivalent to clipping against every site, not a neighbor shortlist.
The certificate bound uses the global maximum weight and the max squared
radius from the subject site to its current clipped polygon.

This is an exact geometric algorithm up to float arithmetic. Its CPU runtime
at >=100k sites may be substantial; record convergence, never hide failures.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from numba import njit


@njit(cache=True)
def clip(poly, nx, ny, bound):
    """Convex polygon intersect nx*x+ny*y<=bound (preserves CCW winding)."""
    n=len(poly)
    if n<3:
        return np.empty((0,2),np.float64)
    result=np.empty((n+1,2),np.float64)
    count=0
    for k in range(n):
        a=poly[k-1]; b=poly[k]
        fa=nx*a[0]+ny*a[1]-bound
        fb=nx*b[0]+ny*b[1]-bound
        inside_a=fa<=1e-14;inside_b=fb<=1e-14
        if inside_a!=inside_b:
            d=fa-fb
            if abs(d)>1e-30:
                alpha=fa/d
                result[count,0]=a[0]+alpha*(b[0]-a[0])
                result[count,1]=a[1]+alpha*(b[1]-a[1])
                count+=1
        if inside_b:
            result[count,0]=b[0];result[count,1]=b[1];count+=1
    if count<3:
        return np.empty((0,2),np.float64)
    return result[:count].copy()


@njit(cache=True)
def intersect_power(poly, ci, cj, wi, wj):
    nx=2*(cj[0]-ci[0]);ny=2*(cj[1]-ci[1])
    limit=cj[0]**2+cj[1]**2-ci[0]**2-ci[1]**2+wi-wj
    return clip(poly,nx,ny,limit)


@njit(cache=True)
def polygon_moments(poly):
    """Integrals of [1, x, y, x²+y²] over a CCW polygon."""
    a=mx=my=m2=0.0
    n=len(poly)
    if n<3:
        return a,mx,my,m2
    for k in range(n):
        x,y=poly[k];u,v=poly[(k+1)%n]
        cross=x*v-u*y
        a+=cross
        mx+=(x+u)*cross
        my+=(y+v)*cross
        m2+=(x*x+x*u+u*u+y*y+y*v+v*v)*cross
    return .5*abs(a),mx/6,my/6,m2/12


@njit(cache=True)
def raster_moments(poly, normalized_image):
    """Integrate piecewise-constant positive target over a power cell."""
    rows,cols=normalized_image.shape
    mass=sx=sy=sr2=0.0
    if len(poly)<3:return mass,sx,sy,sr2
    xmin=min(poly[:,0]);xmax=max(poly[:,0])
    ymin=min(poly[:,1]);ymax=max(poly[:,1])
    j0=max(0,int(np.floor(xmin*cols)));j1=min(cols,int(np.ceil(xmax*cols)))
    i0=max(0,int(np.floor(ymin*rows)));i1=min(rows,int(np.ceil(ymax*rows)))
    scale=cols*rows
    for iy in range(i0,i1):
        for ix in range(j0,j1):
            clipped=clip(poly,-1,0,-ix/cols)
            clipped=clip(clipped,1,0,(ix+1)/cols)
            clipped=clip(clipped,0,-1,-iy/rows)
            clipped=clip(clipped,0,1,(iy+1)/rows)
            aa,x,y,r2=polygon_moments(clipped)
            q=normalized_image[iy,ix]*scale
            mass+=q*aa;sx+=q*x;sy+=q*y;sr2+=q*r2
    return mass,sx,sy,sr2


@dataclass
class PowerOTSolution:
    weights: np.ndarray
    masses: np.ndarray
    centroids: np.ndarray
    mass_l1: float
    mass_max: float
    dual_value: float
    iterations: int
    evaluations: int
    converged: bool
    reason: str
    mass_sum: float


class ContinuousPowerTransport:
    def __init__(self, centers, face_flux, target, *, initial_neighbors=16):
        pts=np.asarray(centers,dtype=np.float64)
        cap=np.asarray(face_flux,dtype=np.float64)
        img=np.asarray(target,dtype=np.float64)
        if pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<2:
            raise ValueError('Require >=2 individual face sites [n,2]')
        if img.ndim!=2 or min(img.shape)<2 or not np.isfinite(img).all() or (img<=0).any():
            raise ValueError('Target must be finite positive 2D array, bottom-up')
        if not np.isfinite(pts).all() or not np.isfinite(cap).all() or np.any(cap<=0):
            raise ValueError('Invalid site positions/face flux')
        if initial_neighbors<1:raise ValueError('initial_neighbors must be positive')
        if len(np.unique(pts,axis=0))!=len(pts):
            raise ValueError('Coincident projected face centers: power cells are not identifiable')
        self.points=pts
        self.cap=cap/cap.sum()
        self.target=np.ascontiguousarray(img/img.sum(),dtype=np.float64)
        self.tree=cKDTree(pts)
        self.near=self.tree.query(pts,k=min(initial_neighbors+1,len(pts)),workers=1)[1]
        self.domain=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]],dtype=np.float64)
        self.calls=0

    def cell(self, i, w):
        p=self.domain.copy(); ci=self.points[i]
        for j in np.atleast_1d(self.near[i]):
            if int(j)==i:continue
            p=intersect_power(p,ci,self.points[j],w[i],w[j])
            if len(p)<3:return p
        # Exact candidate certificate. If d(ci,cj) exceeds this bound, no x
        # in p can have power_j(x)<power_i(x), regardless of where in p x lies.
        radius=np.sqrt(np.max(np.sum((p-ci)**2,axis=1)))
        R=radius+np.sqrt(max(0.,radius**2-w[i]+np.max(w)))+1e-10
        candidates=self.tree.query_ball_point(ci,R)
        # Clipping each candidate against the SAME original p cannot remove
        # a valid point; ordering does not affect the final intersection.
        near=set(np.atleast_1d(self.near[i]).tolist())
        for j in candidates:
            if j==i or j in near:continue
            p=intersect_power(p,ci,self.points[j],w[i],w[j])
            if len(p)<3:break
        return p

    def evaluate(self, weights, *, centroids=False):
        w=np.asarray(weights,dtype=np.float64)
        if w.shape!=(len(self.cap),) or not np.isfinite(w).all():
            raise ValueError('Invalid power weights')
        w=w-w.mean()  # gauge: H(w) is invariant to a common constant
        masses=np.zeros(len(w));sx=np.zeros(len(w));sy=np.zeros(len(w))
        dual=0.
        for i in range(len(w)):
            p=self.cell(i,w)
            if len(p)<3:continue
            mi,xi,yi,qi=raster_moments(p,self.target)
            masses[i]=mi;sx[i]=xi;sy[i]=yi
            c=self.points[i]
            # H_i = -integral (|x-c_i|² - w_i) rho dx - m_i*w_i
            dual-=(qi-2*c[0]*xi-2*c[1]*yi+(c@c-w[i])*mi)
        dual-=float(np.dot(self.cap,w))
        self.calls+=1
        if centroids:
            mapped=self.points.copy()
            good=masses>1e-17
            mapped[good,0]=sx[good]/masses[good]
            mapped[good,1]=sy[good]/masses[good]
            return dual,masses-self.cap,masses,mapped
        return dual,masses-self.cap

    def solve(self, *, maxiter=100, l1_tolerance=.02, initial_weights=None):
        if maxiter<1 or not 0<l1_tolerance<1:raise ValueError('Invalid optimizer settings')
        x=np.zeros(len(self.cap)) if initial_weights is None else np.asarray(initial_weights,dtype=np.float64).copy()
        self.calls=0
        result=minimize(self.evaluate,x,method='L-BFGS-B',jac=True,
                        options={'maxiter':maxiter,'ftol':1e-13,'gtol':1e-10,'maxls':25,'maxcor':15})
        H,grad,masses,centers=self.evaluate(result.x,centroids=True)
        l1=float(np.abs(grad).sum()); linf=float(np.max(np.abs(grad)))
        valid=np.isfinite(H) and abs(masses.sum()-1)<2e-7
        passed=bool(valid and l1<=l1_tolerance and np.min(masses)>0)
        return PowerOTSolution(result.x-result.x.mean(),masses,centers,l1,linf,float(H),
                               int(result.nit),self.calls,passed,str(result.message),float(masses.sum()))
