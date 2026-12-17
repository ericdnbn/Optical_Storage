import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
from .physical import _stencil
def uv_grid(rows,cols):
    x,y=np.meshgrid(np.linspace(0,1,cols),np.linspace(0,1,rows));return np.stack((x,y),-1)

class Conservation:
    """Strong-form local nonlinear Snell conservation, with a direct Hessian
    stencil (not a differentiated rendered image or a composed checkerboard
    first-derivative stencil). Boundary edge equations and a corner gauge.
    """
    def __init__(self,target,p,shape,floor=.05):
        from scipy.sparse import csr_matrix,kron,eye
        self.p=p;self.shape=shape;self.uv=uv_grid(*shape);self.dy=p.height_m/(shape[0]-1);self.dx=p.width_m/(shape[1]-1)
        density=gaussian_filter(target/target.mean(),1.,mode='nearest');density=np.maximum(density,floor);self.density=density/density.mean();self.ratio=p.width_m*p.height_m/(p.detector_width_m*p.detector_height_m);self.gauge=None
        def D(n,h,o):
            ix,w=_stencil(n,h,o);return csr_matrix((w.ravel(),(np.repeat(np.arange(n),ix.shape[1]),ix.ravel())),shape=(n,n))
        h,w=shape;Ix=eye(w,format='csr');Iy=eye(h,format='csr');dx=D(w,self.dx,1);dy=D(h,self.dy,1)
        self.D=[eye(h*w,format='csr'),kron(Iy,dx,format='csr'),kron(dy,Ix,format='csr'),kron(Iy,D(w,self.dx,2),format='csr'),kron(dy,dx,format='csr'),kron(D(h,self.dy,2),Ix,format='csr')]
        self.X=p.x_offset_m+self.uv[...,0]*p.width_m;self.Y=p.y_offset_m+self.uv[...,1]*p.height_m
        ids=np.arange(h*w).reshape(h,w);self.idx=np.r_[ids[1:-1,1:-1].ravel(),ids[:,0],ids[:,-1],ids[0,:],ids[-1,:],ids[h//2,w//2]]
        # Square preconditioner: one equation per node plus a gauge replacing
        # one corner. The actual least squares system retains ALL edge equations.
        sq=np.full(h*w,-1,int)
        for i,ix in enumerate(self.idx[:-1]):sq[ix]=i
        sq[0]=len(self.idx)-1;self.pre_rows=sq;self.center=(h//2,w//2)
    def derivatives(self,z):return [(m@z.ravel()).reshape(self.shape) for m in self.D]
    def local(self,vs,fraction):
        p=self.p;z,gx,gy,xx,xy,yy=vs;c=1/np.sqrt(1+gx*gx+gy*gy);k2=1-p.n_glass**2*(1-c*c)
        if np.any(k2<=0):raise ValueError('TIR in PDE domain')
        k=np.sqrt(k2);h=k-p.n_glass*c;rz=p.n_glass+h*c;sl=-h*c/rz;dhdc=p.n_glass**2*c/k-p.n_glass;dsdc=-p.n_glass*(dhdc*c+h)/rz**2;dsx=-dsdc*gx*c**3;dsy=-dsdc*gy*c**3;L=p.distance_m-z
        fx=self.X+L*sl*gx;fy=self.Y+L*sl*gy
        # dF/dx = I - sl*g*g^T + (L-z)*(sl I + g grad(sl)^T) Hess(z)
        A=sl+gx*dsx;B=gx*dsy;C=gy*dsx;D=sl+gy*dsy
        jxx=1-sl*gx*gx+L*(A*xx+B*xy);jxy=-sl*gx*gy+L*(A*xy+B*yy);jyx=-sl*gy*gx+L*(C*xx+D*xy);jyy=1-sl*gy*gy+L*(C*xy+D*yy);det=jxx*jyy-jxy*jyx
        h,w=self.density.shape;density=(1-fraction)+fraction*map_coordinates(self.density,[fy*h/p.detector_height_m-.5,fx*w/p.detector_width_m-.5],order=1,mode='nearest',prefilter=False)
        interior=self.ratio*det*density-1.;edge=10.
        R=np.r_[interior[1:-1,1:-1].ravel(),edge*fx[:,0]/p.detector_width_m,edge*(fx[:,-1]/p.detector_width_m-1),edge*fy[0,:]/p.detector_height_m,edge*(fy[-1,:]/p.detector_height_m-1),(z[self.center]-self.gauge)/1e-3]
        return R,fx,fy,det
    def residual(self,z,fraction):
        p=self.p;R,fx,fy,det=self.local(self.derivatives(z),fraction);xy=np.stack((fx,fy),-1);bx=np.r_[fx[:,0],fx[:,-1]-p.detector_width_m];by=np.r_[fy[0,:],fy[-1,:]-p.detector_height_m]
        dx=np.diff(xy,axis=1)/self.dx;dy=np.diff(xy,axis=0)/self.dy;minj=min(float((a[...,0]*b[...,1]-a[...,1]*b[...,0]).min()) for a in (dx[:-1],dx[1:]) for b in (dy[:,:-1],dy[:,1:]))
        return R,dict(rms=float(np.sqrt(np.mean(R*R))),interior_rms=float(np.sqrt(np.mean(R[:(self.shape[0]-2)*(self.shape[1]-2)]**2))),min_map_jacobian=minj,max_boundary_error_m=float(max(abs(bx).max(),abs(by).max())),min_det_central=float(det.min()))
    def jacobian(self,z,fraction):
        # Local six-variable finite derivative, chained through known linear
        # sparse stencils. Unknown in micrometres. Not a rendered flux Jacobian.
        vs=self.derivatives(z);J=None
        for i,(d,floor) in enumerate(zip(self.D,[1e-7,1e-6,1e-6,1e-4,1e-4,1e-4])):
            x=vs[i];h=floor*np.maximum(1.,abs(x));vs[i]=x+h;plus=self.local(vs,fraction)[0];vs[i]=x-h;minus=self.local(vs,fraction)[0];vs[i]=x
            m=d[self.idx].multiply(((plus-minus)/(2*h.ravel()[self.idx])*1e-6)[:,None]).tocsr();J=m if J is None else J+m
        J.eliminate_zeros();return J
class FreeConservation(Conservation):
    """Keep all optical rows, including both edge conditions at each corner.
    Original code appends one gauge row; remove exactly that row, not any
    physical equation. The original local evaluator still needs a gauge value.
    """
    def residual(self, z, fraction):
        self.gauge = float(z[self.center])
        R, s = super().residual(z, fraction)
        R = R[:-1]
        s['rms'] = float(np.sqrt(np.mean(R*R)))
        if not np.isfinite(R).all() or not all(np.isfinite(x) for x in s.values()):
            raise FloatingPointError('Nonfinite conservation residual')
        return R, s
    def jacobian(self, z, fraction):
        self.gauge = float(z[self.center])
        return super().jacobian(z, fraction)[:-1].tocsr()

def bounds(p):
    return p.backing_mm*1e-3, min((p.max_thickness_mm-p.top_clearance_mm)*1e-3,
                                np.nextafter(p.distance_m, 0.))

def heights(v, p, center=None):
    lo, hi = bounds(p); z = v[:,2]
    out = dict(minimum_height_mm=float(z.min()*1000), maximum_height_mm=float(z.max()*1000),
               mean_height_mm=float(z.mean()*1000), relief_mm=float(np.ptp(z)*1000),
               downward_headroom_um=float((z.min()-lo)*1e6), upward_headroom_um=float((hi-z.max())*1e6))
    if center is not None: out['center_height_mm'] = float(z[center]*1000)
    return out

def candidate(v,d,alpha,p):
    """Project only the global translation into the allowable height interval.
    No pointwise clipping (would distort slopes/curvature). If relief itself
    cannot fit, the physical checker rejects the candidate and alpha is reduced.
    """
    w=v.copy(); w[:,2]+=alpha*d*1e-6
    z=w[:,2]; lo,hi=bounds(p); lower=lo-z.min(); upper=hi-z.max()
    shift=float(np.clip(0.,lower,upper)) if lower<=upper else 0.
    w[:,2]+=shift
    return w,shift*1e6

def converged(s,p):
    return (s['rms']<=1e-4 and s['interior_rms']<=1e-4
            and s['max_boundary_error_m']<=max(p.detector_width_m,p.detector_height_m)*1e-4
            and min(s['min_map_jacobian'],s['min_det_central'])>0)
