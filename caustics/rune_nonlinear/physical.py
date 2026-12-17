"""SI units, rows=y/columns=x, bottom-up. Sampled feasibility, not fabrication certification.
Discrete curvature estimates the smooth intended surface, not PL triangle curvature.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, vstack
from scipy.optimize import minimize

class FeasibilityError(ValueError): pass

@dataclass(frozen=True)
class PhysicalProfile:
    width_m: float = .0635
    height_m: float = .0889
    x_offset_m: float = .003175
    y_offset_m: float = .004445
    detector_width_m: float = .06985
    detector_height_m: float = .09779
    distance_m: float = .30
    n_glass: float = 1.4585
    backing_mm: float = 2.
    max_thickness_mm: float = 6.
    max_relief_mm: float = 5.
    top_clearance_mm: float = 0.
    max_slope: float = .65
    max_curvature_per_m: float = 500.
    historical_curvature_per_m: float = 100000.
    min_area_ratio: float = .35
    length_tol_m: float = 1e-9
    def __post_init__(self):
        if not all(np.isfinite(list(asdict(self).values()))): raise ValueError('Nonfinite profile')
        if min(self.width_m,self.height_m,self.distance_m,self.max_slope,self.max_curvature_per_m,self.historical_curvature_per_m,self.backing_mm,self.max_relief_mm,self.min_area_ratio,self.length_tol_m)<=0 or self.n_glass<=1 or self.min_area_ratio>1 or self.top_clearance_mm<0 or self.backing_mm>=self.max_thickness_mm-self.top_clearance_mm: raise ValueError('Invalid profile')
        if min(self.x_offset_m,self.y_offset_m)<0 or self.x_offset_m+self.width_m>self.detector_width_m+self.length_tol_m or self.y_offset_m+self.height_m>self.detector_height_m+self.length_tol_m: raise ValueError('Aperture outside detector')
    @classmethod
    def from_legacy(cls,a,*,initialization=False,**overrides):
        kw=dict(width_m=a.source_width_m,height_m=a.source_height_m,x_offset_m=a.x_offset_m,y_offset_m=a.y_offset_m,detector_width_m=a.width_m,detector_height_m=a.height_m,distance_m=a.distance_m,n_glass=a.n_glass,backing_mm=a.backing_mm,max_thickness_mm=a.max_thickness_mm,max_relief_mm=a.max_relief_mm,max_slope=a.physical_slope_limit,historical_curvature_per_m=a.curvature_limit_per_m,top_clearance_mm=.25 if initialization else 0.)
        kw.update(overrides);return cls(**kw)

@dataclass(frozen=True)
class ProjectionConfig:
    nonlinear_passes: int = 4
    dual_iterations: int = 100
    max_active_rows: int = 100000
    max_backtracks: int = 12
    curvature_buffer_per_m: float = .05
    slope_buffer: float = 1e-5
    def __post_init__(self):
        if min(self.nonlinear_passes,self.dual_iterations,self.max_active_rows,self.max_backtracks)<1 or min(self.curvature_buffer_per_m,self.slope_buffer)<0: raise ValueError('Invalid projection configuration')

def _stencil(n,h,order):
    if n<4: raise ValueError('At least four samples per dimension required')
    if order==1:
        idx=np.clip(np.arange(n)-1,0,n-3)[:,None]+np.arange(3);w=np.tile([-.5,0,.5],(n,1));w[0]=[-1.5,2,-.5];w[-1]=[.5,-2,1.5]
    else:
        idx=np.clip(np.arange(n)-1,0,n-4)[:,None]+np.arange(4);w=np.zeros((n,4));w[1:-2,:3]=[1,-2,1];w[-2,1:]=[1,-2,1];w[0]=[2,-5,4,-1];w[-1]=[-1,4,-5,2]
    return idx,w/h**order

def _diff(v,idx,w,axis):
    a=np.moveaxis(v,axis,0);out=np.zeros_like(a)
    for k in range(w.shape[1]):out+=a[idx[:,k]]*w[:,k].reshape((-1,)+(1,)*(a.ndim-1))
    return np.moveaxis(out,0,axis)

def surface_invariants(du,dv,duu,duv,dvv):
    """Fundamental forms of a parametrized surface; signed upward normals."""
    cross=np.cross(du,dv);area=np.linalg.norm(cross,axis=-1);safe=np.maximum(area,1e-30);n=cross/safe[...,None]
    E=np.sum(du*du,axis=-1);F=np.sum(du*dv,axis=-1);G=np.sum(dv*dv,axis=-1)
    e=np.sum(n*duu,axis=-1);f=np.sum(n*duv,axis=-1);g=np.sum(n*dvv,axis=-1)
    det=np.maximum(area*area,1e-60);H=(G*e-2*F*f+E*g)/(2*det);K=(e*g-f*f)/det
    d=np.sqrt(np.maximum(H*H-K,0));k1=H+d;k2=H-d
    slope=np.linalg.norm(cross[...,:2],axis=-1)/np.maximum(cross[...,2],1e-30)
    return k1,k2,slope,cross[...,2],n[...,2]

def analytic_height_invariants(zx,zy,zxx,zxy,zyy):
    """For future continuous spline evaluator; derivatives in SI units."""
    zx,zy,zxx,zxy,zyy=np.broadcast_arrays(zx,zy,zxx,zxy,zyy);o=np.zeros_like(zx);i=np.ones_like(zx)
    return surface_invariants(np.stack((i,o,zx),-1),np.stack((o,i,zy),-1),np.stack((o,o,zxx),-1),np.stack((o,o,zxy),-1),np.stack((o,o,zyy),-1))

class MeshFeasibility:
    def __init__(self,rows,columns,profile=PhysicalProfile()):
        self.rows,self.columns=int(rows),int(columns);self.profile=profile
        self.dx=profile.width_m/(columns-1);self.dy=profile.height_m/(rows-1)
        self.x1=_stencil(columns,self.dx,1);self.x2=_stencil(columns,self.dx,2);self.y1=_stencil(rows,self.dy,1);self.y2=_stencil(rows,self.dy,2)
        x,y=np.meshgrid(np.linspace(profile.x_offset_m,profile.x_offset_m+profile.width_m,columns),np.linspace(profile.y_offset_m,profile.y_offset_m+profile.height_m,rows));self.xy=np.stack((x,y),-1)
        self.rim=np.zeros((rows,columns),bool);self.rim[[0,-1]]=True;self.rim[:,[0,-1]]=True
        self.free=np.ones((rows,columns,3),bool);self.free[self.rim,:2]=False
    def _array(self,v):
        v=np.asarray(v,dtype=np.float64)
        if v.shape not in ((self.rows*self.columns,3),(self.rows,self.columns,3)) or not np.isfinite(v).all():raise FeasibilityError('Invalid or nonfinite mesh')
        return v.reshape(self.rows,self.columns,3)
    def derivatives(self,v):
        v=self._array(v);x=_diff(v,*self.x1,1);y=_diff(v,*self.y1,0)
        return x,y,_diff(v,*self.x2,1),_diff(x,*self.y1,0),_diff(v,*self.y2,0)
    def fields(self,v):
        return surface_invariants(*self.derivatives(v))
    def evaluate(self,v,*,fields=False):
        a=self._array(v);p=self.profile;z=a[...,2];k1,k2,slope,orient,cos=self.fields(a);curv=np.maximum(abs(k1),abs(k2));reasons=[]
        def check(ok,name):
            if not ok: reasons.append(name)
        # Exact structured mesh triangulation (a,b,c), (c,b,d).
        aa,bb,cc,dd=a[:-1,:-1],a[:-1,1:],a[1:,:-1],a[1:,1:];crosses=(np.cross(bb-aa,cc-aa),np.cross(bb-cc,dd-cc));area_ratio=np.inf;facet_slope=0.;snell=np.inf;total=0.;min_rz=np.inf
        for c in crosses:
            area_ratio=min(area_ratio,float(c[...,2].min()/(self.dx*self.dy)));total+=float(c[...,2].sum())/2
            fs=np.linalg.norm(c[...,:2],axis=-1)/np.maximum(c[...,2],1e-30);facet_slope=max(facet_slope,float(fs.max()))
            c0=c[...,2]/np.maximum(np.linalg.norm(c,axis=-1),1e-30);s=1-p.n_glass**2*(1-c0*c0);snell=min(snell,float(s.min()));min_rz=min(min_rz,float((p.n_glass*(1-c0*c0)+np.sqrt(np.maximum(s,0))*c0).min()))
        # Also enforce historical axis slope/curvature guard, even on displaced XY.
        axis_slope=max(float((abs(d[...,2])/np.maximum(np.linalg.norm(d[...,:2],axis=-1),1e-30)).max()) for d in (np.diff(a,axis=0),np.diff(a,axis=1)))
        oldcurv=max(float(abs(np.diff(z,n=2,axis=0)).max()/self.dy**2),float(abs(np.diff(z,n=2,axis=1)).max()/self.dx**2))
        rimerr=float(abs(a[self.rim,:2]-self.xy[self.rim]).max());tol=p.length_tol_m
        check(z.min()>=p.backing_mm*1e-3-tol,'minimum backing');check(z.max()<p.distance_m,'detector plane');check(z.max()<=(p.max_thickness_mm-p.top_clearance_mm)*1e-3+tol,'maximum thickness/clearance');check(np.ptp(z)<=p.max_relief_mm*1e-3+tol,'maximum relief')
        check(rimerr<=tol,'fixed XY perimeter');check(np.all(a[...,:2]>=np.array([p.x_offset_m,p.y_offset_m])-tol) and np.all(a[...,:2]<=np.array([p.x_offset_m+p.width_m,p.y_offset_m+p.height_m])+tol),'aperture containment')
        check(area_ratio>=p.min_area_ratio-1e-12,'triangle area/inversion');check(abs(total-p.width_m*p.height_m)<=p.width_m*p.height_m*1e-7,'aperture area');check(orient.min()>0,'parametric orientation')
        check(snell>1e-12 and min_rz>1e-10 and np.min(1-p.n_glass**2*(1-cos*cos))>1e-12,'refraction/TIR');check(max(axis_slope,facet_slope,float(slope.max()))<=p.max_slope+1e-12,'total slope');check(oldcurv<=p.historical_curvature_per_m+1e-8,'historical curvature');check(np.isfinite(curv).all() and curv.max()<=p.max_curvature_per_m+1e-8,'principal curvature')
        m=dict(feasible=not reasons,violations=reasons,minimum_z_mm=float(z.min()*1e3),maximum_z_mm=float(z.max()*1e3),relief_mm=float(np.ptp(z)*1e3),min_triangle_area_ratio=area_ratio,max_axis_slope=axis_slope,max_facet_slope=facet_slope,max_sampled_slope=float(slope.max()),curvature_per_m=oldcurv,max_principal_curvature_per_m=float(curv.max()),min_principal_radius_mm=float(1000/curv.max()) if curv.max()>0 else None,curvature_percentiles_per_m=dict(zip(['50','95','99'],map(float,np.percentile(curv,[50,95,99])))),fraction_over_curvature=float(np.mean(curv>p.max_curvature_per_m+1e-8)),min_snell_k=snell,min_refracted_z=min_rz,max_perimeter_xy_error_m=rimerr)
        m.update(interior_max_principal_curvature_per_m=float(curv[1:-1,1:-1].max()),boundary_max_principal_curvature_per_m=float(curv[self.rim].max()),worst_curvature_row_column=list(map(int,np.unravel_index(np.argmax(curv),curv.shape))))
        return (m,{'k1':k1,'k2':k2,'slope':slope,'curvature':curv}) if fields else m
    def require(self,v):
        m=self.evaluate(v)
        if not m['feasible']:raise FeasibilityError(', '.join(m['violations']))
        return m
    def _local_rows(self, v, config, free):
        """Active sampled constraints, linearized in physical vertex micrometres.
        Eigenvalue envelope is nonsmooth at ties; use finite derivative and verify.
        """
        p=self.profile;D=self.derivatives(v);k1,k2,s,_,_=surface_invariants(*D);curv=np.maximum(abs(k1),abs(k2))
        selectors=[(curv>p.max_curvature_per_m,0,p.max_curvature_per_m-config.curvature_buffer_per_m),(s>p.max_slope,1,p.max_slope-config.slope_buffer)]
        active=sum(int(mask.sum()) for mask,_,_ in selectors)
        if active>config.max_active_rows:raise FeasibilityError('Local active-row budget exceeded')
        rows=[];cols=[];data=[];rhs=[];offset=0
        for mask,kind,limit in selectors:
            iy,ix=np.nonzero(mask);n=len(iy)
            if not n:continue
            vals=[d[iy,ix].copy() for d in D]
            def fun(args):
                a,b,s,_,_=surface_invariants(*args);return np.maximum(abs(a),abs(b)) if kind==0 else s
            base=fun(vals);grad=np.zeros((n,5,3))
            for j in range(5 if kind==0 else 2):
                for c in range(3):
                    h=1e-6*np.maximum(1.,abs(vals[j][:,c]));vals[j][:,c]+=h;plus=fun(vals);vals[j][:,c]-=2*h;minus=fun(vals);vals[j][:,c]+=h;grad[:,j,c]=(plus-minus)/(2*h)
            # Each derivative is a local linear stencil. Chain rule to vertices.
            def add(j,sy,sx,weight):
                flat=(sy*self.columns+sx)*3
                for c in range(3):
                    ids=flat+c;g=grad[:,j,c]*weight*1e-6;keep=(g!=0)&free.reshape(-1)[ids]
                    rows.append((np.arange(n)+offset)[keep]);cols.append(ids[keep]);data.append(g[keep])
            for j,st,axis in [(0,self.x1,1),(1,self.y1,0),(2,self.x2,1),(4,self.y2,0)]:
                ii,ww=st;pos=ix if axis==1 else iy
                for l in range(ww.shape[1]):add(j,iy if axis==1 else ii[pos,l],ii[pos,l] if axis==1 else ix,ww[pos,l])
            for a in range(3):
                for b in range(3):add(3,self.y1[0][iy,a],self.x1[0][ix,b],self.y1[1][iy,a]*self.x1[1][ix,b])
            rhs.extend(limit-base);offset+=n
        if not offset:return None,None
        A=coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(offset,v.size)).tocsr();A.eliminate_zeros()
        return A,np.asarray(rhs)
    def project(self,base,proposal_delta,*,config=ProjectionConfig(),free_mask=None):
        """Full-resolution vertex update. No objective evaluations or optical vetoes.
        For reduced control spaces use coefficient-space constraints, not this adapter.
        Returns accepted geometry and diagnostics. Local solve is approximate.
        """
        orig=np.asarray(base);b=self._array(base);d=self._array(proposal_delta).copy();self.require(b)
        if config.curvature_buffer_per_m>=self.profile.max_curvature_per_m or config.slope_buffer>=self.profile.max_slope:raise ValueError("Projection buffer exceeds physical limit")
        free=self.free.copy()
        if free_mask is not None:free &= np.broadcast_to(np.asarray(free_mask,bool),free.shape)
        d[~free]=0.;p=self.profile;raw=d.copy();candidate=b+d;log=[];lo=p.backing_mm*1e-3;hi=(p.max_thickness_mm-p.top_clearance_mm)*1e-3
        def finish(c,mode,alpha=None):
            m=self.require(c);ap=c-b;return c.reshape(orig.shape).copy(),dict(mode=mode,fraction=alpha,accepted=bool(np.any(ap!=0)),raw_proposal_rms_um=float(np.sqrt(np.mean(raw*raw))*1e6),applied_rms_um=float(np.sqrt(np.mean(ap*ap))*1e6),projection_error_rms_um=float(np.sqrt(np.mean((ap-raw)**2))*1e6),local_passes=log,geometry=m)
        if self.evaluate(candidate)['feasible']:return finish(candidate,'unchanged',1.)
        cuts=[];bounds=[]
        for it in range(config.nonlinear_passes):
            # Projection of simple thickness/aperture bounds, not optimizer shaping.
            c=candidate.copy();c[...,2]=np.clip(c[...,2],lo,hi);c[...,0]=np.clip(c[...,0],p.x_offset_m,p.x_offset_m+p.width_m);c[...,1]=np.clip(c[...,1],p.y_offset_m,p.y_offset_m+p.height_m);c[~free]=b[~free]
            if self.evaluate(c)['feasible']:return finish(c,'local_projection')
            try:A,rhs=self._local_rows(c,config,free)
            except FeasibilityError as exc:log.append({'reason':str(exc)});break
            if A is None:log.append({'reason':'Only nonlocal/unsupported active constraints remain'});break
            # Accumulate active tangent cuts in base-relative micrometre coordinates.
            # This avoids forgetting constraints corrected in an earlier nonlinear pass.
            cuts.append(A);bounds.append(rhs+A@((c-b).ravel()*1e6))
            if sum(x.shape[0] for x in cuts)>config.max_active_rows:
                log.append({'reason':'Cumulative active-row budget exceeded'});break
            target=raw.ravel()*1e6
            corr,meta=project_halfspaces(target,vstack(cuts,format='csr'),np.concatenate(bounds),iterations=config.dual_iterations)
            candidate=b+corr.reshape(c.shape)*1e-6;candidate[~free]=b[~free];log.append(meta)
            if self.evaluate(candidate)['feasible']:return finish(candidate,'local_projection')
        # Never silently accept an infeasible nonlinear geometry or alter the loss.
        for i in range(1,config.max_backtracks+1):
            alpha=2.**(-i);c=b+alpha*raw
            if self.evaluate(c)['feasible']:return finish(c,'global_fallback',alpha)
        return finish(b,'no_feasible_nonzero_update',0.)

def project_halfspaces(target,A,rhs,*,iterations=100):
    """Approximate Euclidean projection min ||x-target||² s.t. A x <= rhs.
    Sparse nonnegative dual; caller MUST verify nonlinear feasibility separately.
    Works in any coefficient space with supplied Jacobian, not limited to meshes.
    """
    A=csr_matrix(A,dtype=float);rhs=np.asarray(rhs,float);target=np.asarray(target,float)
    norm=np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel());valid=norm>1e-20
    if np.any((~valid)&(rhs<0)):return np.zeros_like(target),{'reason':'Degenerate active constraint','rows':int(A.shape[0]),'dual_success':False}
    A=A[valid].multiply(1/norm[valid,None]).tocsr();rhs=rhs[valid]/norm[valid]
    if not len(rhs):return target.copy(),{'rows':0,'dual_success':True}
    b=A@target-rhs
    def obj(lam):
        x=A.T@lam;return .5*np.dot(x,x)-np.dot(lam,b),A@x-b
    res=minimize(obj,np.zeros(len(rhs)),jac=True,bounds=[(0,None)]*len(rhs),method='L-BFGS-B',options={'maxiter':iterations,'ftol':1e-13,'gtol':1e-9,'maxcor':8})
    x=target-A.T@res.x
    return x,{'rows':int(len(rhs)),'dual_success':bool(res.success),'dual_iterations':int(res.nit),'max_linear_violation_um':float(max(0.,np.max(A@x-rhs)))}

def scale_initial_height(vertices,checker,*,max_backtracks=24):
    """Preserve XY and relief shape, reduce only relief if physically necessary."""
    v=checker._array(vertices);checker.profile # explicit initial profile from caller
    for i in range(max_backtracks+1):
        c=v.copy();c[...,2]=v[...,2].min()+2.**(-i)*(v[...,2]-v[...,2].min());m=checker.evaluate(c)
        if m['feasible']:return c.reshape(np.asarray(vertices).shape),{'relief_scale':2.**(-i),'geometry':m}
    raise FeasibilityError('Initialization cannot satisfy new constraints by relief scaling; do not silently substitute surface')

class ContinuousHeightFeasibility:
    """Sample an analytic height field on a fixed rectangular aperture.
    `evaluate_fn(x,y)` returns z,zx,zy,zxx,zxy,zyy, all SI. Includes boundary.
    This is a sampled guard; convergence across densities is required, not a
    bound over the entire continuous domain. No remeshing or fitting is done.
    """
    def __init__(self,rows,columns,profile=PhysicalProfile()):
        if min(rows,columns)<4:raise ValueError('Need >=4 samples per axis')
        self.rows,self.columns=rows,columns;self.profile=profile
        self.x,self.y=np.meshgrid(np.linspace(profile.x_offset_m,profile.x_offset_m+profile.width_m,columns),np.linspace(profile.y_offset_m,profile.y_offset_m+profile.height_m,rows))
    def evaluate(self,evaluate_fn):
        p=self.profile;vals=evaluate_fn(self.x,self.y)
        if len(vals)!=6:raise FeasibilityError('Expected six height/derivative arrays')
        z,zx,zy,zxx,zxy,zyy=[np.broadcast_to(np.asarray(v,float),self.x.shape) for v in vals]
        if not all(np.isfinite(v).all() for v in (z,zx,zy,zxx,zxy,zyy)):raise FeasibilityError('Nonfinite continuous height field')
        k1,k2,slope,_,cos=analytic_height_invariants(zx,zy,zxx,zxy,zyy);curv=np.maximum(abs(k1),abs(k2));snell=1-p.n_glass**2*(1-cos*cos);rz=p.n_glass*(1-cos*cos)+np.sqrt(np.maximum(snell,0))*cos;reasons=[]
        def ck(ok,n):
            if not ok:reasons.append(n)
        ck(z.min()>=p.backing_mm*1e-3-p.length_tol_m,'minimum backing');ck(z.max()<p.distance_m,'detector plane');ck(z.max()<=(p.max_thickness_mm-p.top_clearance_mm)*1e-3+p.length_tol_m,'maximum thickness/clearance');ck(np.ptp(z)<=p.max_relief_mm*1e-3+p.length_tol_m,'maximum relief');ck(slope.max()<=p.max_slope+1e-12,'total slope');ck(np.isfinite(curv).all() and curv.max()<=p.max_curvature_per_m+1e-8,'principal curvature');ck(snell.min()>1e-12 and rz.min()>1e-10,'refraction/TIR')
        return dict(feasible=not reasons,violations=reasons,rows=self.rows,columns=self.columns,minimum_z_mm=float(z.min()*1e3),maximum_z_mm=float(z.max()*1e3),relief_mm=float(np.ptp(z)*1e3),max_sampled_slope=float(slope.max()),max_principal_curvature_per_m=float(curv.max()),min_principal_radius_mm=float(1000/curv.max()) if curv.max()>0 else None,min_snell_k=float(snell.min()),min_refracted_z=float(rz.min()),worst_curvature_row_column=list(map(int,np.unravel_index(np.argmax(curv),curv.shape))))
    def require(self,evaluate_fn):
        m=self.evaluate(evaluate_fn)
        if not m['feasible']:raise FeasibilityError(', '.join(m['violations']))
        return m

def project_parameter_update(base,delta,*,evaluate,linearize,config=ProjectionConfig()):
    """Shared coefficient-space projection driver, independent of optical objective.
    evaluate(theta) -> {'feasible': bool, ...}; linearize(theta) -> (A,rhs)
    constrains a local PARAMETER change u via A@u<=rhs. Both must operate in
    the caller's actual allowable basis and units. No physical vertex clipping.
    No specific spline Jacobian implemented here. Full nonlinear verify required.
    """
    b=np.asarray(base,float);d=np.asarray(delta,float)
    if b.shape!=d.shape or not np.isfinite(b).all() or not np.isfinite(d).all():raise ValueError('Invalid parameter proposal')
    if not evaluate(b)['feasible']:raise FeasibilityError('Infeasible parameter start')
    log=[];cuts=[];bounds=[];x=b+d
    def done(x,mode,fraction):
        m=evaluate(x)
        if not m['feasible']:raise FeasibilityError('Internal projection verification failed')
        return x.copy(),dict(mode=mode,fraction=fraction,accepted=bool(np.any(x!=b)),geometry=m,local_passes=log,projection_error_norm=float(np.linalg.norm((x-b-d).ravel())))
    if evaluate(x)['feasible']:return done(x,'unchanged',1.)
    for _ in range(config.nonlinear_passes):
        A,rhs=linearize(x)
        if A is None:break
        A=csr_matrix(A,dtype=float);rhs=np.asarray(rhs,float)
        if A.shape!=(len(rhs),b.size) or not np.isfinite(A.data).all() or not np.isfinite(rhs).all():raise ValueError('Invalid active constraint linearization')
        if not A.shape[0]:break
        cuts.append(A);bounds.append(rhs+A@(x-b).ravel())
        if sum(a.shape[0] for a in cuts)>config.max_active_rows:break
        u,m=project_halfspaces(d.ravel(),vstack(cuts,format='csr'),np.concatenate(bounds),iterations=config.dual_iterations);x=b+u.reshape(b.shape);log.append(m)
        if evaluate(x)['feasible']:return done(x,'local_projection',None)
    for i in range(1,config.max_backtracks+1):
        f=2.**(-i);x=b+f*d
        if evaluate(x)['feasible']:return done(x,'global_fallback',f)
    return done(b,'no_feasible_nonzero_update',0.)
