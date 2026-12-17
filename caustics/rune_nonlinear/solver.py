import numpy as np
import time,json,uuid
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix,eye,kron,vstack,diags
from scipy.sparse.linalg import LinearOperator
from . import conservation as old
from . import spectral as base
from . import numerics as v7
from .multigrid import get_preconditioner
BACKTRACKS=18
CORNER_FRACTION=.25
PRED_SIGMA=2.
def say(msg):
    print(msg, flush=True)

def cubic_edge(n, spacing):
    """One-sided first derivative of the SAME four-point cubic as edge D2.
    Interior centered D1 and D2 unchanged. This changes boundary ray samples
    and mixed derivatives; it is NOT merely an alternative validity test.
    """
    if n < 4:
        raise ValueError('Need >=4 samples per axis')
    D = diags([-np.ones(n-1), np.ones(n-1)], [-1,1], shape=(n,n), format='lil') / (2*spacing)
    D[0,:] = 0.; D[-1,:] = 0.
    D[0,0:4] = np.array([-11,18,-9,2])/(6*spacing)
    D[-1,-4:] = np.array([-2,9,-18,11])/(6*spacing)
    return D.tocsr()

def equation(target, p, shape, stencil='original'):
    eq = old.FreeConservation(target,p,shape)
    if stencil == 'matched-cubic':
        h,w = shape
        dx,dy = cubic_edge(w,eq.dx),cubic_edge(h,eq.dy)
        eq.D[1] = kron(eye(h,format='csr'),dx,format='csr')
        eq.D[2] = kron(dy,eye(w,format='csr'),format='csr')
        eq.D[4] = kron(dy,dx,format='csr')
    elif stencil != 'original':
        raise ValueError('Unknown stencil')
    return eq

def optical_stats(eq,v,f):
    return v7.stats(eq,v,f)

def corner_data(eq,z):
    """Analytic Snell determinant and exact sparse chain-rule gradients at all
    four corner nodes, with unknowns expressed in micrometres. Derivative of
    the six local variables uses symmetric finite differences, just as J does.
    No independent detector-map variables are introduced.
    """
    h,w = eq.shape
    ids = np.array([0,w-1,(h-1)*w,h*w-1])
    st = [D[ids].tocsr() for D in eq.D]
    vals = [D@z.ravel() for D in st]
    def fn(a):
        zz,gx,gy,xx,xy,yy = a; n=eq.p.n_glass
        c = 1/np.sqrt(1+gx*gx+gy*gy)
        k2 = 1-n*n*(1-c*c)
        if np.any(k2 <= 0): raise ValueError('TIR at corner')
        k=np.sqrt(k2); hh=k-n*c; rz=n+hh*c
        sl=-hh*c/rz; dh=n*n*c/k-n; ds=-n*(dh*c+hh)/rz**2
        dsx=-ds*gx*c**3; dsy=-ds*gy*c**3; L=eq.p.distance_m-zz
        A=sl+gx*dsx; B=gx*dsy; C=gy*dsx; D=sl+gy*dsy
        return (1-sl*gx*gx+L*(A*xx+B*xy))*(1-sl*gy*gy+L*(C*xy+D*yy))-(-sl*gx*gy+L*(A*xy+B*yy))*(-sl*gx*gy+L*(C*xx+D*xy))
    det=fn(vals); grad=None
    for j,(M,eps) in enumerate(zip(st,[1e-7,1e-6,1e-6,1e-4,1e-4,1e-4])):
        x=vals[j]; d=eps*np.maximum(1.,abs(x)); vals[j]=x+d; a=fn(vals); vals[j]=x-d; b=fn(vals); vals[j]=x
        A=M.multiply(((a-b)/(2*d)*1e-6)[:,None]).tocsr()
        grad=A if grad is None else grad+A
    grad.eliminate_zeros()
    return det,grad

def adjacent_corners(eq,v,f):
    _,m=v7.fields(eq,v,f); a=m['discrete_cell_det']
    return a[[0,0,-1,-1],[0,-1,0,-1]]

def active_corners(eq,v,f,d):
    det,G=corner_data(eq,v[:,2].reshape(eq.shape)); delta=G@d
    # Fraction-to-boundary is a predictor for linearized constraint activity,
    # NOT an imposed lower determinant threshold on actual candidate surfaces.
    active=np.flatnonzero(det+delta < .5*det)
    return det,G,delta,active

def projected_operator(eq,z,R,J,W,G,rhs):
    """Solve weighted linearized conservation in an affine corner-tangent
    subspace G*d=rhs. Nullspace projection is on physical height directions,
    not on rays; exact adjoint. No optical residual row removed. Coarse
    deflation and spectral/boundary preconditioning operate in this subspace.
    """
    n=J.shape[1]; norms=np.sqrt(np.asarray(G.power(2).sum(axis=1)).ravel())
    if np.any(norms<=0) or not np.isfinite(norms).all(): raise ValueError('Degenerate corner gradient')
    H=G.multiply((1/norms)[:,None]).tocsr(); gram=(H@H.T).toarray()
    if np.linalg.matrix_rank(gram)!=len(rhs): raise ValueError('Dependent corner constraints')
    inv=np.linalg.inv(gram)
    def proj(x): return x-H.T@(inv@(H@x))
    part=H.T@(inv@(rhs/norms))
    P,cn=get_preconditioner(eq,z,J,W)
    U=base.boundary_basis(eq); U=proj(U)
    p=eq.p
    cap=1/((p.n_glass-1)*(p.distance_m-float(z.mean()))*1e-6*min(4*np.sin(np.pi/(2*eq.shape[0]))**2/eq.dy**2,4*np.sin(np.pi/(2*eq.shape[1]))**2/eq.dx**2))
    L=(J@U)*W[:,None]; _,s,Vh=np.linalg.svd(L,full_matrices=False); del L
    Q=(U@Vh.T)/np.maximum(s,1/cap)[None,:]; k=Q.shape[1]
    B=v7.coarse_basis(eq)
    # H has at most four very local rows. Preserve sparsity in correction.
    B=(B-H.T@csr_matrix(inv)@(H@B)).tocsr(); B.eliminate_zeros()
    A=(J@B).multiply(W[:,None]).tocsr(); gram2=(A.T@A).toarray()
    ev,V=np.linalg.eigh((gram2+gram2.T)*.5); good=ev>cap**-2
    C=V[:,good]/np.sqrt(ev[good])[None,:]
    def coeff(y):return C@(C.T@(A.T@y))
    def project(y):return y-A@coeff(y)
    def p0(t):return proj(P.matvec(t[:n]))+Q@t[n:]
    def adj(t):return np.r_[P.rmatvec(proj(t)),Q.T@t]
    d0=part+B@coeff(-W*(R+J@part))
    def lift(t):
        u=p0(t);return u-B@coeff(W*(J@u))
    K=LinearOperator((J.shape[0],n+k),matvec=lambda t:project(W*(J@p0(t))),rmatvec=lambda t:adj(J.T@(W*project(t))),dtype=np.float64)
    return K,lift,d0,dict(method='corner_constrained_'+getattr(eq,'preconditioner_name','DCT'),preconditioner=dict(eq.preconditioner_info),active_count=len(rhs),corner_linear_rhs=rhs.tolist(),deflated_rank=int(good.sum()),constant_column_norm=cn)

def line_search(v,d,eq,check,f,s):
    records=[]
    for k in range(BACKTRACKS):
        alpha=2.**(-k); w,shift=old.candidate(v,d,alpha,eq.p)
        r=dict(alpha=alpha,uniform_feasibility_shift_um=shift)
        # Cheap numerical checks first. A candidate still must pass the FULL
        # physical checker before it can be accepted; rejected candidates do
        # not need expensive curvature/triangle diagnostics.
        try:
            _,q=optical_stats(eq,w,f);r.update(q)
            if not v7.valid(q):r['reason']='nonpositive_mapping'
            elif not q['weighted_rms']<s['weighted_rms']:r['reason']='no_merit_decrease'
            elif np.array_equal(w,v):r['reason']='unchanged_float64'
            else:
                geo=check.evaluate(w)
                if not geo['feasible']:r.update(reason='physical',violations=geo['violations'])
                else:
                    r.update(reason='accepted',applied_rms_um=float(np.sqrt(np.mean(((w[:,2]-v[:,2])*1e6)**2))))
                    records.append(r);return w,q,records
        except (ValueError,FloatingPointError) as ex:r.update(reason='invalid_numerics',error=str(ex))
        records.append(r)
    return None,None,records

def fmt_um(x):
    a=abs(x)
    for factor,unit in [(1000.,'mm'),(1.,'um'),(.001,'nm'),(.000001,'pm')]:
        if a>=factor or unit=='pm':return f'{x/factor:.4g} {unit}'

class Events:
    def __init__(self,out,quiet=False):
        self.path=out/'events.jsonl';self.quiet=quiet;self.session=uuid.uuid4().hex;self.start=time.monotonic()
    def __call__(self,event,**kw):
        item=dict(event=event,session=self.session,elapsed_seconds=time.monotonic()-self.start,**kw)
        with self.path.open('a',encoding='utf8') as f:f.write(json.dumps(item,allow_nan=False)+'\n');f.flush()
        if self.quiet:return
        if event=='trial_started':say(f"\n=== TRIAL {kw['trial']} START | requested {100*kw['requested']:.3f}% | increment {100*kw['increment']:.3f} pp | Newton budget {kw['budget']} ===")
        elif event=='predictor':say(f"Predictor: {kw['kind']} | alpha {kw.get('alpha',0):.4g} | numerical RMS {kw['before']:.6g} -> {kw['after']:.6g}")
        elif event=='newton_started':say(f"  Newton {kw['update']:03d}/{kw['budget']:03d} starting | interior RMS {100*kw['stats']['interior_rms']:.4f}%")
        elif event=='linear_attempt_started':say(f"    Linear solve: {kw['method']} ...")
        elif event=='linear_attempt':
            l=kw['linear']; rr=kw['line_search']; result='ACCEPTED' if kw['accepted'] else 'rejected'
            say(f"    {l['method']} | LSMR {l['iterations']} iters (code {l['stop_code']}) | linear residual {100*l['weighted_linear_relative_residual']:.3f}% | {result} | backtracks {len(rr)-1 if kw['accepted'] else len(rr)}")
            if 'linear_seconds' in l:say(f"      Linear solve time {l['linear_seconds']:.1f}s")
            pc=l.get('preconditioner',{})
            if 'rebuilt' in pc:say(f"      Multigrid {'rebuilt' if pc['rebuilt'] else 'reused'} | setup/check {pc['setup_seconds']:.3f}s | use {pc['uses']}")
            if pc.get('fallback'):say('      Multigrid construction fallback: '+pc['fallback'])
            if 'linear_btol' in l:say(f"      Inexact forcing btol={l['linear_btol']:.3g}")
            if rr and not kw['accepted']:say('      Rejection reasons: '+', '.join(sorted(set(r['reason'] for r in rr))))
        elif event=='newton_complete':
            s=kw['stats']; g=kw['geometry']; say(f"  NEWTON {kw['update']:03d} COMPLETE | applied RMS {fmt_um(kw['applied_rms_um'])} | alpha {kw['alpha']:.4g} | {kw['seconds']:.1f}s\n    Interior RMS {100*s['interior_rms']:.5f}% | boundary {s['max_boundary_error_m']*1e6:.3f} um | analytical det {s['min_det_central']:.5g} | discrete det {s['min_map_jacobian']:.5g}\n    Relief {g['relief_mm']:.4f} mm | headroom down/up {g['downward_headroom_um']/1000:.4f}/{g['upward_headroom_um']/1000:.4f} mm")
            if s['min_det_central']<.01*s['min_map_jacobian']:say('    WARNING: analytical minimum far below discrete minimum (diagnostic only).')
        elif event=='newton_blocked':say(f"  NEWTON {kw['update']:03d} NOT APPLIED | no feasible merit-decreasing direction")
        elif event=='checkpoint_saved':say('  Numerical checkpoint saved; independent rendering pending.')
        elif event=='render_started':say('  Independent raytrace and effective-density measurement ...')
        elif event=='trial_complete':
            m=kw['optical']; say(f"=== TRIAL {kw['trial']} COMPLETE | {'COMMITTED' if kw['committed'] else 'NOT COMMITTED (endpoint preserved)'} | {kw['reason']} ===")
            say(f"  Requested {100*kw['requested']:.3f}% | effective {100*m['effective_fraction']:.3f}% | gap {100*m['gap_fraction']:.3f} pp | capture {100*m['captured_incident_fraction']:.3f}%" if m else '  Independent optical report unavailable; no optical stop evaluation.')
            if m:
                gain=m.get('gain_fraction');say(f"  Useful incident power {100*m.get('useful_power_incident_fraction',0.):.3f}% | fit TV {100*m['fit_total_variation']:.3f}%"+(f" | effective gain {100*gain:+.4f} pp" if gain is not None else ''))
            say(f"  Accepted Newton updates {kw['updates']} | next increment {100*kw['next_step']:.3f} pp | checkpoint + stage saved | {kw['seconds']:.1f}s")
            if m and m.get('effective_pp_per_hour') is not None:say(f"  Effective density per hour {m['effective_pp_per_hour']:+.4f} pp/h")
            say('  Continuation: '+kw['decision']+'\n  SAFE TO INTERRUPT (committed state durable).')
        elif event=='finished':say(f"\n=== RUN FINISHED | {kw['reason']} | requested {100*kw['requested']:.3f}% ===")

def correct(v,eq,check,f,steps,maxiter,emit,tid,corner_policy='active'):
    v=v.copy(); accepted_steps=[]; prior_rms=None
    for it in range(steps+1):
        R,s=optical_stats(eq,v,f)
        if not v7.valid(s):raise ValueError('Invalid starting mapping')
        if old.converged(s,eq.p):return v,s,True,'equations_converged',accepted_steps
        if it==steps:return v,s,False,'newton_budget',accepted_steps
        started=time.monotonic();emit('newton_started',trial=tid,update=it+1,budget=steps,stats=s)
        K,lift,J,W,d0,meta=v7.linear_operator(eq,v[:,2].reshape(eq.shape),f,R)
        # Eisenstat-Walker-style forcing for the linearized least-squares solve.
        # No nonlinear update or optical metric is gated by the forcing value.
        eta=.3 if prior_rms is None else float(np.clip(.8*(s['weighted_rms']/max(prior_rms,1e-300))**1.5,.02,.5))
        prior_rms=s['weighted_rms']
        forcing=dict(linear_btol=eta,linear_atol=min(1e-4,eta*1e-3)) if getattr(eq,'inexact',False) else {}
        meta.update(forcing)
        def attempt(d,lin):
            w,q,ls=line_search(v,d,eq,check,f,s)
            emit('linear_attempt',trial=tid,update=it+1,linear=lin,line_search=ls,accepted=w is not None)
            return w,q,ls
        emit('linear_attempt_started',trial=tid,update=it+1,method='undamped deflated solver')
        d,lin=v7.direction(K,lift,J,W,d0,R,maxiter,0.,meta)
        emit('linear_direction_computed',trial=tid,update=it+1,linear=lin)
        norm=max(lin['norm_A'],1e-12);w=None;q=None;ls=[]
        # If the full direction threatens a corner, attempt a new constrained
        # least squares direction BEFORE accepting a tiny scaled old direction.
        if corner_policy=='active':
            det,G,delta,active=active_corners(eq,v,f,d)
            emit('corner_activity',trial=tid,update=it+1,determinants=det.tolist(),predicted_delta=delta.tolist(),active=active.tolist())
            if len(active):
                adj=adjacent_corners(eq,v,f)
                for mode,rhs in [('restore',CORNER_FRACTION*np.maximum(0.,adj[active]-det[active])),('tangent',np.zeros(len(active)))]:
                    if mode=='tangent' and not np.any(CORNER_FRACTION*np.maximum(0.,adj[active]-det[active])):break
                    emit('linear_attempt_started',trial=tid,update=it+1,method=f'corner {mode} {active.tolist()}')
                    try:
                        Kc,Lc,dc,mc=projected_operator(eq,v[:,2].reshape(eq.shape),R,J,W,G[active],rhs)
                        mc.update(forcing)
                        cd,cl=v7.direction(Kc,Lc,J,W,dc,R,maxiter,0.,mc)
                        cl.update(corner_mode=mode,active_corners=active.tolist(),constraint_error=float(abs(G[active]@cd-rhs).max()))
                        del Kc,Lc,dc
                    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
                        emit('corner_retry_error',trial=tid,update=it+1,error=str(exc));continue
                    w,q,ls=attempt(cd,cl)
                    if w is not None:break
        if w is None:w,q,ls=attempt(d,lin)
        if w is None and forcing:
            emit('linear_attempt_started',trial=tid,update=it+1,method='tight forcing retry')
            tight=dict(meta,linear_atol=1e-7,linear_btol=1e-7)
            d,lin=v7.direction(K,lift,J,W,d0,R,maxiter,0.,tight)
            w,q,ls=attempt(d,lin)
        if w is None:
            for damp in (.01,.1):
                emit('linear_attempt_started',trial=tid,update=it+1,method=f'damped deflated solver ({damp:g})')
                d,lin=v7.direction(K,lift,J,W,d0,R,maxiter,damp*norm,meta)
                w,q,ls=attempt(d,lin)
                if w is not None:break
        del K,lift,J,W,d0
        if w is None:
            emit('linear_attempt_started',trial=tid,update=it+1,method='V225 fallback')
            t=time.monotonic();d,lin=base.linear(eq,v[:,2].reshape(eq.shape),f,R,maxiter);lin.update(method='V225_DCT_boundary_fallback',linear_seconds=time.monotonic()-t)
            w,q,ls=attempt(d,lin)
        if w is None:
            emit('newton_blocked',trial=tid,update=it+1,stats=s);return v,s,False,'no_feasible_merit_decreasing_step',accepted_steps
        v=w; accepted_steps.append(ls[-1]['alpha'])
        emit('newton_complete',trial=tid,update=it+1,stats=q,geometry=old.heights(v,eq.p),alpha=ls[-1]['alpha'],applied_rms_um=ls[-1]['applied_rms_um'],seconds=time.monotonic()-started)
    raise AssertionError('unreachable')

def predict(v,prev,f,pf,requested,eq,check):
    _,baseline=optical_stats(eq,v,requested);best=v.copy();best_s=baseline
    rec=dict(kind='previous_surface',alpha=0.,before=baseline['weighted_rms'],after=baseline['weighted_rms'],attempts=[])
    if getattr(eq,'tangent_predictor',False):
        t=time.monotonic()
        z=v[:,2].reshape(eq.shape)
        R0=eq.residual(z,f)[0]; R1=eq.residual(z,requested)[0]
        K,L,J,W,d0,m=v7.linear_operator(eq,z,f,R1-R0)
        m.update(linear_atol=1e-5,linear_btol=.2)
        d,lin=v7.direction(K,L,J,W,d0,R1-R0,getattr(eq,'predictor_maxiter',80),0.,m)
        w,q,ls=line_search(v,d,eq,check,requested,baseline)
        rec['attempts'].append(dict(kind='implicit_tangent',linear=lin,line_search=ls,seconds=time.monotonic()-t))
        if w is not None and q['weighted_rms']<best_s['weighted_rms']:
            best,best_s=w,q;rec.update(kind='implicit_tangent',alpha=ls[-1]['alpha'],after=q['weighted_rms'])
    if prev is None or pf>=f:return best,rec
    raw=(v[:,2]-prev[:,2]).reshape(eq.shape)*1e6*(requested-f)/(f-pf)
    # Smoothing only an optional EXTRAPOLATION, never a Newton direction.
    for kind,d in [('raw_secant',raw),('smooth_secant',gaussian_filter(raw,PRED_SIGMA,mode='nearest'))]:
        w,q,ls=line_search(v,d.ravel(),eq,check,requested,baseline)
        rec['attempts'].append(dict(kind=kind,line_search=ls))
        if w is not None and q['weighted_rms']<best_s['weighted_rms']:
            best,best_s=w,q;rec.update(kind=kind,alpha=ls[-1]['alpha'],after=q['weighted_rms'])
    return best,rec

def effective_density(image,density,requested):
    I=np.asarray(image,dtype=np.float64); T=np.asarray(density,dtype=np.float64)
    if I.shape!=T.shape or not np.isfinite(I).all() or I.min()<0 or not np.isfinite(T).all() or T.min()<0:raise ValueError('Invalid density/irradiance')
    capture=float(I.sum()); target=float(T.sum())
    if capture<=0 or target<=0:raise ValueError('No captured power or target mass')
    I=I/capture;T=T/target;U=1./I.size;V=T-U;den=float(np.sum(V*V))
    if den<=np.finfo(float).eps/I.size:return None # uniform target: f is unidentifiable
    raw=float(np.sum((I-U)*V)/den);f=float(np.clip(raw,0.,1.));fit=I-(U+f*V)
    return dict(requested_fraction=float(requested),effective_fraction=f,unbounded_effective_fraction=raw,gap_fraction=float(requested-f),captured_incident_fraction=capture,fit_total_variation=float(.5*abs(fit).sum()),fit_relative_l2=float(np.linalg.norm(fit)/max(np.linalg.norm(I-U),1e-300)),normalization='captured power; exact solver smoothed/floored target; uniform detector bins')

def stop_decision(optical,previous,streak,*,enabled=True,gap=.10,warning=.05,patience=3,min_gain=.001):
    """Only completed, committed, independently evaluated trials count.
    Thresholds provisional and exposed. Missing reports reset streak; never
    interpret missing data as no gain. No optical feedback into PDE directions.
    """
    if optical is None:return 0,False,'effective density unavailable'
    gain=None if previous is None else optical['effective_fraction']-previous['effective_fraction']
    optical['gain_fraction']=gain
    qualifies=optical['gap_fraction']>=gap and gain is not None and gain<=min_gain
    streak=streak+1 if qualifies else 0
    stop=bool(enabled and streak>=patience)
    if stop:msg=f'optical stagnation: gap >= {100*gap:g} pp and gain <= {100*min_gain:g} pp for {streak} consecutive committed trials'
    elif optical['gap_fraction']>=warning:msg=f'density gap warning; stagnation count {streak}/{patience}'+(' (stop disabled)' if not enabled else '')
    else:msg='continue'
    return streak,stop,msg

def adapt_step(step,committed,ok,why,alphas,predictor,steps,min_step,max_step):
    # Numerical workload, not rendered optical metrics. Never reject a valid
    # approximate endpoint or stop merely because a corrector is expensive.
    if not committed:return step*.5,'retry smaller increment (no numerical progress)'
    med=float(np.median(alphas)) if alphas else 1.
    if why=='no_feasible_merit_decreasing_step' or med<1/64:
        return max(min_step,step*.5),'reduce: constrained/backtracked corrector'
    if ok or (len(alphas)<=max(4,steps//3) and med>=.25):
        return min(max_step,step*1.5),'grow: inexpensive corrector'
    if len(alphas)>=steps:
        return max(min_step,step*.75),'reduce: Newton budget exhausted'
    return step,'retain increment'

class Stop:
    def __init__(self,path):self.path=path;self.requested=False
    def __call__(self,*args):
        if self.requested:raise KeyboardInterrupt
        self.requested=True;say('\nGraceful stop requested. Finish the current trial, render and save. Second Ctrl+C interrupts immediately.')
    def check(self):return self.requested or self.path.exists()
