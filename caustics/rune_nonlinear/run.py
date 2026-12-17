"""Portable local worker. No V23 context, annotations, registration or torch."""
import argparse,os,signal,time,platform,sys
from pathlib import Path
from dataclasses import dataclass,asdict
import numpy as np
from PIL import Image,ImageOps
from . import VERSION,solver as s,numerics as n,conservation as c
from .physical import PhysicalProfile,MeshFeasibility
from .reporting import independent_render
from .io_utils import sha,arr,identity,load,dump,pack
import scipy,numba

@dataclass(frozen=True)
class Config:
    columns:int=736; rows:int=1012; detector_columns:int=736; detector_rows:int=1030
    width_mm:float=63.5; height_mm:float=88.9; distance_mm:float=300.; margin_percent:float=5.
    n_glass:float=1.4585; backing_mm:float=3.; max_thickness_mm:float=15.; clearance_mm:float=.25
    min_radius_mm:float=2.; max_slope:float=.65; allocation:float=.65
    goal:float=1.; initial_step:float=.01; min_step:float=.005; max_step:float=.02
    steps_per_trial:int=60; linear_maxiter:int=500; max_trials:int=150
    method:str='dct'; inexact:bool=False; tangent_predictor:bool=False; predictor_maxiter:int=80
    reuse_updates:int=4; reuse_drift:float=.15; stencil:str='original'; corner_policy:str='active'
    optical_stop:bool=True; stop_gap:float=.10; warn_gap:float=.05; patience:int=3; min_gain:float=.001
    keep_irradiance:bool=False; invert:bool=False; exposure:float=1.
    def __post_init__(self):
        for k in ('columns','rows','detector_columns','detector_rows','steps_per_trial','linear_maxiter','max_trials','reuse_updates','patience','predictor_maxiter'):
            if type(getattr(self,k)) is not int or getattr(self,k)<1:raise ValueError(k)
        if min(self.columns,self.rows,self.detector_columns,self.detector_rows)<4:raise ValueError('Grid must have >=4 samples per axis')
        if not 0<self.min_step<=self.initial_step<=self.max_step<=1 or not 0<self.goal<=1 or not 0<=self.warn_gap<=self.stop_gap<=1 or not 0<=self.min_gain<=1 or not 0<=self.allocation<=1 or self.exposure<=0 or self.margin_percent<0 or self.reuse_drift<0:raise ValueError('Invalid config')
        if self.method not in ('dct','multigrid') or self.stencil not in ('original','matched-cubic') or self.corner_policy not in ('active','none'):raise ValueError('Invalid method')
        if not all(np.isfinite(v) for v in asdict(self).values() if isinstance(v,(int,float))):raise ValueError('Nonfinite config')
        self.profile()
    def profile(self):
        w,h=self.width_mm/1000,self.height_mm/1000;m=self.margin_percent/100
        if min(w,h,self.distance_mm,self.min_radius_mm)<=0 or self.max_thickness_mm>=self.distance_mm:raise ValueError('Invalid geometry')
        return PhysicalProfile(width_m=w,height_m=h,x_offset_m=w*m,y_offset_m=h*m,detector_width_m=w*(1+2*m),detector_height_m=h*(1+2*m),distance_m=self.distance_mm/1000,n_glass=self.n_glass,backing_mm=self.backing_mm,max_thickness_mm=self.max_thickness_mm,top_clearance_mm=self.clearance_mm,max_relief_mm=self.max_thickness_mm-self.clearance_mm-self.backing_mm,max_curvature_per_m=1000/self.min_radius_mm,max_slope=self.max_slope)

def target_from_image(path,cfg):
    # White = light. Preserve image aspect in the physical aperture, pad black;
    # detector margin is outside the desired image. No hidden resampling of mesh.
    Image.MAX_IMAGE_PIXELS=20_000_000
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGBA');bg=Image.new('RGBA',im.size,(0,0,0,255));bg.alpha_composite(im);im=bg.convert('L')
        if cfg.invert:im=ImageOps.invert(im)
        dw,dh=cfg.detector_columns,cfg.detector_rows
        aw=max(1,round(dw/(1+2*cfg.margin_percent/100)));ah=max(1,round(dh/(1+2*cfg.margin_percent/100)))
        # fit aspect in physical units even if detector pixels not square
        aspect=im.width/im.height; physical_ratio=cfg.width_mm/cfg.height_mm
        if aspect>physical_ratio:iw=aw;ih=max(1,round(ah*physical_ratio/aspect))
        else:ih=ah;iw=max(1,round(aw*aspect/physical_ratio))
        im=im.resize((iw,ih),Image.Resampling.LANCZOS);out=Image.new('L',(dw,dh));out.paste(im,((dw-iw)//2,(dh-ih)//2));a=np.asarray(out,dtype=float)[::-1].copy()
    if a.sum()<=0:raise ValueError('Target contains no light')
    return a/a.sum()
def target_load(path,cfg):
    if path.suffix.lower()!='.npy':return target_from_image(path,cfg)
    a=np.load(path,allow_pickle=False)
    if a.shape!=(cfg.detector_rows,cfg.detector_columns) or not np.isfinite(a).all() or a.min()<0 or a.sum()<=0:raise ValueError('Invalid detector array')
    return np.asarray(a,dtype=float)/a.sum()
def faces(shape):
    h,w=shape;i=np.arange(h*w).reshape(h,w);a=i[:-1,:-1].ravel();b=i[:-1,1:].ravel();d=i[1:,:-1].ravel();e=i[1:,1:].ravel();return np.stack([np.column_stack([a,b,d]),np.column_stack([d,b,e])],axis=1).reshape(-1,3)
def png(path,a,exposure):
    # Fixed linear exposure relative to mean target power per detector pixel.
    im=Image.fromarray(np.uint8(np.clip(a*a.size*exposure,0,1)*255)[::-1]);tmp=path.with_suffix('.tmp');im.save(tmp,format='PNG');os.replace(tmp,path)
def configure(eq,o):
    for k in ('method','inexact','tangent_predictor','predictor_maxiter','reuse_updates','reuse_drift'):setattr(eq,k,getattr(o,k))
def optical(img,eq,target,f):
    m=s.effective_density(img,eq.density,f)
    if m is None:m=dict(requested_fraction=f,effective_fraction=None,gap_fraction=None,captured_incident_fraction=float(img.sum()),fit_total_variation=None)
    m['useful_power_incident_fraction']=float(np.minimum(img,target).sum())
    x=img.ravel();y=target.ravel();x0=x-x.mean();y0=y-y.mean();den=np.linalg.norm(x0)*np.linalg.norm(y0)
    m['raw_correlation']=float(x0@y0/den) if den else None
    m['target_tv']=float(.5*np.abs(img/max(img.sum(),1e-300)-target).sum())
    return m

def run(out,*,resume=False):
    out=Path(out).resolve();o=Config(**load(out/'config.json'));p=o.profile();shape=(o.rows,o.columns);target=target_load(out/'target.npy',o)
    eq=s.equation(target,p,shape,o.stencil);configure(eq,o);check=MeshFeasibility(*shape,p);tri=faces(shape);cp=out/'checkpoint.npz';pp=out/'protocol.json'
    source=out/'source.npz';empty=np.empty((0,3));prev=empty.copy();strict=empty.copy();pending=empty.copy()
    spec=dict(version=VERSION,config=asdict(o),target_sha=sha(out/'target.npy'),source_sha=sha(source) if source.exists() else None,code={x.name:sha(x) for x in Path(__file__).parent.glob('*.py')},environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,numba=numba.__version__))
    key=identity(spec)
    if pp.exists() and load(pp)!=spec:raise ValueError('Run protocol changed: create a separate run')
    if not pp.exists():dump(pp,spec)
    f0=0.
    if source.exists():
        with np.load(source,allow_pickle=False) as q:v=q['vertices'].copy();f0=float(q['fraction'])
    else:v=n.seed(eq,o.allocation)
    xy=np.column_stack((eq.X.ravel(),eq.Y.ravel()));check.require(v)
    if not np.allclose(v[:,:2],xy,rtol=0,atol=1e-14) or not n.valid(s.optical_stats(eq,v,f0)[1]) or not 0<=f0<o.goal:raise ValueError('Invalid initial surface or density')
    meta=dict(f=f0,pf=-1.,sf=-1.,step=o.initial_step,trials=0,boot=False,pending=None,previous_optical=None,streak=0,termination=None)
    if cp.exists():
        if not resume:raise FileExistsError('Use --resume')
        with np.load(cp,allow_pickle=False) as a:
            if str(a['key'])!=key:raise ValueError('Checkpoint protocol mismatch')
            import json
            meta=json.loads(str(a['meta']));vals=[]
            for k in ('v','prev','strict','pending'):
                x=a[k].copy()
                if arr(x)!=str(a[k+'_sha']):raise ValueError('Array hash mismatch '+k)
                if x.size:
                    check.require(x)
                    if not np.allclose(x[:,:2],xy,rtol=0,atol=1e-14):raise ValueError('Grid changed')
                vals.append(x)
            v,prev,strict,pending=vals
        if not n.valid(s.optical_stats(eq,v,meta['f'])[1]):raise ValueError('Invalid checkpoint optical map')
    emit=s.Events(out);stop=s.Stop(out/'STOP_AFTER_TRIAL');signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    png(out/'target.png',target,o.exposure)
    def save():
        import json
        arrays=dict(v=v,prev=prev,strict=strict,pending=pending)
        pack(cp,key=np.asarray(key),meta=np.asarray(json.dumps(meta,allow_nan=False)),**arrays,**{k+'_sha':np.asarray(arr(x)) for k,x in arrays.items()})
    def finish_pending():
        nonlocal pending
        r=meta['pending'];dest=out/'stages'/r['label'];dest.mkdir(parents=True,exist_ok=True);f=r['requested'];w=pending
        t=time.monotonic();sp=dest/'surface.npz'
        if sp.exists():
            with np.load(sp,allow_pickle=False) as a:
                if str(a['key'])!=key or str(a['vertices_sha'])!=arr(a['vertices']) or str(a['vertices_sha'])!=arr(w) or float(a['fraction'])!=f:raise ValueError('Stage differs from durable checkpoint')
        else:pack(sp,vertices=w,vertices_sha=np.asarray(arr(w)),fraction=np.asarray(f),key=np.asarray(key))
        info,maps=n.fields(eq,w,f)
        pack(dest/'determinants.npz',**{k:a.astype(np.float32) for k,a in maps.items()});dump(dest/'equations.json',dict(stats=s.optical_stats(eq,w,f)[1],geometry=check.require(w),headroom=c.heights(w,p),determinant=info))
        emit('render_started',label=r['label']);img=independent_render(w,tri,width_m=p.detector_width_m,height_m=p.detector_height_m,distance_m=p.distance_m,n_glass=p.n_glass,detector_columns=o.detector_columns,detector_rows=o.detector_rows)
        m=optical(img,eq,target,f);png(dest/'projection.png',img,o.exposure)
        if o.keep_irradiance:np.save(dest/'irradiance.npy',img)
        decision='uncommitted endpoint retained';report_time=time.monotonic()-t;duration=r['seconds']+report_time
        # Uniform target has no identifiable density; still preserve optical report.
        actual=m if m['effective_fraction'] is not None else None
        if r['committed']:
            if r['kind']=='start':decision='initial checkpoint evaluated'
            else:
                meta['streak'],halt,decision=s.stop_decision(actual,meta['previous_optical'],meta['streak'],enabled=o.optical_stop,gap=o.stop_gap,warning=o.warn_gap,patience=o.patience,min_gain=o.min_gain)
                if halt:meta['termination']='optical_stagnation'
            meta['previous_optical']=actual
        if actual and actual.get('gain_fraction') is not None:m['effective_pp_per_hour']=actual['gain_fraction']*100*3600/max(duration,1e-12)
        decision+='; '+r['step_reason'];complete=dict(r,optical=m,decision=decision,next_step=meta['step'],report_seconds=report_time,seconds=duration,stagnation_count=meta['streak']);dump(dest/'completion.json',complete)
        if r['committed']:dump(out/'latest.json',dict(stage=r['label'],completion=complete))
        meta['pending']=None;pending=empty.copy();save()
        emit('trial_complete',trial=r['trial'],requested=f,committed=r['committed'],reason=r['reason'],updates=r['updates'],next_step=meta['step'],optical=actual,decision=decision,seconds=duration)
    if meta['pending'] is not None:finish_pending()
    if not meta['boot']:
        t=time.monotonic();ok=c.converged(s.optical_stats(eq,v,f0)[1],p);why='imported';steps=[]
        if not source.exists():
            emit('trial_started',trial='uniform',requested=0.,increment=0.,budget=o.steps_per_trial);v,_,ok,why,steps=s.correct(v,eq,check,0.,o.steps_per_trial,o.linear_maxiter,emit,'uniform',o.corner_policy)
        if ok:strict=v.copy();meta['sf']=f0
        meta['boot']=True;pending=v.copy();meta['pending']=dict(kind='start',trial='start',requested=f0,label='start',strict=ok,committed=True,reason=why,updates=len(steps),step_reason='initial',seconds=time.monotonic()-t);save();emit('checkpoint_saved');finish_pending()
    reason=meta['termination'] or 'goal_attempted'
    while meta['f']+1e-12<o.goal and not meta['termination']:
        if stop.check():reason='user_stop_after_trial';break
        if meta['trials']>=o.max_trials:reason='trial_budget';break
        if meta['step']<o.min_step-1e-12:reason='minimum_continuation_step';break
        t=time.monotonic();f=meta['f'];step=meta['step'];tid=meta['trials']+1;requested=min(o.goal,round(f+step,12));emit('trial_started',trial=tid,requested=requested,increment=requested-f,budget=o.steps_per_trial)
        pred,pr=s.predict(v,prev if prev.size else None,f,meta['pf'],requested,eq,check);emit('predictor',trial=tid,**pr);_,initial=s.optical_stats(eq,v,requested)
        w,st,ok,why,alphas=s.correct(pred,eq,check,requested,o.steps_per_trial,o.linear_maxiter,emit,tid,o.corner_policy);check.require(w);commit=bool(ok or (n.valid(st) and st['weighted_rms']<initial['weighted_rms'] and not np.array_equal(w,v)))
        nxt,sr=s.adapt_step(step,commit,ok,why,alphas,pr,o.steps_per_trial,o.min_step,o.max_step)
        # Try the configured minimum once rather than jumping below it.
        if not commit and step>o.min_step:nxt=max(o.min_step,nxt)
        if commit:
            prev=v.copy();meta['pf']=f;v=w.copy();meta['f']=requested
            if ok:strict=v.copy();meta['sf']=requested
        meta.update(step=nxt,trials=tid);pending=w.copy();meta['pending']=dict(kind='continuation',trial=tid,requested=requested,label=f'trial{tid:03d}_'+('committed' if commit else 'uncommitted')+f'_f{requested*100:.6f}pct',strict=ok,committed=commit,reason=why,updates=len(alphas),step_reason=sr,seconds=time.monotonic()-t);save();emit('checkpoint_saved');finish_pending()
        if meta['termination']:reason=meta['termination'];break
    dump(out/'summary.json',dict(version=VERSION,termination=reason,requested_fraction=meta['f'],optical=meta['previous_optical'],last_strict_fraction=meta['sf'],trials=meta['trials'],vertices_sha=arr(v),headroom=c.heights(v,p)));emit('finished',reason=reason,requested=meta['f'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('run_dir',type=Path);ap.add_argument('--resume',action='store_true');a=ap.parse_args();run(a.run_dir,resume=a.resume)
if __name__=='__main__':main()
