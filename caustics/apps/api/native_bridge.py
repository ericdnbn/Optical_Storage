"""Native conservation jobs inside existing Rune Studio projects.
No HTTP server or UI of its own. Native worker owns the cross-project lock.
"""
from __future__ import annotations
import fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path
from dataclasses import asdict
import numpy as np
from PIL import Image
from rune_nonlinear.run import Config, faces, png, target_load
from rune_nonlinear.io_utils import dump,load,sha,arr

ENGINE='nonlinear_conservation'

def busy(data:Path):
    with (data/'.native_executor.lock').open('a+') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False

def active(path):
    with (path/'native.lock').open('a+') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False

def prepare(path, density, config, exact=None):
    job=path/'native';job.mkdir()
    dump(job/'config.json',asdict(config))
    if exact is not None:t=target_load(exact,config)
    else:
        # Saved density.txt is bottom-up normalized UV, already includes user floor.
        with density.open() as f:
            n=int(f.readline());a=np.fromstring(f.read(),sep=' ')
        if n<16 or a.size!=n*n or not np.isfinite(a).all() or np.any(a<=0):raise ValueError('Invalid saved density')
        # Place saved target in aperture; margins remain zero before solver floor.
        dw,dh=config.detector_columns,config.detector_rows;m=config.margin_percent/100
        aw=max(1,round(dw/(1+2*m)));ah=max(1,round(dh/(1+2*m)))
        b=np.asarray(Image.fromarray(a.reshape(n,n).astype('float32')).resize((aw,ah),Image.Resampling.BILINEAR),dtype=float)
        t=np.zeros((dh,dw));x=(dw-aw)//2;y=(dh-ah)//2;t[y:y+ah,x:x+aw]=b;t/=t.sum()
    np.save(job/'target.npy',t);png(job/'target.png',t,config.exposure)
    dump(job/'input.json',dict(saved_density_sha256=sha(density),exact_detector_sha256=sha(exact) if exact else None,mode='exact_detector' if exact else 'saved_density_resampled_with_margin'))

def launch(path,data,root,resume=False):
    # Locks acquired BEFORE launch, inherited by child. Prevent orphan duplicates
    # even if API reloads or is closed while an optimization is running.
    with (data/'.native_executor.lock').open('a+') as g,(path/'native.lock').open('a+') as l:
        for f in (g,l):fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        meta=load(path/'run.json');meta.update(status='queued',stage='native worker queued',error=None,stop_requested=False);dump(path/'run.json',meta)
        (path/'native'/'STOP_AFTER_TRIAL').unlink(missing_ok=True)
        env=os.environ.copy()
        for k,v in {'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','NUMBA_NUM_THREADS':'4'}.items():env.setdefault(k,v)
        with (path/'native_console.log').open('ab',buffering=0) as log:
            proc=subprocess.Popen([sys.executable,'-u','-m','apps.api.native_bridge',str(path),str(g.fileno()),str(l.fileno()),'resume' if resume else 'start'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(g.fileno(),l.fileno()))
        import threading
        threading.Thread(target=proc.wait,daemon=True).start()

def latest(path):
    j=path/'native'/'latest.json'
    if not j.is_file():return None
    r=load(j);stage=path/'native'/'stages'/r['stage']
    if not (stage/'completion.json').is_file():return None
    return r,stage

def tail(path,n=30000):
    if not path.is_file():return ''
    with path.open('rb') as f:f.seek(max(0,path.stat().st_size-n));return f.read().decode('utf8','replace')

def status(path,meta):
    meta=dict(meta);meta['log']=tail(path/'native_console.log');running=active(path)
    if running and meta['status'] not in ('queued','running'):meta.update(status='running',stage='Finalizing worker and releasing lock')
    if meta['status'] in ('queued','running') and not running:meta.update(status='interrupted',stage='Worker ended; resume from durable checkpoint if available')
    meta['stop_requested']=(path/'native'/'STOP_AFTER_TRIAL').exists() and running
    # Render results only after completed-stage marker, never partial PNGs.
    r=latest(path)
    if r:
        rec,stage=r;meta['native_latest']=rec['completion'];meta['native_stage']=rec['stage']
        meta['native_optical']=rec['completion']['optical'];meta['native_preview_ready']=True
    meta['can_resume']=not running and (path/'native'/'checkpoint.npz').is_file() and (meta['status'] in ('failed','interrupted') or meta.get('termination') not in ('goal_attempted','optical_stagnation','trial_budget','minimum_continuation_step'))
    meta['geometry_ready']=all((path/n).is_file() for n in ('optimized_surface.obj','optimized_plate.obj','optimized_plate.stl')) and bool(r and meta.get('exported_stage')==r[0]['stage'])
    # Compact structured live status (console retains full events). Ignore an
    # incomplete final JSONL write rather than advertising an unapplied update.
    events=[]
    for line in tail(path/'native'/'events.jsonl',262144).splitlines():
        try:events.append(json.loads(line))
        except (ValueError,TypeError):continue
    for e in reversed(events):
        if e.get('event') in ('trial_started','newton_started','newton_complete','render_started','trial_complete','finished'):
            progress={k:e[k] for k in ('event','trial','update','budget','requested','applied_rms_um','stats','elapsed_seconds','label','reason') if k in e}
            trial=next((t for t in reversed(events) if t.get('event')=='trial_started' and t.get('session')==e.get('session')),None)
            if trial:
                for k in ('trial','budget','requested'):
                    if k in trial:progress.setdefault(k,trial[k])
            meta['native_progress']=progress;break
    return meta

def solid(v,rows,cols):
    """Exact optimized top and flat entrance at z=0; no translation of z.
    Interleaved top/bottom triangles retain the existing OBJ/STL convention.
    """
    n=len(v);f=faces((rows,cols));bot=v.copy();bot[:,2]=0
    i=np.arange(n).reshape(rows,cols);edge=np.r_[i[0,:],i[1:,-1],i[-1,-2::-1],i[-2:0:-1,0]]
    nxt=np.roll(edge,-1)
    side=np.stack([np.column_stack([edge,n+edge,nxt]),np.column_stack([nxt,n+edge,n+nxt])],axis=1).reshape(-1,3)
    tri=np.stack([f,f[:,::-1]+n],axis=1).reshape(-1,3)
    return np.vstack([v,bot]),np.vstack([tri,side]),f

def write_obj(path: Path, vertices_m: np.ndarray, faces: np.ndarray):
    # The OBJ format used by the existing Rune Studio exporter uses millimeters.
    with path.open("w", encoding="utf-8") as out:
        out.write("# Rune Studio nonlinear conservation; units: mm\n")
        for v in vertices_m * 1000.0:
            out.write(f"v {v[0]:.12g} {v[1]:.12g} {v[2]:.12g}\n")
        for f in faces + 1:
            out.write(f"f {f[0]} {f[1]} {f[2]}\n")


def write_stl(path: Path, vertices_m: np.ndarray, faces: np.ndarray):
    import struct
    with path.open("wb") as out:
        out.write(b"Rune Studio nonlinear optical solid".ljust(80, b"\0"))
        out.write(struct.pack("<I", len(faces)))
        # Stream triangles in batches. Geometry must be manifold; topology is
        # constructed from the native optical surface and a flat entrance.
        for start in range(0, len(faces), 8192):
            f = faces[start:start+8192]
            v = vertices_m[f] * 1000.0
            cross = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
            norms = np.linalg.norm(cross, axis=1)
            if np.any(norms <= 0) or not np.all(np.isfinite(norms)):
                raise ValueError("Degenerate optical solid triangle")
            normal = cross / norms[:, None]
            rec = np.zeros(len(f), dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('attr','<u2')]))
            rec['n'] = normal
            rec['v'] = v
            out.write(rec.tobytes())


def export(path):
    rec,stage=latest(path);cfg=Config(**load(path/'native'/'config.json'))
    with np.load(stage/'surface.npz',allow_pickle=False) as a:
        v=a['vertices'];
        if arr(v)!=str(a['vertices_sha']):raise ValueError('Native surface hash mismatch')
    vv,ff,f=solid(v,cfg.rows,cfg.columns)
    for name,fn,verts,tri in [('optimized_surface.obj',write_obj,v,f),('optimized_plate.obj',write_obj,vv,ff),('optimized_plate.stl',write_stl,vv,ff)]:
        tmp=path/(name+'.tmp');fn(tmp,verts,tri);os.replace(tmp,path/name)
    return rec['stage']

def ray_render(path,rays=50_000_000):
    """Independent sampled Snell rays on exact native detector/geometry."""
    cfg=Config(**load(path/'native'/'config.json'));p=cfg.profile();rec,stage=latest(path)
    with np.load(stage/'surface.npz',allow_pickle=False) as a:
        v=a['vertices']
        if arr(v)!=str(a['vertices_sha']):raise ValueError('Native surface hash mismatch')
    f=faces((cfg.rows,cfg.columns));t=v[f];cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);cdf=np.cumsum(cross[:,2]);cdf/=cdf[-1];norm=cross/np.linalg.norm(cross,axis=1)[:,None];rng=np.random.default_rng(7);hist=np.zeros((cfg.detector_rows,cfg.detector_columns))
    for start in range(0,rays,200000):
        count=min(200000,rays-start);ids=np.minimum(np.searchsorted(cdf,rng.random(count)),len(f)-1);r=np.sqrt(rng.random(count));s=rng.random(count);tri=t[ids];hit=(1-r)[:,None]*tri[:,0]+(r*(1-s))[:,None]*tri[:,1]+(r*s)[:,None]*tri[:,2];n=norm[ids];tang=np.array([0.,0.,1.])-n[:,2,None]*n;k=1-p.n_glass**2*np.sum(tang*tang,axis=1);valid=k>=0;d=p.n_glass*tang[valid]+np.sqrt(k[valid])[:,None]*n[valid];h=hit[valid];valid2=(d[:,2]>0)&(h[:,2]<p.distance_m);d=d[valid2];h=h[valid2];xy=h[:,:2]+(p.distance_m-h[:,2,None])*d[:,:2]/d[:,2,None];hist+=np.histogram2d(xy[:,1],xy[:,0],bins=(cfg.detector_rows,cfg.detector_columns),range=((0,p.detector_height_m),(0,p.detector_width_m)))[0]
    img=hist/rays;png(path/'projection.png',img,cfg.exposure)
    from scipy.ndimage import gaussian_filter
    from types import SimpleNamespace
    from rune_nonlinear.run import optical
    target=target_load(path/'native'/'target.npy',cfg);density=gaussian_filter(target/target.mean(),1.,mode='nearest');density=np.maximum(density,.05);density/=density.mean()
    metrics=optical(img,SimpleNamespace(density=density),target,float(rec['completion']['requested']))
    dump(path/'metrics.json',dict(method='native_sampled_Snell',rays=rays,seed=7,stage=rec['stage'],target_sha=sha(path/'native'/'target.npy'),surface_sha=sha(stage/'surface.npz'),detector_rows=cfg.detector_rows,detector_columns=cfg.detector_columns,metrics=metrics))

def main():
    from rune_nonlinear.run import run
    path=Path(sys.argv[1]);g,l=map(int,sys.argv[2:4]);resume=sys.argv[4]=='resume'
    # inherited file descriptors remain open until process exit
    os.fstat(g);os.fstat(l);meta=load(path/'run.json');meta.update(status='running',stage='direct nonlinear conservation');dump(path/'run.json',meta)
    try:
        run(path/'native',resume=resume);summary=load(path/'native'/'summary.json');meta['termination']=summary['termination'];meta['stage']='exporting saved solid';dump(path/'run.json',meta)
        meta['exported_stage']=export(path);meta.update(status='complete',stage=summary['termination'],projection_status='pending',projection_rays=None,projection_error=None,error=None)
    except BaseException as exc:
        traceback.print_exc();meta.update(status='failed',stage='native worker failed; saved stages retained',error=str(exc))
    finally:
        from datetime import datetime,timezone
        meta['updated_at']=datetime.now(timezone.utc).isoformat();dump(path/'run.json',meta)
if __name__=='__main__':main()
