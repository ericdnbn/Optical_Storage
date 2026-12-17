"""Compare methods from identical immutable native-grid input."""
import argparse,time,resource,platform
from pathlib import Path
from dataclasses import replace,asdict
import numpy as np
from .run import Config,configure,target_load,faces,optical,png
from . import solver as s,numerics as n
from .physical import MeshFeasibility
from .reporting import independent_render
from .io_utils import load,dump,sha,pack,arr

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--target',type=Path,required=True);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--requested',type=float,required=True);ap.add_argument('--updates',type=int,default=2);ap.add_argument('--linear',type=int,default=100);ap.add_argument('--method',choices=['dct','multigrid'],required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--tangent',action='store_true');ap.add_argument('--inexact',action='store_true');a=ap.parse_args();o=replace(Config(**load(a.config)),method=a.method,inexact=a.inexact,tangent_predictor=a.tangent)
    with np.load(a.source,allow_pickle=False) as q:v=q['vertices'].copy();f=float(q['fraction'])
    target=target_load(a.target,o);p=o.profile();eq=s.equation(target,p,(o.rows,o.columns),o.stencil);configure(eq,o);check=MeshFeasibility(*eq.shape,p);check.require(v)
    if not np.allclose(v[:,:2],np.column_stack([eq.X.ravel(),eq.Y.ravel()]),rtol=0,atol=1e-14):raise ValueError('source grid mismatch')
    a.out.mkdir(parents=True,exist_ok=False);emit=s.Events(a.out);tri=faces(eq.shape)
    def report(w,ff,label):
        img=independent_render(w,tri,width_m=p.detector_width_m,height_m=p.detector_height_m,distance_m=p.distance_m,n_glass=p.n_glass,detector_columns=o.detector_columns,detector_rows=o.detector_rows)
        png(a.out/(label+'.png'),img,o.exposure);return optical(img,eq,target,ff)
    png(a.out/'target.png',target,o.exposure);initial=report(v,f,'initial');before=s.optical_stats(eq,v,a.requested)[1];t=time.monotonic();pred,pr=s.predict(v,None,f,-1,a.requested,eq,check);w,after,ok,why,steps=s.correct(pred,eq,check,a.requested,a.updates,a.linear,emit,'benchmark',o.corner_policy);elapsed=time.monotonic()-t;end=report(w,a.requested,'final');pack(a.out/'surface.npz',vertices=w,vertices_sha=np.asarray(arr(w)),fraction=np.asarray(a.requested))
    gain=None if initial['effective_fraction'] is None else (end['effective_fraction']-initial['effective_fraction'])*100
    rec=dict(config=asdict(o),source_sha=sha(a.source),target_sha=sha(a.target),source_fraction=f,requested=a.requested,before=before,after=after,initial=initial,final=end,predictor=pr,updates=len(steps),strict=ok,reason=why,seconds=elapsed,effective_gain_pp=gain,effective_pp_per_hour=None if gain is None else gain*3600/max(elapsed,1e-12),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if platform.system()=='Darwin' else 1024));dump(a.out/'benchmark.json',rec);print('BENCHMARK',rec['seconds'],after['weighted_rms'],gain,flush=True)
if __name__=='__main__':main()
