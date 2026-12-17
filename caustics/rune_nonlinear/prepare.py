"""Create a new portable job (visible in Native UI), with optional same-grid fixture."""
import argparse,uuid,shutil
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from .run import Config,target_load
from .io_utils import dump,load,sha
from . import solver as s,numerics as n
from .physical import MeshFeasibility

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--target',type=Path,required=True);ap.add_argument('--config',type=Path);ap.add_argument('--root',type=Path,default=Path('build/rune_native_runs'));ap.add_argument('--source',type=Path);ap.add_argument('--columns',type=int);ap.add_argument('--rows',type=int);ap.add_argument('--detector-columns',type=int);ap.add_argument('--detector-rows',type=int);ap.add_argument('--preset',choices=['baseline','efficiency']);ap.add_argument('--goal',type=float);ap.add_argument('--min-step',type=float);a=ap.parse_args();cfg=Config(**load(a.config)) if a.config else Config();changes={k:getattr(a,k) for k in ('columns','rows','detector_columns','detector_rows','goal','min_step') if getattr(a,k) is not None}
    if a.preset:changes.update(method='multigrid' if a.preset=='efficiency' else 'dct',inexact=a.preset=='efficiency',tangent_predictor=a.preset=='efficiency')
    cfg=replace(cfg,**changes);t=target_load(a.target,cfg);v=None
    if a.source:
        with np.load(a.source,allow_pickle=False) as x:v=x['vertices'].copy();f=float(x['fraction'])
        if not 0<=f<cfg.goal:raise ValueError('Source density must be below goal')
        eq=s.equation(t,cfg.profile(),(cfg.rows,cfg.columns),cfg.stencil);MeshFeasibility(*eq.shape,eq.p).require(v)
        if not np.allclose(v[:,:2],np.column_stack([eq.X.ravel(),eq.Y.ravel()]),rtol=0,atol=1e-14) or not n.valid(s.optical_stats(eq,v,f)[1]):raise ValueError('Source geometry or optical map mismatch. No automatic remeshing.')
    p=a.root.resolve()/uuid.uuid4().hex;p.mkdir(parents=True);dump(p/'config.json',asdict(cfg));np.save(p/'target.npy',t);dump(p/'input.json',dict(target_source_sha=sha(a.target),target_name=a.target.name,source_sha=sha(a.source) if a.source else None,source_name=a.source.name if a.source else None))
    if v is not None:np.savez_compressed(p/'source.npz',vertices=v,fraction=np.asarray(f))
    print(p)
if __name__=='__main__':main()
