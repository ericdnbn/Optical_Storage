#!/usr/bin/env python3
"""Compare saved independent upstream and current Ceres outputs.

No cross-solver state sharing occurs except the fixed input fixture.
All reported 3D points have been converted into +Z coordinates.
"""
import csv
import math
import pathlib
import statistics
import sys


def points(path):
    with open(path, newline="") as f:
        a = [tuple(float(x) for x in r) for r in csv.reader(f)]
    if not a or any(len(r) != 3 or not all(map(math.isfinite, r)) for r in a):
        raise ValueError(f"Bad point array: {path}")
    return a


def delta(a, b, gauge=False):
    if len(a) != len(b):
        raise ValueError("Mismatch in point counts")
    if gauge:
        z = sum(p[2]-q[2] for p, q in zip(a,b))/len(a)
    else:
        z = 0.0
    diffs = [(p[0]-q[0],p[1]-q[1],p[2]-q[2]-z) for p,q in zip(a,b)]
    rmse = math.sqrt(sum(sum(t*t for t in v) for v in diffs)/len(diffs))
    maxerr = max(math.sqrt(sum(t*t for t in v)) for v in diffs)
    return rmse,maxerr,z


def main(root):
    root=pathlib.Path(root)
    rows=[]
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not (folder/'fixture.dat').exists():
            continue
        ours=folder/'ours'; ref=folder/'upstream'
        if not ours.exists() or not ref.exists():
            raise RuntimeError(f"Missing compiled run outputs in {folder}")
        for p in range(1,11):
            for kind in ('normals','vertices'):
                filename=f'pass_{p:02d}_{kind}.csv'
                a=points(ours/filename)
                b=points(ref/filename)
                raw,mx,_=delta(a,b)
                if kind=='vertices':
                    adj,adjmax,gauge=delta(a,b,gauge=True)
                else:
                    adj,adjmax,gauge=raw,mx,0.0
                rows.append(dict(case=folder.name,pass_num=p,kind=kind,
                                 rmse=raw,max_err=mx,gauge_adjusted_rmse=adj,
                                 gauge_adjusted_max_err=adjmax,
                                 z_translation_m=gauge))
    if not rows: raise RuntimeError("No surface parity cases found")
    with open(root/'surface_comparison.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    worst_normal=max(r['rmse'] for r in rows if r['kind']=='normals')
    worst_surface=max(r['gauge_adjusted_rmse'] for r in rows if r['kind']=='vertices')
    out=["# Surface parity: independent Ceres implementations", "",
         "The reference results come from Fast Caustic Design normal_integration.cpp; ours come from SurfaceReconstructionSolver.",
         "Both consume identical recorded vertex/target fixtures. Z sign is normalized to +Z.",
         "A separately reported Z translation removes the nonphysical constant-height gauge; raw RMSE is also preserved.",
         "This is a diagnostic comparison, NOT an automatic parity certification.", "",
         f"- Worst normals RMSE (dimensionless): **{worst_normal:.8g}**",
         f"- Worst gauge-adjusted vertex RMSE (nominal units): **{worst_surface:.8g}**",
         "", "| Case | Pass | Normal RMSE | Geometry RMSE (raw) | Geometry RMSE (Z-adjusted) | Mean Z offset |",
         "|---|---:|---:|---:|---:|---:|"]
    for case in sorted({r['case'] for r in rows}):
        for p in (1,2,10):
            n=next(r for r in rows if r['case']==case and r['pass_num']==p and r['kind']=='normals')
            v=next(r for r in rows if r['case']==case and r['pass_num']==p and r['kind']=='vertices')
            out.append(f"| {case} | {p} | {n['rmse']:.5g} | {v['rmse']:.5g} | {v['gauge_adjusted_rmse']:.5g} | {v['z_translation_m']:.5g} |")
    out.extend(["", "## Ceres timing (10 passes combined)", "",
                "| Case | Our solve total (ms) | Upstream solve total (ms) | Ours / upstream |",
                "|---|---:|---:|---:|"])
    for case in sorted({r['case'] for r in rows}):
        ours_path=root/case/'ours'/'times.csv'
        ref_path=root/case/'upstream'/'times.csv'
        with open(ours_path,newline='') as f:
            ot=sum(float(r['solve_ms']) for r in csv.DictReader(f))
        with open(ref_path,newline='') as f:
            rt=sum(float(r['solve_ms']) for r in csv.DictReader(f))
        out.append(f"| {case} | {ot:.5g} | {rt:.5g} | {ot/rt if rt>0 else float('nan'):.4g} |")
    out.extend(["","## Interpretation", "",
      "- Check `surface_comparison.csv` for **all 10** passes and maximum differences.",
      "- Significant errors at pass 1 indicate differing Ceres residuals, constraints, or solver settings.",
      "- Errors emerging at later passes indicate feedback, normal convention, or Z recentering differences.",
      "- The upstream code uses `max(z_ref)` recentering each pass while our +Z code uses `max(z_ours)`. Under Z reflection these are not equivalent; the per-pass normals can therefore legitimately diverge.",
      "- Solver times (times.csv) are informational; upstream prints verbose iteration logs, so fair runtime benchmarking would require matching logging and repeated runs.",
      "- Thickness/solid geometry are not compared: this is **Step 9**, not export or optical ray tracing."])
    (root/'surface_report.md').write_text('\n'.join(out)+'\n')
    print('\n'.join(out[:8]));print('Report:',root/'surface_report.md')

if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Usage: compare_surface.py RESULTS_DIRECTORY')
    main(sys.argv[1])
