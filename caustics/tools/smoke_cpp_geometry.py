#!/usr/bin/env python3
"""End-to-end C++ optical-size smoke test on a small uniform target.

Runs the same compiled optimize_image binary that Rune Studio uses. This test
is intentionally separate from fast unit tests because it requires Ceres,
Eigen, and the compiled solver. Writes ONLY into a temporary directory.
"""
from pathlib import Path
import argparse
import subprocess
import tempfile


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--executable',type=Path,default=Path(__file__).resolve().parents[1]/'build/optimize_image')
    args=ap.parse_args()
    executable=args.executable.expanduser().resolve()
    if not executable.is_file():
        ap.error('Build optimize_image first: cmake --build build --target optimize_image -j2')
    nx,ny=16,24
    W,H=55.0,75.0
    with tempfile.TemporaryDirectory(prefix='rune_1a_cpp_') as tmp:
        folder=Path(tmp)
        density=folder/'density.txt'
        dimension=32
        density.write_text(str(dimension)+'\n'+'\n'.join(' '.join(['1.0']*dimension) for _ in range(dimension))+'\n')
        out=folder/'result';out.mkdir()
        args=[str(executable),str(density),str(out),str(nx),str(ny),'0.3',str(W),str(H)]
        result=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if result.returncode != 0:
            raise RuntimeError('C++ optical geometry smoke failed:\n'+result.stdout[-5000:])
        verts=[]
        for line in (out/'optimized_surface.obj').open():
            if line.startswith('v '):
                verts.append([float(x) for x in line.split()[1:4]])
        if len(verts)!=nx*ny:
            raise AssertionError(f'Incorrect mesh vertex count {len(verts)}')
        x=[v[0] for v in verts];y=[v[1] for v in verts]
        expected=(W/nx,W*(1-1/nx),H/ny,H*(1-1/ny))
        observed=(min(x),max(x),min(y),max(y))
        if any(abs(a-b)>0.0001 for a,b in zip(observed,expected)):
            raise AssertionError(f'C++ generated incorrect geometry: {observed} != {expected}')
        if 'Projection screen distance (m): 0.3' not in result.stdout:
            raise AssertionError('Distance reporting not found in optimizer stdout')
        print('PASS: C++ build uses 55.0 x 75.0 mm aperture and 0.3 m screen distance; exported OBJ is correct.')
        print('Source mesh XY bounds (mm):',observed)


if __name__=='__main__':main()
