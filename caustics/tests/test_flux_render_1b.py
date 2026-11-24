"""Update 1B: analytical flux accounting and independent ray-tracer parity."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from optics.flux_render import render_flux, FluxGeometryError


def regular_grid(columns=7, rows=9, width=.0635, height=.0889, slope=0.0):
    vertices=np.array([[i*width/(columns-1),j*height/(rows-1),
                        .003+slope*(i*width/(columns-1))]
                       for j in range(rows) for i in range(columns)],dtype=float)
    triangles=[]
    for j in range(rows-1):
        for i in range(columns-1):
            a=j*columns+i; b=a+1; c=a+columns; d=c+1
            triangles.extend([(a,b,d),(a,d,c)])
    return vertices,np.asarray(triangles,dtype=np.int64)


def write_fixture(folder:Path, vertices:np.ndarray, faces:np.ndarray, width=.0635, height=.0889):
    n=len(vertices)
    # Surface and the 2*N-vertex plate are written in millimeters; each top
    # face is paired with a reversed bottom face, matching Rune mesh exporter.
    surface=folder/'optimized_surface.obj'
    plate=folder/'optimized_plate.obj'
    with surface.open('w') as stream:
        for x,y,z in vertices:
            stream.write(f'v {x*1000:.12f} {y*1000:.12f} {(z-.003)*1000:.12f}\n')
        for tri in faces:
            stream.write('f '+' '.join(str(i+1) for i in tri)+'\n')
    with plate.open('w') as stream:
        for x,y,z in vertices:
            stream.write(f'v {x*1000:.12f} {y*1000:.12f} {z*1000:.12f}\n')
        for x,y,z in vertices:
            stream.write(f'v {x*1000:.12f} {y*1000:.12f} 0.0\n')
        for a,b,c in faces:
            stream.write(f'f {a+1} {b+1} {c+1}\n')
            stream.write(f'f {c+n+1} {b+n+1} {a+n+1}\n')
    density=folder/'density.txt'
    dimension=32
    density.write_text(str(dimension)+'\n'+'\n'.join(' '.join(['1.0']*dimension) for _ in range(dimension))+'\n')
    return surface,plate,density


class TestProjectedTriangleFlux(unittest.TestCase):
    def test_flat_grid_uniform_and_conservative(self):
        v,f=regular_grid()
        r=render_flux(v,f,distance_m=.3,width_m=.0635,height_m=.0889,columns=32,rows=48)
        self.assertEqual(r.image.shape,(48,32))
        np.testing.assert_allclose(r.image,np.full((48,32),1/(48*32)),rtol=0,atol=5e-14)
        self.assertAlmostEqual(r.captured_fraction,1,places=12)
        self.assertAlmostEqual(r.valid_fraction,1,places=12)
        self.assertEqual(r.invalid_fraction,0)

    def test_reference_mesh_deliberate_inner_margins_are_valid(self):
        # C++ make_reference_surface_mesh deliberately starts at W/columns,
        # not at x=0. A flux renderer must accept the actual optical surface.
        nx, ny = 7, 9
        v, f = regular_grid(columns=nx, rows=ny)
        v[:, 0] = .0635/nx + (1-2/nx)*v[:, 0]
        v[:, 1] = .0889/ny + (1-2/ny)*v[:, 1]
        result = render_flux(v, f, distance_m=.3, width_m=.0635, height_m=.0889,
                             columns=32, rows=48)
        self.assertAlmostEqual(result.captured_fraction, 1.0, places=11)
        self.assertAlmostEqual(float(result.image[0, :].sum()), 0.0, places=12)
        self.assertAlmostEqual(float(result.image[-1, :].sum()), 0.0, places=12)

    def test_different_rectangular_detector_resolution(self):
        v,f=regular_grid()
        r=render_flux(v,f,distance_m=.3,width_m=.0635,height_m=.0889,columns=96,rows=128)
        self.assertEqual(r.image.shape,(128,96))
        self.assertAlmostEqual(r.image.sum(),1,places=11)

    def test_tilt_shifts_light_and_clips_without_losing_accounting(self):
        v,f=regular_grid(slope=.10)
        r=render_flux(v,f,distance_m=.3,width_m=.0635,height_m=.0889,columns=64,rows=64)
        self.assertAlmostEqual(r.valid_fraction,1,places=12)
        self.assertGreater(r.captured_fraction,0.5)
        self.assertLess(r.captured_fraction,1)
        self.assertAlmostEqual(r.captured_fraction+r.offscreen_fraction+r.invalid_fraction,1,places=10)
        self.assertGreater(r.clipped_facets,0)

    def test_mesh_dimension_mismatch_is_an_error(self):
        v,f=regular_grid()
        with self.assertRaisesRegex(FluxGeometryError,'Mesh XY exceeds'):
            render_flux(v,f,distance_m=.3,width_m=.05,height_m=.0889,columns=32,rows=32)

    def test_folded_face_is_an_error(self):
        v,f=regular_grid()
        f=f.copy();f[0]=f[0][::-1]
        with self.assertRaisesRegex(FluxGeometryError,'Folded'):
            render_flux(v,f,distance_m=.3,width_m=.0635,height_m=.0889,columns=32,rows=32)

    def test_projected_triangle_flux_agrees_with_monte_carlo(self):
        v,f=regular_grid(slope=.05)
        expected=render_flux(v,f,distance_m=.3,width_m=.0635,height_m=.0889,columns=32,rows=32)
        with tempfile.TemporaryDirectory() as td:
            dest=Path(td)
            surface,plate,density=write_fixture(dest,v,f)
            counts=dest/'mc_counts.npy'
            cmd=[sys.executable,str(ROOT/'forward_raytrace_image.py'),
                '--surface',str(surface),'--plate',str(plate),'--density',str(density),
                '--output',str(dest/'mc_comparison.png'),'--counts-npy',str(counts),
                '--rays','250000','--pixels','32','--distance','0.3','--seed','13',
                '--width-mm','63.5','--height-mm','88.9','--smooth-px','0']
            done=subprocess.run(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            self.assertEqual(done.returncode,0,done.stdout[-3500:])
            self.assertTrue(counts.is_file())
            hits=np.load(counts)
            self.assertEqual(hits.shape,(32,32))
            self.assertAlmostEqual(expected.captured_fraction,float(hits.sum()/250000),delta=.006)
            mc=hits/hits.sum(); fl=expected.image/expected.image.sum()
            # TV is deliberately noise-tolerant for a 250k ray Monte Carlo
            # test, but fails if the facet footprint or Snell sign is wrong.
            self.assertLess(0.5*np.abs(mc-fl).sum(),.05)
            self.assertGreater(np.corrcoef(mc.ravel(),fl.ravel())[0,1],.94)


if __name__=='__main__':
    unittest.main()
