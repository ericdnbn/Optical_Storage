"""Run from caustics root: python -m unittest discover -s tests -p test_refinement_export.py
Tests only geometry export (no Ceres, Torch or optical rays required).
"""
import os
import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render_guided_refinement import export_candidate, read_mesh, write_obj


class RefinementMeshExportTests(unittest.TestCase):
    def test_optical_topology_and_minimum_backing(self):
        cols, rows = 12, 16
        x = np.linspace(0.0005, 0.063, cols)
        y = np.linspace(0.0006, 0.0883, rows)
        xx, yy = np.meshgrid(x, y)
        z = 0.0001*np.sin(2*np.pi*xx/.0635)*np.sin(2*np.pi*yy/.0889)
        src = np.stack([xx, yy, z], axis=-1).reshape(-1,3)
        faces = []
        for r in range(rows-1):
            for c in range(cols-1):
                a=r*cols+c; b=a+1; k=a+cols; d=k+1
                faces += [(a,b,k),(k,b,d)]
        faces=np.asarray(faces,dtype=np.int64)
        top = src.copy(); top[:,2] = .003+(z.flatten()-z.min())
        bottom = src.copy();bottom[:,2]=0
        plate = np.concatenate((top,bottom))
        pf=[]
        n=len(src)
        for f in faces:
            pf.append(tuple(f));pf.append(tuple(n+f[::-1]))
        edge=[]
        for c in range(cols):edge.append(c)
        for r in range(1,rows):edge.append(r*cols+cols-1)
        for c in range(cols-2,-1,-1):edge.append((rows-1)*cols+c)
        for r in range(rows-2,0,-1):edge.append(r*cols)
        for i, a in enumerate(edge):
            b=edge[(i+1)%len(edge)]
            pf.extend([(a,n+a,b),(b,n+a,n+b)])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=root/'surface.obj'; b=root/'plate.obj'; out=root/'candidate'
            write_obj(a,src,faces);write_obj(b,plate,np.asarray(pf))
            export_candidate(a,b,z.flatten()+1e-6*np.sin(np.arange(n)),out,cols,rows)
            result, result_f=read_mesh(out/'refined_surface.obj')
            result_plate, result_pf=read_mesh(out/'refined_plate.obj')
            self.assertTrue(np.array_equal(result_f,faces))
            self.assertTrue(np.array_equal(result_pf,np.asarray(pf)))
            self.assertGreaterEqual(result_plate[:n,2].min(),0.003-1e-8)
            self.assertTrue(np.allclose(result_plate[n:,2],0))
            self.assertEqual((out/'refined_plate.stl').stat().st_size,84+50*len(pf))
            # The original input mesh is never overwritten.
            original,_ = read_mesh(a)
            self.assertTrue(np.allclose(original,src))


if __name__=='__main__':unittest.main()
