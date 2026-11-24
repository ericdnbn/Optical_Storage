"""V3: OT-free physically valid XYZ geometry and deterministic flux gradients."""
import ast
from pathlib import Path
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from optics.ot_free_initialization import _neumann_poisson, make_height_seeds
from experiments.ot_free_xyz.optimize import (
    build_plate, mesh_is_watertight, rectangular_mesh,
    build_xyz_objective, independent_flux, optimize,
)
from experiments.ot_free_xyz.v3 import parser,configure_geometry,target_on_detector,validate_geometry


def args():
    return configure_geometry(parser().parse_args([
        '--target','dummy.png','--output-dir','dummy', '--columns','7','--rows','9',
        '--detector-columns','16','--detector-rows','22']))


def target():
    y,x=np.indices((22,16));return .01+3*np.exp(-((x-6)**2+(y-11)**2)/16)


def seed_mesh(a):
    grid,f=rectangular_mesh(a.columns,a.rows,a.source_width_m,a.source_height_m)
    grid[:,0]+=a.x_offset_m;grid[:,1]+=a.y_offset_m
    z=make_height_seeds(target(),columns=a.columns,rows=a.rows,
        width_m=a.source_width_m,height_m=a.source_height_m,
        distance_m=a.distance_m,n_glass=a.n_glass)['poisson']
    return np.column_stack([grid,z.ravel()]),f


class OTFreeXYZCore(unittest.TestCase):
    def test_seven_nonflat_methods_and_neumann(self):
        a=args()
        options=make_height_seeds(target(),columns=a.columns,rows=a.rows,
            width_m=a.source_width_m,height_m=a.source_height_m,
            distance_m=a.distance_m,n_glass=a.n_glass)
        self.assertEqual(set(options)-{'flat'},set((
            'poisson','poisson_inverted','multiscale_poisson','heightmap',
            'lowpass_heightmap','fourier_low_frequency','quadratic_freeform')))
        self.assertNotIn('heightmap_inverted',options)
        for k,z in options.items():
            self.assertEqual(z.shape,(9,7));self.assertTrue(np.isfinite(z).all())
        rhs=np.cos(np.linspace(-1,1,9))[:,None]*np.cos(np.linspace(-1,1,7))[None,:]
        self.assertGreater(np.ptp(_neumann_poisson(rhs,.01,.02)),0)

    def test_no_transport_imports_in_ot_free_generation(self):
        import experiments.ot_free_xyz.v3 as v3
        import optics.ot_free_initialization as init
        for module in (v3,init):
            tree=ast.parse(Path(module.__file__).read_text())
            imported=[a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names]
            imported += [n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
            self.assertFalse(any('ot_grid' in str(x) or 'ot_map' in str(x)
                                 or 'surface_optimization' in str(x) for x in imported))

    def test_normalized_xyz_correction_and_exact_flux_parity(self):
        from optics.paper_flux_xy import xy_flux_image
        a=args();v,f=seed_mesh(a)
        params,coords,objective=build_xyz_objective(v,f,target(),a)
        with torch.no_grad():
            params[0,3,3]=.11;params[1,4,3]=-.13;params[2,3,3]=.17
        moved=coords()
        img,_,weights,_=xy_flux_image(moved,torch.as_tensor(f),
            distance_m=a.distance_m,width_m=a.width_m,height_m=a.height_m,
            n_glass=a.n_glass,columns=a.detector_columns,rows=a.detector_rows)
        img=img*(a.width_m*a.height_m/(a.source_width_m*a.source_height_m))
        independent=independent_flux(moved.detach().numpy(),f,pixels=None,
            width_m=a.width_m,height_m=a.height_m,distance_m=a.distance_m,n_glass=a.n_glass,
            detector_columns=a.detector_columns,detector_rows=a.detector_rows)
        np.testing.assert_allclose(img.detach().numpy(),independent.image,rtol=3e-8,atol=3e-10)
        self.assertAlmostEqual(float(weights.detach().sum())*a.width_m*a.height_m/(a.source_width_m*a.source_height_m),1.,places=8)
        validate_geometry(moved.detach().numpy(),f,a)
        loss,_=objective();loss.backward()
        for k in range(3):self.assertGreater(float(params.grad[k].abs().max()),1e-13)
        for k in range(3):
            index=int(torch.argmax(params.grad[k].abs()));j,i=divmod(index,a.columns)
            base=float(params[k,j,i].detach());eps=1e-4
            with torch.no_grad():
                params[k,j,i]=base+eps;up=float(objective()[0]);
                params[k,j,i]=base-eps;down=float(objective()[0]);
                params[k,j,i]=base
            finite=(up-down)/(2*eps)
            grad=float(params.grad[k,j,i].detach())
            self.assertAlmostEqual(grad,finite,delta=max(2e-4,abs(grad)*.15))

    def test_full_thirty_steps_and_watertight_plate(self):
        a=args();v,f=seed_mesh(a)
        observed=[]
        best,history=optimize(v,f,target(),a,force_full_steps=True,
            validate_candidate=validate_geometry,
            snapshot=lambda step,verts:observed.append(step))
        self.assertEqual(history['attempted_steps'],30)
        self.assertEqual(len(history['history']),30)
        self.assertTrue(all('rejection_counts' in row and 'xyz_gradient_l2' in row
            and 'last_candidate_loss' in row and 'accepted_direction' in row
            for row in history['history']))
        self.assertTrue(all(len(row['xyz_gradient_peak'])==3 for row in history['history']))
        self.assertTrue(all(row['accepted_direction'] in ('XYZ','XY','Z','none')
            for row in history['history']))
        self.assertEqual(observed,[10,20,30])
        self.assertGreater(float(np.max(abs(best[:,:2]-v[:,:2]))),0)
        self.assertGreater(float(np.max(abs(best[:,2]-v[:,2]))),0)
        pv,pf=build_plate(best,f,a.columns,a.rows)
        self.assertTrue(mesh_is_watertight(pf))
        self.assertEqual(len(pv),2*len(v))

    def test_anisotropic_lens_is_nonflat_and_bounded(self):
        yy,xx=np.mgrid[0:352,0:256]
        target=np.full((352,256),.00001,dtype=float)
        target[((xx-128)/37)**2+((yy-176)/48)**2<1]=1.
        seeds=make_height_seeds(target,columns=256,rows=352,
            width_m=.0635,height_m=.0889,distance_m=.3,n_glass=1.4585,
            backing_m=.003,max_sag_um=250,max_slope=.12,lens_sag_cap_um=4000.)
        self.assertGreater(float(np.ptp(seeds['quadratic_freeform'])),.0007)
        self.assertLessEqual(float(np.ptp(seeds['quadratic_freeform'])),.004001)
        self.assertGreaterEqual(float(np.min(seeds['quadratic_freeform'])),.003-1e-12)
        gy,gx=np.gradient(seeds['quadratic_freeform'],.0889/351,.0635/255)
        self.assertLessEqual(float(np.max(np.hypot(gx,gy))),.12001)

    def test_bad_geometry_and_zero_source_rejected(self):
        a=args();v,f=seed_mesh(a)
        v[0,2]=0
        with self.assertRaises(ValueError):validate_geometry(v,f,a)
        with self.assertRaises(ValueError):make_height_seeds(np.zeros((22,16)),columns=7,rows=9,
            width_m=.0635,height_m=.0889,distance_m=.3,n_glass=1.4585)

if __name__=='__main__':unittest.main()
