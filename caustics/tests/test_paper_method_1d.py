"""Math and optical-gradient regression tests for isolated paper solver."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from optics.paper_flux_xy import xy_flux_image
from optics.paper_geometry import topology,signed_source_areas,weingarten_energy,geometric_barriers
from optics.continuous_power_ot import ContinuousPowerTransport
from optics.flux_render import render_flux
from tools.paper_method_1d import grid_faces,flat_mesh,rebin_mass,parse_stages,generate_target,boundary_restricted_mask,closed_plate

class PaperMethod1D(unittest.TestCase):
    def setUp(self):
        self.rows=3;self.cols=4
        self.width=.0635;self.height=.0889
        self.vertices=flat_mesh(self.rows,self.cols,self.width,self.height,.004)
        self.faces=grid_faces(self.rows,self.cols)
        self.ft=torch.as_tensor(self.faces,dtype=torch.long)

    def test_xy_and_z_coordinates_have_correct_exact_flux_gradients(self):
        v=self.vertices.copy()
        center=(v[:,0]/self.width-.5)
        v[:,2]+=.00035*center**2 + .00025*v[:,1]/self.height
        theta=torch.tensor(v,dtype=torch.float64,requires_grad=True)
        img,footprints,phi,_=xy_flux_image(theta,self.ft,distance_m=.3,width_m=self.width,
                     height_m=self.height,n_glass=1.4585,columns=16,rows=16)
        mask=torch.linspace(0.1,2.,16,dtype=torch.float64)[None,:].expand(16,16)
        loss=(img*mask).sum()
        grad=torch.autograd.grad(loss,theta)[0].detach().numpy()
        ix=5 # interior x/y vertex
        def f(x):
            with torch.no_grad():
                a=torch.from_numpy(x)
                out=xy_flux_image(a,self.ft,distance_m=.3,width_m=self.width,height_m=self.height,
                     n_glass=1.4585,columns=16,rows=16)[0]
                return float((out*mask).sum())
        for component in (0,1,2):
            eps=1e-7 if component!=2 else 1e-8
            vp=v.copy();vm=v.copy();vp[ix,component]+=eps;vm[ix,component]-=eps
            finite=(f(vp)-f(vm))/(2*eps)
            self.assertAlmostEqual(float(grad[ix,component]),float(finite),delta=max(5e-4,abs(finite)*3e-3))

    def test_forward_matches_independent_1b_for_xy_moved_mesh(self):
        v=self.vertices.copy();v[5,0]+=0.0001;v[5,1]-=0.0001;v[5,2]+=.0003
        with torch.no_grad():
            current=xy_flux_image(torch.tensor(v),self.ft,distance_m=.3,width_m=self.width,
                 height_m=self.height,n_glass=1.4585,columns=16,rows=16)[0].numpy()
        reference=render_flux(v,self.faces,distance_m=.3,width_m=self.width,height_m=self.height,
                 n_glass=1.4585,columns=16,rows=16)
        np.testing.assert_allclose(current,reference.image,atol=2e-13,rtol=1e-10)
        self.assertAlmostEqual(float(current.sum()),1.,places=10)

    def test_weingarten_variables_and_barriers_have_finite_gradients(self):
        xyz=torch.tensor(self.vertices,dtype=torch.float64,requires_grad=True)
        mat=torch.zeros((len(self.faces),3),dtype=torch.float64,requires_grad=True)
        neighbors,a,b=topology(self.faces,len(self.vertices))
        reg,terms=weingarten_energy(xyz,self.ft,mat,neighbors,a,b,
            nu=.5,scale_length=self.height,width_m=self.width,height_m=self.height)
        bar,limits=geometric_barriers(xyz,self.ft,signed_source_areas(xyz.detach(),self.ft,self.width,self.height),
            width_m=self.width,height_m=self.height,n_glass=1.4585)
        grads=torch.autograd.grad(reg+1e-8*bar,(xyz,mat))
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertGreater(float(limits['min_area'].detach()),0.)
        self.assertGreater(float(limits['min_snell_radicand'].detach()),0.)

    def test_power_ot_per_face_and_fractional_target_mass(self):
        site=np.array([[.25,.5],[.75,.5]])
        mass=np.array([.3,.7]);target=np.ones((4,4))
        sol=ContinuousPowerTransport(site,mass,target).solve(maxiter=80,l1_tolerance=1e-6)
        self.assertTrue(sol.converged)
        np.testing.assert_allclose(sol.masses,mass,atol=1e-6)
        np.testing.assert_allclose(sol.centroids,[[.15,.5],[.65,.5]],atol=1e-6)

    def test_stage_and_boundary_contracts(self):
        self.assertEqual(parse_stages('3x3:16,5x5:16'),[(3,3,16),(5,5,16)])
        with self.assertRaises(ValueError):parse_stages('5x5:16,3x3:16')
        mask=boundary_restricted_mask(4,5)
        self.assertTrue(mask[6,0] and mask[6,1])
        self.assertFalse(mask[0,0] or mask[0,1])
        np.testing.assert_allclose(rebin_mass(np.ones((12,8)),7,5).sum(),1.,atol=1e-13)
        solid,facets=closed_plate(self.vertices,self.faces,self.rows,self.cols)
        self.assertEqual(len(solid),2*len(self.vertices))
        counts={}
        for f in facets:
            for i,j in ((f[0],f[1]),(f[1],f[2]),(f[2],f[0])):
                edge=tuple(sorted((i,j)));counts[edge]=counts.get(edge,0)+1
        self.assertTrue(all(x==2 for x in counts.values()))

if __name__=='__main__':unittest.main()
