"""Update 1C: exact flux parity, analytic gradients, surface optimization and guards."""
import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch
    from optics.flux_render import render_flux
    from optics.differentiable_flux import render_flux_torch, overlap_area
    from optics.flux_numba import rasterize
    from optics.flux_refiner import build_flux_refiner
except ImportError:
    raise  # 1C cannot be marked tested if dependencies are missing


def mesh(nx=8,ny=9,tilt=0.00016):
    w,h=.0635,.0889
    vertices=[];faces=[]
    for j in range(ny):
        for i in range(nx):
            x=w*(.08+.84*i/(nx-1)); y=h*(.08+.84*j/(ny-1))
            vertices.append((x,y,.003+tilt*(i/(nx-1))**2))
    for j in range(ny-1):
        for i in range(nx-1):
            a=j*nx+i;b=a+1;c=a+nx;d=c+1
            faces += [(a,b,c),(c,b,d)]
    return np.array(vertices),np.array(faces,dtype=np.int64)


class TestFlux1C(unittest.TestCase):
    def test_exact_numpy_torch_and_numba_parity(self):
        v,f=mesh()
        reference=render_flux(v,f,distance_m=.3,width_m=.0635,height_m=.0889,
                              columns=32,rows=32)
        for backend in ('numba','torch'):
            with self.subTest(backend=backend):
                vertices=torch.tensor(v,dtype=torch.float64,requires_grad=True)
                res=render_flux_torch(vertices,torch.as_tensor(f),
                    distance_m=.3,width_m=.0635,height_m=.0889,
                    columns=32,rows=32,face_batch_size=32,backend=backend,
                    checkpoint=True)
                np.testing.assert_allclose(res['image'].detach().numpy(),reference.image,
                                           rtol=1e-9,atol=1e-12)
                self.assertAlmostEqual(float(res['captured_fraction'].detach()),
                                       reference.captured_fraction,places=10)

    def test_overlap_gradient_against_finite_difference(self):
        t=torch.tensor([[[1.3,1.2],[2.8,1.15],[1.18,3.22]]],
                       dtype=torch.float64,requires_grad=True)
        w=torch.as_tensor(np.random.default_rng(42).random((7,7)),dtype=torch.float64)
        value=(rasterize(t,torch.ones(1,dtype=torch.float64),7,7)*w).sum()
        gradient=torch.autograd.grad(value,t)[0].reshape(-1)
        epsilon=1e-5
        for idx in range(6):
            with torch.no_grad():
                positive=t.clone();negative=t.clone()
                positive.view(-1)[idx]+=epsilon
                negative.view(-1)[idx]-=epsilon
            plus=(rasterize(positive,torch.ones(1,dtype=torch.float64),7,7)*w).sum()
            minus=(rasterize(negative,torch.ones(1,dtype=torch.float64),7,7)*w).sum()
            fd=(plus-minus)/(2*epsilon)
            self.assertAlmostEqual(float(fd),float(gradient[idx]),delta=2e-6)

    def test_height_gradient_torch_equals_numba(self):
        v,f=mesh()
        s=torch.tensor(v,dtype=torch.float64,requires_grad=True)
        torch.manual_seed(17)
        weights=torch.rand(32,32,dtype=torch.double)
        grad=[]
        for backend in ('numba','torch'):
            pred=render_flux_torch(s,torch.as_tensor(f),distance_m=.3,
                width_m=.0635,height_m=.0889,columns=32,rows=32,
                face_batch_size=32,backend=backend)['image']
            g=torch.autograd.grad((pred*weights).sum(),s)[0]
            grad.append(g)
        # 1C optimizes *heights only*. Torch optionally propagates source XY
        # area derivatives; the compiled backend intentionally treats XY fixed.
        torch.testing.assert_close(grad[0][:,2],grad[1][:,2],atol=1e-6,rtol=1e-5)

    def test_true_surface_optimization_improves_exact_loss(self):
        from adaptive_refinement_optimizer import minimize_adaptive
        nx,ny=8,9
        v,f=mesh(nx,ny)
        density=np.ones((16,16)); density[4:12,7:9]=2.0
        args=SimpleNamespace(seed=7,precision='float64',rows=ny,columns=nx,
            face_samples=0,correction_mode='full',control_columns=None,control_rows=None,
            max_delta_um=10.,face_batch_size=64,samples_per_face=9,checkpoint=True,
            detector_pixels=32,training_sigma=0,distance=.3,width_m=.0635,
            height_m=.0889,n_glass=1.4585,flux_face_batch_size=64,
            flux_pixel_batch_size=4096,flux_max_cells_per_face=16384,
            flux_backend='numba',flux_feature_weight=2.0,flux_background_weight=0.5,
            edge_weight=1.,trust_weight=.025,smoothness_weight=.05,loss_weight=.25)
        _,p,c,o,r,_,_=build_flux_refiner(args,v,f,density,v[:,2])
        start=float(o(c())[0].detach()); p.grad=None
        result=minimize_adaptive(torch,p,lambda:o(c()),max_iterations=3,
            initial_step=.02,min_step=1e-6,backtracks=4,patience=3,
            min_height_step_um=0,gradient_tolerance=0,heights_fn=c)
        self.assertLess(result['best_loss'],start)
        self.assertGreaterEqual(result['accepted_steps'],1)
        self.assertGreater(float(r(c())[2]),0.95)

    def test_pixel_boundary_and_invalid_geometry(self):
        t=torch.tensor([[[0.,0.],[1.,0.],[0.,1.]]],dtype=torch.double)
        p=overlap_area(t,torch.tensor([0.]),torch.tensor([0.]))
        self.assertAlmostEqual(float(p[0]),.5,places=12)
        v,f=mesh()
        v[:,2]=.4
        with self.assertRaises(ValueError):
            render_flux_torch(torch.tensor(v,dtype=torch.double),torch.as_tensor(f),
              distance_m=.3,width_m=.0635,height_m=.0889,
              columns=32,rows=32,backend='numba')


if __name__=='__main__':unittest.main()
