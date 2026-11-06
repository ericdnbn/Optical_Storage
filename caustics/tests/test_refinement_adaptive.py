"""Small CPU-only regression tests for line search and numeric gradients."""
import unittest
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptive_refinement_optimizer import check_gradients, minimize_adaptive
from render_guided_refinement import build_refiner


class AdaptiveOptimizerTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch not available')
        self.torch = torch

    def test_adaptive_finds_tiny_descent_step_when_fixed_adam_overshoots(self):
        t=self.torch
        p=t.nn.Parameter(t.tensor([0.],dtype=t.float64))
        def objective():
            loss=(p[0]-1e-4).square()
            return loss, {'pixel':loss}
        check=check_gradients(t,p,objective,probes=1,epsilon=1e-6)
        self.assertLess(check['max_relative_error'],1e-7)
        result=minimize_adaptive(t,p,objective,max_iterations=100,
            initial_step=.03,min_step=1e-9,backtracks=18,
            patience=12,relative_tolerance=1e-12,min_height_step_um=0,
            heights_fn=lambda: p*1e-5)
        self.assertGreater(result['accepted_steps'],0)
        self.assertLess(result['best_loss'],result['initial_loss']*0.05)
        self.assertAlmostEqual(float(p.detach()[0]),1e-4,delta=3e-5)
        self.assertGreater(result['history'][0]['trial_evaluations'],1)
        self.assertTrue(all(row['best_loss'] <= result['initial_loss'] for row in result['history']))

    def test_early_stopping_when_gradient_is_zero(self):
        t=self.torch
        p=t.nn.Parameter(t.tensor([0.],dtype=t.float64))
        def objective():
            loss=p.square().sum()
            return loss, {'pixel':loss}
        result=minimize_adaptive(t,p,objective,max_iterations=200)
        self.assertEqual(result['stopping_reason'],'gradient_norm_below_tolerance')
        self.assertEqual(result['attempted_iterations'],0)

    def test_backtracks_on_stiff_loss_and_preserves_monotone_best(self):
        t=self.torch
        p=t.nn.Parameter(t.tensor([0.,0.],dtype=t.float64))
        def objective():
            loss=(1000*p[0]-0.001).square() + (p[1]-.1).square()
            return loss, {'pixel':loss}
        result=minimize_adaptive(t,p,objective,max_iterations=30,
            initial_step=.1,min_step=1e-10,backtracks=20,patience=8,
            relative_tolerance=1e-12,min_height_step_um=0)
        self.assertGreater(result['accepted_steps'],0)
        self.assertLess(result['best_loss'],result['initial_loss'])
        bests=[item['best_loss'] for item in result['history']]
        self.assertTrue(all(a>=b for a,b in zip(bests,bests[1:])))

    def test_small_real_renderer_gradients_finite_and_diagnostic(self):
        t=self.torch
        cols, rows=8, 10
        xs=np.linspace(0,.0635,cols); ys=np.linspace(0,.0889,rows)
        xx, yy = np.meshgrid(xs, ys)
        z=.003 + .005*xx
        v=np.stack([xx,yy,z],axis=-1).reshape(-1,3)
        faces=[]
        for r in range(rows-1):
            for c in range(cols-1):
                a=r*cols+c; b=a+1; d=a+cols; e=d+1
                faces.extend([(a,b,d),(d,b,e)])
        a=SimpleNamespace(rows=rows,columns=cols,detector_pixels=128,seed=7,
            face_samples=0,correction_mode='full',control_rows=None,control_columns=None,
            max_delta_um=10.,face_batch_size=128,samples_per_face=4,
            n_glass=1.4585,distance=1.5,width_m=.0635,height_m=.0889,
            checkpoint=False,training_sigma=0.,edge_weight=1.,
            trust_weight=.025,smoothness_weight=.05,loss_weight=.25,
            precision='float64')
        _, params, corrected, objective, _, _, _=build_refiner(a,v,np.array(faces),
                                                             np.ones((16,16)),v[:,2])
        def wrapped():return objective(corrected())
        check=check_gradients(t,params,wrapped,probes=1,epsilon=1e-5)
        self.assertTrue(np.isfinite(check['max_relative_error']))
        result=minimize_adaptive(t,params,wrapped,max_iterations=3,initial_step=.001,
               min_step=1e-8,backtracks=12,patience=3,
               heights_fn=corrected,min_height_step_um=0)
        self.assertLessEqual(result['best_loss'],result['initial_loss'])
        self.assertTrue(np.isfinite(result['best_loss']))
        self.assertGreaterEqual(result['attempted_iterations'],1)

if __name__=='__main__': unittest.main()
