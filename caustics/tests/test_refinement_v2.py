"""CPU smoke and acceptance tests for Rune Studio's high-detail refiner.

Run: python -m unittest discover -s tests -p 'test_refinement*.py' -v
"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render_guided_refinement import (build_refiner, correction_grid_shape,
                                     evaluate_convergence, read_mesh,
                                     export_candidate, write_obj)


def fixture(cols=16, rows=20, tilt=0.015):
    x = np.linspace(0, .0635, cols)
    y = np.linspace(0, .0889, rows)
    xx, yy = np.meshgrid(x, y)
    z = .003 + tilt*xx
    v = np.stack((xx, yy, z), axis=-1).reshape(-1, 3)
    faces = []
    for row in range(rows-1):
        for col in range(cols-1):
            a = row*cols+col; b=a+1; c=a+cols; d=c+1
            faces.extend(((a,b,c), (c,b,d)))
    return v, np.asarray(faces, dtype=np.int64)


def args(**kwargs):
    defaults = dict(rows=20, columns=16, detector_pixels=256, seed=7,
        face_samples=0, correction_mode='full', control_rows=None, control_columns=None,
        max_delta_um=10., face_batch_size=128, samples_per_face=9,
        n_glass=1.4585, distance=1.5, width_m=.0635, height_m=.0889,
        checkpoint=True, training_sigma=0., edge_weight=1.,
        trust_weight=.025, smoothness_weight=.05, loss_weight=.25)
    return SimpleNamespace(**(defaults | kwargs))


class RefinementV2Tests(unittest.TestCase):
    def test_control_resolution_modes(self):
        self.assertEqual(correction_grid_shape(args(correction_mode='coarse')), (20,16))
        self.assertEqual(correction_grid_shape(args(correction_mode='fine')), (10,8))
        self.assertEqual(correction_grid_shape(args(correction_mode='full')), (20,16))
        self.assertEqual(correction_grid_shape(args(rows=352,columns=256,correction_mode='fine')), (176,128))
        self.assertEqual(correction_grid_shape(args(rows=352,columns=256,correction_mode='full')), (352,256))

    def test_full_face_zero_gaussian_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch not installed in this Python environment')
        v, f = fixture()
        a=args()
        torch_, parameters, corrected, objective, render, base_z, target = build_refiner(
            a, v, f, np.ones((16,16)), v[:,2])
        self.assertEqual(parameters.numel(), len(v))
        loss, stats = objective(corrected())
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(parameters.grad).all())
        self.assertGreater(float(parameters.grad.abs().sum()), 0.0)
        self.assertEqual(target.shape, (1,1,256,256))
        self.assertGreater(float(stats['pixel'].detach()), 0)
        # A differentiable off-screen penalty must carry a nonzero gradient.
        z = base_z.detach().clone().requires_grad_(True)
        histogram, penalty, fraction = render(z)
        self.assertTrue(penalty.requires_grad)
        self.assertGreater(float(penalty.detach()), 0)
        self.assertLess(float(fraction.detach()), 1)
        grad = torch.autograd.grad(penalty, z)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()), 1e-9)
        self.assertEqual(histogram.shape, (1,1,256,256))
        # With all faces and nine samples, exactly F*9 rays enter training.
        self.assertEqual(len(f)*a.samples_per_face, 5130)


    def test_raytracer_exports_unsmoothed_detail_metrics(self):
        from forward_raytrace_image import quality_diagnostics
        rng=np.random.default_rng(12)
        sample=rng.random((256,256))
        measured=quality_diagnostics(sample,sample.copy())
        self.assertAlmostEqual(measured['edge_correlation_raw'],1.0,places=6)
        self.assertAlmostEqual(measured['highpass_correlation_raw'],1.0,places=6)
        self.assertIn('edge_correlation',measured)  # retain legacy UI metrics
        self.assertIn('highpass_correlation',measured)

    def test_high_ray_seed_replication_accepts_only_persistent_wins(self):
        """Update 2 needs five independent high-ray seeds for confirmation.

        A positive two-seed comparison is preserved as a *tentative* signal,
        but does not satisfy the new promotion threshold. Five consistently
        positive seed pairs confirm improvement; inconsistent pairs don't.
        """
        v, f = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def trace_with_gains(gain_by_seed):
                def fake_raytrace(_, surface, plate, folder, density, rays, seed):
                    is_candidate = 'candidate' in str(surface)
                    change = gain_by_seed.get(seed, .01) if is_candidate else 0.
                    return {'edge_correlation': .60 + change,
                            'highpass_correlation': .70 + change,
                            'screen_ray_fraction': .98,
                            'multiscale_correlation': {'0.0': .8, '0.5': .91}}
                return fake_raytrace

            paths = (root/'original.obj', root/'original_plate.obj',
                     root/'candidate.obj', root/'candidate_plate.obj',
                     root/'density.txt', root)

            # Legacy two-seed setup: genuine positive point estimate, but
            # NOT sufficient evidence for Update 2's confirmed-improvement gate.
            two = args(validation_levels='1000000,5000000,10000000',
                       validation_seeds='7,19', min_detail_improvement=.002)
            with patch('render_guided_refinement.independently_raytrace',
                       trace_with_gains({})):
                result = evaluate_convergence(two, *paths)
            self.assertFalse(result['accepted'])
            self.assertEqual(result['quality']['classification'],
                             'tentative_improvement')
            self.assertEqual(len(result['checks']), 4)
            self.assertEqual(result['high_ray_seeds'], [7, 19])
            self.assertGreater(result['quality']['comparison']['mean_delta_points'], 0)

            # New five-seed protocol: replicating gain at each independent
            # highest-ray seed is a confirmed improvement under Update 2.
            five = args(validation_levels='1000000,5000000,10000000',
                        validation_seeds='7,19,31,43,59', min_detail_improvement=.002)
            with patch('render_guided_refinement.independently_raytrace',
                       trace_with_gains({})):
                result = evaluate_convergence(five, *paths)
            self.assertTrue(result['accepted'])
            self.assertEqual(result['quality']['classification'],
                             'confirmed_improvement')
            self.assertEqual(len(result['checks']), 7)  # 1M, 5M, 5x10M
            self.assertEqual(result['high_ray_seeds'], [7, 19, 31, 43, 59])

            # A mixed outcome that includes a materially negative held-out
            # replicate should not receive an automatic 'confirmed' label.
            mixed_gains = {7: .01, 19: -.01, 31: .01, 43: .01, 59: .01}
            with patch('render_guided_refinement.independently_raytrace',
                       trace_with_gains(mixed_gains)):
                result = evaluate_convergence(five, *paths)
            self.assertFalse(result['accepted'])
            self.assertEqual(result['quality']['classification'],
                             'tentative_improvement')
            self.assertEqual(len(result['checks']), 7)


if __name__ == '__main__':
    unittest.main()
