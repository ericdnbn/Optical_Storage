"""Focused OT-independent V5 regression tests (no production file mutations)."""
import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from experiments.ot_free_xyz.v5_objectives import (
    DUAL_VERSION,DUAL_WEIGHTS,score_dual_from_v4,training_terms)
from experiments.ot_free_xyz.v5_optimizer import (
    basis_surfaces,lens_polynomial_basis,hard_geometry,optimize_xyz,fit_basis)
from experiments.ot_free_xyz.optimize import rectangular_mesh
from experiments.ot_free_xyz.benchmark_v5 import parser


def args(rows=8,cols=6):
    return SimpleNamespace(rows=rows,columns=cols,source_width_m=.0635,
        source_height_m=.0889,width_m=.0635,height_m=.0889,
        distance_m=.30,n_glass=1.4585,backing_mm=3.,
        physical_slope_limit=.65,trust_window=10,local_xy_pitch=.35,
        local_z_um=10.,learning_rate=.04,backtracks=6,
        xy_update_scale=12.,z_update_scale=8.,shape_weight=.0005,
        smooth_weight=.0001,edge_weight=.1,background_weight=.35,
        capture_weight=2.,edge_corr_weight=.5,raw_corr_weight=.4,
        detail_corr_weight=.2,offscreen_weight=1.,
        detector_columns=20,detector_rows=20,save_every=5,
        coefficient_regularization=.0002)


class V5Tests(unittest.TestCase):
    def test_weights_explicit_two_groups_and_three_versions(self):
        self.assertAlmostEqual(sum(DUAL_WEIGHTS.values()),1.)
        self.assertAlmostEqual(DUAL_WEIGHTS['edge']+DUAL_WEIGHTS['highpass'],.3)
        self.assertAlmostEqual(sum(DUAL_WEIGHTS[k] for k in
            ('raw','distribution','bright_delivery','background')),.7)
        d=score_dual_from_v4(dict(edge=.8,raw=.6,highpass=.75,
            capture=.999,tv_distance=.45,background_excess_incident_fraction=.45,
            bright_feature_flux_incident_fraction=.3,
            bright_feature_target_flux_fraction=.76))
        self.assertEqual(d['index_version'],DUAL_VERSION)
        self.assertTrue(0<d['index']<100)
        self.assertAlmostEqual(d['index'],.3*d['structure_score']+.7*d['photometric_score'])
        self.assertAlmostEqual(d['bright_delivery_ratio'],.3/.76)
    def test_more_bright_light_improves_new_index_even_if_correlations_same(self):
        base=dict(edge=.7,raw=.6,highpass=.5,capture=1.,tv_distance=.4,
            background_excess_incident_fraction=.3,
            bright_feature_target_flux_fraction=.76)
        poor=score_dual_from_v4(base|{'bright_feature_flux_incident_fraction':.30})
        good=score_dual_from_v4(base|{'bright_feature_flux_incident_fraction':.65})
        self.assertGreater(good['index'],poor['index'])
    def test_full_resolution_basis_shape_and_no_mesh_downsampling(self):
        lens=lens_polynomial_basis(256,352)
        free,modes=basis_surfaces(256,352,24)
        self.assertEqual(lens.shape,(5,352,256))
        self.assertEqual(free.shape,(24,352,256))
        self.assertEqual(len(modes),24)
        self.assertTrue(np.isfinite(free).all())
    def test_two_part_objective_gradients(self):
        import torch
        t=torch.zeros((12,12),dtype=torch.float64)
        t[4:8,4:8]=1.;t/=t.sum()
        pred=torch.nn.Parameter(t*.7+torch.ones_like(t)*(.3/t.numel()))
        loss,parts=training_terms(pred,t)
        self.assertTrue(torch.isfinite(loss));loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(float(pred.grad.abs().max()),0)
        for key in ('structure_loss','photometric_loss','bright_delivery_deficit'):
            self.assertIn(key,parts)
    def test_stage_parameter_fitting_is_live_and_has_finite_gradients(self):
        import torch
        p=args();xy,faces=rectangular_mesh(p.columns,p.rows,p.source_width_m,p.source_height_m)
        v=np.column_stack((xy,np.full(len(xy),.005)))
        target=np.full((20,20),1./400)
        def fake_forward(v,ft,tt,a,kind='dual'):
            return ((v[:,2]-.0056)**2).sum()*1e5,{'synthetic':v[:,2].mean()}
        with patch('experiments.ot_free_xyz.v5_optimizer.forward_training',fake_forward):
            new,history=fit_basis(v,faces,target,p,basis=lens_polynomial_basis(p.columns,p.rows),
                steps=6,lr=.02,sag_scale_m=.0005,stage='test')
        self.assertEqual(len(history['history']),6)
        self.assertTrue(np.isfinite(new).all())
        hard_geometry(new,faces,p)
        self.assertTrue(history['accepted_steps']>=1)
    def test_xyz_trust_region_reanchors_no_origin_cumulative_limit(self):
        import torch
        p=args();xy,faces=rectangular_mesh(p.columns,p.rows,p.source_width_m,p.source_height_m)
        v=np.column_stack((xy,np.full(len(xy),.005)))
        def fake_forward(q,ft,tt,a,kind='dual'):
            # Push the INTERIOR Z UP. Every local reanchoring is required
            # to move beyond the initial 10um per-window trust envelope.
            return ((q[:,2]-.007)**2).sum()*1e5,{'synthetic':q[:,2].mean()}
        with patch('experiments.ot_free_xyz.v5_optimizer.forward_training',fake_forward):
            new,history=optimize_xyz(v,faces,np.ones((20,20)),p,steps=40,kind='dual')
        self.assertEqual(history['attempted_steps'],40)
        self.assertEqual(history['trust_reanchors'],4)
        self.assertFalse(history['cumulative_displacement_bounds'])
        self.assertGreater(float(np.max(new[:,2]-v[:,2])),p.local_z_um*1e-6)
        hard_geometry(new,faces,p)
    def test_invalid_triangle_rejected(self):
        p=args();xy,faces=rectangular_mesh(p.columns,p.rows,p.source_width_m,p.source_height_m)
        v=np.column_stack((xy,np.full(len(xy),.004)))
        v[1,0]=v[0,0]
        with self.assertRaises(ValueError):hard_geometry(v,faces,p)
    def test_run_defaults_and_historical_layout_explicit(self):
        p=parser().parse_args(['--repo','.','--latest'])
        self.assertEqual((p.columns,p.rows,p.detector_columns,p.detector_rows),(256,352,256,256))
        self.assertEqual(p.full_steps,1000)
        self.assertEqual(p.target_layout_mode,'legacy_square_raster')
        self.assertTrue(p.compare_seeded)
        self.assertEqual((p.lens_steps,p.basis_steps,p.basis_count),(100,100,24))
    def test_no_dependency_on_ot_generation_in_v5_modules(self):
        for name in ('benchmark_v5.py','v5_optimizer.py','v5_objectives.py'):
            src=(Path(__file__).resolve().parents[1]/'experiments/ot_free_xyz'/name).read_text()
            self.assertNotIn('solve_to_uniform(',src)
            self.assertNotIn('ot_grid_solver',src)
            self.assertNotIn('surface_reconstruction',src)

if __name__=='__main__':unittest.main()
