"""V7 42-arm research routing / checkpoint / loss isolation tests.

Synthetic flux/optical optimizer mocks are for orchestration only. No fake
physical quality results are shipped into benchmark source.
"""
from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.ot_free_xyz import benchmark_v7 as v7


def fake_seeds(target,*,columns,rows,**kwargs):
    y,x=np.meshgrid(np.linspace(0,1,rows),np.linspace(0,1,columns),indexing='ij')
    return {'poisson':.0031+.000001*(x*x+y*y)}


def fake_score(v,faces,target,args):
    amplitude=float(np.ptp(v[:,2]))
    n=float((v[:,2].mean()-.003)*100)
    bright=.30+min(.03,amplitude*10)+n*.0001
    v4={'index':52+n,'legacy_index':70+n,'raw':.4,'edge':.6,
        'highpass':.59,'mse':.8,'tv_distance':.5,'capture':1.,
        'bright_feature_flux_incident_fraction':bright,
        'bright_feature_target_flux_fraction':.76,
        'background_excess_incident_fraction':.4}
    dual={'index':55+n,'structure_score':65+n,'photometric_score':54+n}
    return {'v4':v4,'dual':dual},np.full_like(target,1./target.size)


def fake_feedback(v,faces,target,args,**kwargs):
    w=v.copy();w[:,2]+=.00000008
    return w,{'accepted':True,'reason':'accepted','fraction':1.,
              'before_photometric':40.,'after_photometric':45.}


def fake_optimizer(v,faces,target,args,*,steps,photo_weight,**kwargs):
    w=v.copy();w[:,2]+=.000000005*steps*(1.+photo_weight)
    return w,{'accepted_steps':steps,'history':[{'training_loss':.5,
           'max_xy_from_original_um':0.,'attempts':1}]}


def args_for(directory,*,only='',resume=False,gains='1,2,4,8,12,16,24'):
    args=v7.parser().parse_args([])
    img=np.full((16,16),5,dtype=np.uint8);img[4:12,5:11]=255
    path=directory/'synthetic_target.png'
    if not path.is_file():Image.fromarray(img).save(path)
    args.target=path;args.output_dir=directory/'experiment'
    args.allow_small_test=True;args.budget=12
    args.columns=16;args.rows=24
    args.detector_columns=16;args.detector_rows=16
    args.width_m=.0635;args.height_m=.0889;args.distance_m=.3
    args.n_glass=1.4585;args.poisson_feedback_steps=10
    args.only=only;args.resume=resume;args.gains=gains
    return args


class V7Tests(unittest.TestCase):
    def test_42_conditions_and_budgets(self):
        self.assertEqual(len(v7.arm_specifications()),42)
        self.assertEqual(len({spec[3] for spec in v7.arm_specifications()}),42)
        self.assertEqual(v7.GAINS,(1,2,4,8,12,16,24))
        for strategy in v7.STRATEGIES:
            self.assertEqual(len(v7.schedule(strategy)),10)
            self.assertEqual(sum(q for _,_,q in v7.schedule(strategy)),200)
        self.assertEqual(v7.schedule('interleave_mesh')[:4],
                         [(64,88,25)]*2+[(128,176,25)]*2)
        self.assertEqual(sum(s[2] for s in v7.schedule('interleave_mesh')[4:]),100)

    def test_amplification_maintains_backing(self):
        xyz=np.array([[0.,0.,.003],[1,0,.0032],[0,1,.0031]])
        v=v7.amplify_relief(xyz,24.)
        self.assertAlmostEqual(float(v[:,2].min()),.003)
        self.assertAlmostEqual(float(np.ptp(v[:,2])),.0048)
        self.assertTrue(np.array_equal(v[:,:2],xyz[:,:2]))
        with self.assertRaises(ValueError):v7.amplify_relief(xyz,0.)

    def test_training_weight_isolation(self):
        import torch
        from experiments.ot_free_xyz import v7_optimizer as opt
        s=torch.tensor(0.15,dtype=torch.float64,requires_grad=True)
        p=torch.tensor(0.6,dtype=torch.float64,requires_grad=True)
        off=torch.tensor(.02,dtype=torch.float64)
        fake_parts={'structure_loss':s,'photometric_loss':p,'offscreen':off}
        class A:offscreen_weight=2.
        with patch('experiments.ot_free_xyz.v7_optimizer.forward_training',
                   return_value=(torch.tensor(999.),fake_parts)):
            a,_=opt.forward_training_reweighted(None,None,None,A(),photo_weight=.70)
            b,_=opt.forward_training_reweighted(None,None,None,A(),photo_weight=.80)
        self.assertAlmostEqual(float(a.detach()),.30*.15+.70*.6+2*.02)
        self.assertAlmostEqual(float(b.detach()),.20*.15+.80*.6+2*.02)
        self.assertGreater(float(b.detach()),float(a.detach()))

    def test_subset_resume_and_shared_corrections(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            mocks=(patch('experiments.ot_free_xyz.benchmark_v7.make_height_seeds',side_effect=fake_seeds),
                   patch('experiments.ot_free_xyz.benchmark_v7._score',side_effect=fake_score),
                   patch('experiments.ot_free_xyz.benchmark_v7.apply_correction',side_effect=fake_feedback),
                   patch('experiments.ot_free_xyz.benchmark_v7.optimize_xyz_weighted',side_effect=fake_optimizer),
                   patch('experiments.ot_free_xyz.benchmark_v7.hard_geometry'))
            with mocks[0],mocks[1],mocks[2],mocks[3],mocks[4]:
                args=args_for(d,only='g1_upfront_p70,g1_upfront_p80',gains='1,2')
                info=v7.run_v7(args,progress=lambda _:None)
                self.assertEqual(info['status'],'partial_complete')
                self.assertEqual(info['gains']['g1']['corrections_done'],10)
                self.assertEqual(info['arms']['g1_upfront_p70']['xyz_steps'],12)
                self.assertEqual(info['arms']['g1_upfront_p80']['xyz_steps'],12)
                self.assertEqual(info['arms']['g1_upfront_p70']['correction_attempts'],20)
                self.assertEqual(info['arms']['g1_upfront_p80']['correction_attempts'],20)
                self.assertTrue((d/'experiment'/'state.json').exists())
                before=info['arms']['g1_upfront_p70']['final_vertex_sha256']
                args=args_for(d,only='g1_interleave_mesh_p80',resume=True,gains='1,2')
                resumed=v7.run_v7(args,progress=lambda _:None)
                self.assertEqual(resumed['arms']['g1_upfront_p70']['final_vertex_sha256'],before)
                c=resumed['arms']['g1_interleave_mesh_p80']
                self.assertEqual(c['block_index'],10)
                self.assertEqual(c['correction_attempts'],20)
                self.assertEqual(c['status'],'complete')
                self.assertEqual(len(c['corrections']),10)
                self.assertTrue((d/'experiment'/'arms'/'g1_interleave_mesh_p80'/'final_surface.obj').exists())
                self.assertEqual(resumed['gains']['g1']['corrections_done'],10)
                self.assertEqual(resumed['status'],'partial_complete')
                args=args_for(d,only='g1_interleave_mesh_p80',resume=True,gains='1,2')
                v7.run_v7(args,progress=lambda _:None)
                self.assertEqual(len(resumed['arms']['g1_interleave_mesh_p80']['rows']),
                                 len(json.loads((d/'experiment'/'state.json').read_text())['arms']['g1_interleave_mesh_p80']['rows']))

    def test_crash_mid_arm_restores_last_committed_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            args=args_for(d,only='g1_interleave_xyz_p70',gains='1')
            original=v7.Runner.saved
            failed=[False]
            def interrupted_saved(self,e,group_dir,phase,v,mesh,**kwargs):
                if (not failed[0] and phase=='after_xyz' and
                    e.get('block_index')==3):
                    failed[0]=True
                    raise OSError('test-only simulated interrupted checkpoint save')
                return original(self,e,group_dir,phase,v,mesh,**kwargs)
            with patch('experiments.ot_free_xyz.benchmark_v7.make_height_seeds',side_effect=fake_seeds),\
                 patch('experiments.ot_free_xyz.benchmark_v7._score',side_effect=fake_score),\
                 patch('experiments.ot_free_xyz.benchmark_v7.apply_correction',side_effect=fake_feedback),\
                 patch('experiments.ot_free_xyz.benchmark_v7.optimize_xyz_weighted',side_effect=fake_optimizer),\
                 patch('experiments.ot_free_xyz.benchmark_v7.hard_geometry'),\
                 patch('experiments.ot_free_xyz.benchmark_v7.Runner.saved',interrupted_saved):
                with self.assertRaisesRegex(OSError,'simulated interrupted'):
                    v7.run_v7(args,progress=lambda _:None)
                state=json.loads((d/'experiment'/'state.json').read_text())
                run=state['arms']['g1_interleave_xyz_p70']
                self.assertEqual(run['block_index'],2)
                self.assertEqual(run['xyz_steps'],2)
                self.assertEqual(run['correction_attempts'],12)
                self.assertEqual(state['status'],'interrupted')
                args=args_for(d,only='g1_interleave_xyz_p70',resume=True,gains='1')
                resumed=v7.run_v7(args,progress=lambda _:None)
                final=resumed['arms']['g1_interleave_xyz_p70']
                self.assertEqual(final['xyz_steps'],12)
                self.assertEqual(final['correction_attempts'],20)
                self.assertEqual(final['status'],'complete')
                self.assertEqual(resumed['status'],'partial_complete')

    def test_refuses_bad_resume(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            args=args_for(d,only='g1_upfront_p70',resume=True)
            with self.assertRaises(FileNotFoundError):v7.run_v7(args,progress=lambda _:None)

    def test_synthetic_matrix_smoke(self):
        """End-to-end synthetic cross-product of gains, strategies and losses."""
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            args=args_for(d,gains='1,2')
            with patch('experiments.ot_free_xyz.benchmark_v7.make_height_seeds',side_effect=fake_seeds),\
                 patch('experiments.ot_free_xyz.benchmark_v7._score',side_effect=fake_score),\
                 patch('experiments.ot_free_xyz.benchmark_v7.apply_correction',side_effect=fake_feedback),\
                 patch('experiments.ot_free_xyz.benchmark_v7.optimize_xyz_weighted',side_effect=fake_optimizer),\
                 patch('experiments.ot_free_xyz.benchmark_v7.hard_geometry'):
                info=v7.run_v7(args,progress=lambda _:None)
            self.assertEqual(info['status'],'complete')
            self.assertEqual(len(info['arms']),12)
            self.assertEqual(len(info['gains']),2)
            self.assertTrue(all(x['status']=='complete' for x in info['arms'].values()))
            self.assertTrue(all(x['xyz_steps']==12 and x['correction_attempts']==20
                                for x in info['arms'].values()))
            self.assertTrue((d/'experiment'/'summary.csv').exists())
            self.assertTrue((d/'experiment'/'comparison_by_step.csv').exists())


if __name__=='__main__':unittest.main()
