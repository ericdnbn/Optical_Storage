"""V3 seeded global ranking, 99.9% duplicates and saved 1C comparison."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from experiments.ot_free_xyz.v3 import (
    parser, configure_geometry,target_on_detector, initial_candidates,
    is_near_duplicate, official_score, run_v3, METHODS,
)
from experiments.ot_free_xyz.optimize import rectangular_mesh,save_obj
from experiments.ot_free_xyz.benchmark_v3 import parser as benchmark_parser,run_benchmark_v3


class V3BenchmarkTests(unittest.TestCase):
    def args(self,td,target):
        return parser().parse_args(['--target',str(target),'--output-dir',str(Path(td)/'out'),
            '--columns','7','--rows','9','--detector-columns','16','--detector-rows','22'])

    def test_global_scoring_all_21_independently(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'portrait.png'
            src=np.zeros((35,25),np.uint8);src[6:29,10:15]=255;src[14:18,5:20]=255
            Image.fromarray(src).save(p)
            a=self.args(td,p);configure_geometry(a)
            tgt,layout=target_on_detector(p,a)
            self.assertEqual(tgt.shape,(22,16))
            self.assertEqual(layout['original_pixels'],[25,35])
            self.assertEqual(layout['contained_pixels'],[14,20])
            self.assertEqual(float(tgt[0].sum()),0.)
            chosen,candidates,duplicates,faces=initial_candidates(tgt,a)
            self.assertEqual(len(candidates),21)
            self.assertEqual({c['method'] for c in candidates},set(METHODS))
            self.assertEqual(len(chosen),5)
            self.assertEqual(len(faces),96)
            self.assertEqual(chosen[0]['scores']['index'],max(x['scores']['index'] for x in candidates if x['valid']))
            # Slightly different models with identical predictions are preserved.
            a1={'image':np.arange(8.).reshape(2,4),'vertices':np.zeros((3,3))}
            b1={'image':a1['image'].copy(),'vertices':np.full((3,3),1e-4)}
            self.assertFalse(is_near_duplicate(a1,b1))
            b1['vertices'][:]=1e-8
            self.assertTrue(is_near_duplicate(a1,b1))

    def test_edge_first_is_official_index(self):
        from refinement_quality import optical_index
        a=np.array([[.1,.2,.3],[.4,.9,.1],[.1,.2,.3],[.6,.9,.1]],float)
        m=official_score(a/a.sum(),a/a.sum())
        self.assertAlmostEqual(m['legacy_index'],optical_index({k:m[k] for k in ('edge','raw','highpass','capture')}))
        self.assertAlmostEqual(m['index'],100.,places=5)

    def test_complete_run_ranks_only_step_30(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'test.png';source=np.zeros((35,25),np.uint8)
            source[7:28,10:15]=255;source[15:18,6:19]=255
            Image.fromarray(source).save(p)
            result=run_v3(self.args(td,p),lambda s:None)
            self.assertEqual(result['status'],'complete')
            self.assertEqual(result['candidate_count'],21)
            self.assertEqual(len(result['short_trials']),5)
            self.assertEqual(result['winner'],result['short_trials'][0]['candidate_id'])
            for trial in result['short_trials']:
                self.assertEqual([c['step'] for c in trial['checkpoints']],[0,10,20,30])
                self.assertEqual(trial['training']['attempted_steps'],30)
                self.assertEqual(trial['training']['returned_checkpoint'],'final_attempted_step')
            self.assertEqual(result['winner_index_at_step30'],result['short_trials'][0]['final']['index'])
            self.assertEqual(result['actual_geometry']['detector_pixels'],[16,22])
            self.assertTrue((Path(td)/'out/optimized_plate.stl').exists())

    def test_saved_1c_full_native_geometry_comparison(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);run=root/'apps/data/projects/p1/runs/r1';run.mkdir(parents=True)
            target=root/'apps/data/projects/p1/targets/t1';target.mkdir(parents=True)
            density=np.zeros((16,16));density[4:12,5:11]=1;density[7:9,2:14]=1
            (target/'density.txt').write_text('16\n'+'\n'.join(' '.join(str(v) for v in row) for row in density))
            (run/'run.json').write_text(json.dumps({'status':'complete','target_id':'t1',
                'columns':7,'rows':9,'width_mm':63.5,'height_mm':88.9,'distance_m':.3,'n_glass':1.4585}))
            xy,faces=rectangular_mesh(7,9,.0635,.0889)
            v=np.column_stack((xy,np.full(63,.003)))
            for j in range(9):
                for i in range(7):v[j*7+i,2]+=.00007*np.sin(i/6*np.pi)*np.sin(j/8*np.pi)
            save_obj(run/'optimized_surface.obj',v,faces)
            refine=run/'refinement_history'/('a'*32);refine.mkdir(parents=True)
            v2=v.copy();v2[:,2]+=.000002*np.sin(np.arange(63))
            save_obj(refine/'refined_surface.obj',v2,faces)
            args=benchmark_parser().parse_args(['--repo',str(root),'--run-dir',str(run),
                '--output-dir',str(root/'bench'), '--columns','7','--rows','9',
                '--detector-columns','16','--detector-rows','16'])
            import contextlib,io
            with contextlib.redirect_stdout(io.StringIO()):report=run_benchmark_v3(args)
            self.assertEqual(len(report['arms']),5)
            self.assertIn('saved_1c_z_only_native',report['arms'])
            self.assertEqual(report['source_mesh_stats']['refined_1c']['vertices'],63)
            self.assertEqual(report['control_xyz_training']['attempted_steps'],30)
            self.assertTrue((root/'bench/comparison.csv').exists())
            # Expensive OT-free result can be re-used without retraining.
            reuse=benchmark_parser().parse_args(['--repo',str(root),'--run-dir',str(run),
                '--output-dir',str(root/'resumed'), '--columns','7','--rows','9',
                '--detector-columns','16','--detector-rows','16',
                '--reuse-otfree-dir',str(root/'bench/v3_ot_free')])
            with contextlib.redirect_stdout(io.StringIO()):new=run_benchmark_v3(reuse)
            self.assertAlmostEqual(new['arms']['ot_free_xyz_v3']['index'],
                                   report['arms']['ot_free_xyz_v3']['index'],places=6)
            self.assertEqual(new['reused_otfree_dir'],str(root/'bench/v3_ot_free'))
            self.assertTrue((root/'resumed/comparison.csv').exists())

    def test_background_aware_score_and_old_score_coexist(self):
        from refinement_quality import optical_index
        target=np.zeros((24,24),dtype=float)
        target[5:18,10:13]=1.;target[11:14,4:20]=1.
        target/=target.sum()
        exact=official_score(target,target)
        self.assertEqual(exact['index_version'],'rune-flux-edge-background-v2')
        self.assertAlmostEqual(exact['index'],100.,places=5)
        self.assertAlmostEqual(exact['legacy_index'],100.,places=5)
        # Add light exclusively to black pixels while keeping all flux conserved.
        leaked=target.copy()*.7
        leaked+=(.3/(~(target>0)).sum())*(target==0)
        report=official_score(leaked,target)
        self.assertLess(report['index'],exact['index'])
        self.assertGreater(report['background_excess_incident_fraction'],.29)
        self.assertAlmostEqual(report['legacy_index'],optical_index({k:report[k] for k in ('edge','raw','highpass','capture')}))
        self.assertLess(report['bright_feature_flux_incident_fraction'],report['bright_feature_target_flux_fraction'])

    def test_legacy_detector_shape_is_explicit_and_portrait_mode_retained(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'target.png'
            im=np.zeros((20,20),np.uint8);im[3:17,6:14]=255
            Image.fromarray(im).save(p)
            args=self.args(td,p)
            configure_geometry(args)
            portrait,layout=target_on_detector(p,args)
            self.assertEqual(portrait.shape,(22,16))
            self.assertEqual(layout['layout_mode'],'portrait_contain')
            args2=benchmark_parser().parse_args(['--repo',td,'--target',str(p),'--output-dir',td+'/legacy',
                '--columns','7','--rows','9','--detector-columns','16','--detector-rows','16'])
            configure_geometry(args2)
            legacy,details=target_on_detector(p,args2)
            self.assertEqual(legacy.shape,(16,16))
            self.assertEqual(details['contained_pixels'],[16,16])
            self.assertEqual(details['layout_mode'],'legacy_square_raster')
            self.assertEqual(details['image_roi_pixels'],[0,0,16,16])
            self.assertEqual(args2.margin_percent,0)

if __name__=='__main__':unittest.main()
