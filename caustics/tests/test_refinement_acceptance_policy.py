"""Nonblocking optical verification contract."""
import tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import render_guided_refinement as rr
from apps.api import main as api
from tools.refinement_metric_report import summarize

class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.args=SimpleNamespace(validation_levels='1000000,5000000,10000000',validation_seeds='7,19,31,43,59')

    def test_valid_exports_are_accepted_independent_of_scores(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)
            for n in ('refined_surface.obj','refined_plate.obj','refined_plate.stl'):(f/n).write_bytes(b'fixture')
            self.assertTrue(rr.candidate_is_publishable({'minimum_backing_mm':3.0},f))
            (f/'refined_surface.obj').unlink()
            with self.assertRaises(ValueError):rr.candidate_is_publishable({'minimum_backing_mm':3.0},f)

    def test_invalid_geometry_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)
            for n in ('refined_surface.obj','refined_plate.obj','refined_plate.stl'):(f/n).write_bytes(b'fixture')
            for b in (float('nan'), 0.0, 2.99):
                with self.assertRaises(ValueError):rr.candidate_is_publishable({'minimum_backing_mm':b},f)

    def test_negative_ray_result_does_not_gate_geometry(self):
        check={'accepted':False,'quality':{'classification':'confirmed_regression'},'checks':[{'seed':7}]}
        with patch.object(rr,'evaluate_convergence',return_value=check):
            v=rr.run_informational_ray_verification(self.args,None,None,None,None,None,Path('.'),True)
        self.assertEqual(v['status'],'completed')
        self.assertEqual(v['quality']['classification'],'confirmed_regression')
        self.assertFalse(v['accepted'])  # MC confirmation only, not geometry status.

    def test_ray_failure_is_recorded_without_blocking(self):
        with patch.object(rr,'evaluate_convergence',side_effect=RuntimeError('test failure')):
            v=rr.run_informational_ray_verification(self.args,None,None,None,None,None,Path('.'),True)
        self.assertEqual(v['status'],'error')
        self.assertIn('test failure',v['reason'])
        self.assertFalse(v['checks'])
        r=summarize({'quality':v['quality'],'validation':v,'accepted':True})
        self.assertEqual(r['ray_tracing_verification']['status'],'error')
        self.assertFalse(r['ray_tracing_verification']['acceptance_gate'])

    def test_zero_change_skips_uninformative_mc(self):
        with patch.object(rr,'evaluate_convergence') as fn:
            v=rr.run_informational_ray_verification(self.args,None,None,None,None,None,Path('.'),False)
            fn.assert_not_called()
        self.assertEqual(v['status'],'not_run')

    def test_historical_unverified_complete_asset_accessible(self):
        from fastapi.responses import FileResponse
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)
            for n in ('refined_surface.obj','refined_plate.obj','refined_plate.stl'):(f/n).write_bytes(b'fixture')
            with patch.object(api,'refinement_directory',return_value=f),patch.object(api,'read_refinement_state',return_value={'status':'complete','accepted':False}):
                response=api.refinement_asset('p','r','refined_surface.obj')
            self.assertIsInstance(response,FileResponse)

    def test_no_mc_gate_present(self):
        s=Path(rr.__file__).read_text()
        self.assertIn('accept=candidate_is_publishable(geometry,folder)',s)
        self.assertNotIn("validation['accepted'] and",s)
        self.assertNotIn("continuation_validation['accepted']",s)

if __name__=='__main__':unittest.main()
