"""Update 1E: repeated refinements and provenance-safe continuation.

Run from repo root: python -m unittest tests.test_refinement_continuation -v
"""
import asyncio
import hashlib
import importlib.util
import json
import tempfile
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from render_guided_refinement import initialize_from_saved_surface

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ContinuationMathTests(unittest.TestCase):
    @staticmethod
    def dummy_mesh(rows=6, columns=6):
        yy, xx = np.meshgrid(np.arange(rows), np.arange(columns), indexing='ij')
        v = np.column_stack((xx.ravel() * 0.001, yy.ravel() * 0.001,
                             np.full(rows*columns, .003)))
        f = np.array([[0, 1, columns], [1, columns+1, columns]],dtype=int)
        return v, f

    def test_full_grid_restores_parent_without_changing_reference(self):
        v, f = self.dummy_mesh()
        parent = v.copy()
        parent[2*6+2,2] += 1.2e-6
        parent[3*6+3,2] += .8e-6
        p = torch.nn.Parameter(torch.zeros((1,1,6,6),dtype=torch.float64))
        original = torch.tensor(v[:,2],dtype=torch.float64)
        xx = torch.arange(6,dtype=torch.float64)
        edge = (torch.minimum(xx,5-xx).clamp(0,2)/2)
        mask=(edge[:,None]*edge[None,:]).reshape(-1)
        def corrected():
            trial=original+10e-6*torch.tanh(p.reshape(-1))*mask
            return trial-(trial.min()-original.min())
        before=v.copy()
        error=initialize_from_saved_surface(torch,p,corrected,v,v[:,2],parent,f,f,6,6,10)
        self.assertLess(error, 5e-13)
        self.assertTrue(np.array_equal(v,before))
        np.testing.assert_allclose(corrected().detach().numpy(),parent[:,2],rtol=0,atol=5e-13)

    def test_bound_remains_relative_to_original(self):
        v,f=self.dummy_mesh()
        parent=v.copy()
        parent[2*6+2,2]+=12e-6
        p=torch.nn.Parameter(torch.zeros((1,1,6,6),dtype=torch.float64))
        with self.assertRaisesRegex(ValueError,'original-surface height correction limit'):
            initialize_from_saved_surface(torch,p,lambda:torch.tensor(v[:,2]),v,v[:,2],parent,f,f,6,6,10)

    def test_rejects_vertex_reordering_or_xy_shift(self):
        v,f=self.dummy_mesh()
        parent=v.copy();parent[4,0]+=0.00001
        p=torch.nn.Parameter(torch.zeros((1,1,6,6),dtype=torch.float64))
        with self.assertRaisesRegex(ValueError,'XY coordinates differ'):
            initialize_from_saved_surface(torch,p,lambda:torch.tensor(v[:,2]),v,v[:,2],parent,f,f,6,6,10)


class _DummyTask:
    def add_done_callback(self, fn): pass


class ContinuationAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec=importlib.util.spec_from_file_location('rune_continuation_api',ROOT/'apps/api/main.py')
        cls.api=importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.api
        spec.loader.exec_module(cls.api)

    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.data=Path(temp.name)
        self.pid='a'*32;self.rid='b'*32;self.target_id='c'*32
        self.run=self.data/self.pid/'runs'/self.rid
        self.run.mkdir(parents=True)
        d=self.data/self.pid/'targets'/self.target_id
        d.mkdir(parents=True)
        density=d/'density.txt';density.write_text('16\n'+'1 '*256)
        for name in ('optimized_surface.obj','optimized_plate.obj'):
            (self.run/name).write_text('original '+name)
        (self.run/'run.json').write_text(json.dumps({'status':'complete','columns':32,'rows':44,
            'target_id':self.target_id,'optimization_density_sha256':sha(density)}))
        self.latest=self.run/'refinement'
        self.latest.mkdir()
        self.job_id='d'*32
        (self.latest/'job.json').write_text(json.dumps({'job_id':self.job_id,'status':'complete',
            'accepted':True,'created_at':'2026-11-17T01:00:00Z'}))
        for name in ('refined_surface.obj','refined_plate.obj','refined_plate.stl'):
            (self.latest/name).write_text('candidate '+name)
        self.patch_data=patch.object(self.api,'DATA',self.data)
        self.patch_active=patch.object(self.api,'ACTIVE_RUN',None)
        self.patch_data.start();self.patch_active.start()
        self.addCleanup(self.patch_active.stop);self.addCleanup(self.patch_data.stop)
        self.tasks=[]
        def fake_task(coro):
            self.assertTrue(asyncio.iscoroutine(coro))
            self.tasks.append(coro)
            coro.close()
            return _DummyTask()
        self.patch_task=patch.object(self.api.asyncio,'create_task',side_effect=fake_task)
        self.patch_task.start();self.addCleanup(self.patch_task.stop)
        self.request=dict(iterations=20,correction_mode='full',source_variant='latest')

    def test_latest_is_archived_before_start_and_source_id_stabilized(self):
        original_sha=sha(self.run/'optimized_surface.obj')
        result=asyncio.run(self.api.start_refinement(self.pid,self.rid,self.api.RefineRequest(**self.request)))
        self.assertEqual(result['status'],'queued')
        archived=self.run/'refinement_history'/self.job_id
        self.assertTrue((archived/'refined_surface.obj').is_file())
        self.assertEqual((archived/'refined_surface.obj').read_text(),'candidate refined_surface.obj')
        newest=json.loads((self.latest/'job.json').read_text())
        self.assertEqual(newest['source_variant_id'],self.job_id)
        self.assertEqual(newest['status'],'queued')
        self.assertEqual(sha(self.run/'optimized_surface.obj'),original_sha)
        self.assertTrue(self.tasks)

    def test_original_restart_archives_old_and_starts_new_job(self):
        request=self.api.RefineRequest(iterations=500,source_variant='original')
        result=asyncio.run(self.api.start_refinement(self.pid,self.rid,request))
        self.assertEqual(result['status'],'queued')
        self.assertEqual(json.loads((self.latest/'job.json').read_text())['source_variant_id'],'original')
        self.assertTrue((self.run/'refinement_history'/self.job_id/'refined_plate.obj').exists())

    def test_invalid_detail_or_variant_does_not_archive(self):
        for source, mode in [('latest','fine'),('../../private','full')]:
            request=self.api.RefineRequest(source_variant=source,correction_mode=mode)
            with self.assertRaises(Exception):
                asyncio.run(self.api.start_refinement(self.pid,self.rid,request))
        self.assertTrue((self.latest/'job.json').exists())
        self.assertFalse((self.run/'refinement_history').exists())

    def test_parent_must_have_complete_geometry(self):
        (self.latest/'refined_plate.stl').unlink()
        with self.assertRaisesRegex(Exception,'complete surface and plate'):
            asyncio.run(self.api.start_refinement(self.pid,self.rid,self.api.RefineRequest(**self.request)))
        self.assertTrue((self.latest/'job.json').exists())

    def test_archived_variant_can_start_new_refinement(self):
        old=self.run/'refinement_history'/('e'*32)
        old.mkdir(parents=True)
        (old/'job.json').write_text(json.dumps({'status':'complete','job_id':'e'*32}))
        for name in ('refined_surface.obj','refined_plate.obj','refined_plate.stl'):
            (old/name).write_text('old '+name)
        request=self.api.RefineRequest(source_variant='e'*32,correction_mode='full')
        result=asyncio.run(self.api.start_refinement(self.pid,self.rid,request))
        self.assertEqual(result['status'],'queued')
        self.assertEqual(json.loads((self.latest/'job.json').read_text())['source_variant_id'],'e'*32)
        self.assertEqual((old/'refined_surface.obj').read_text(),'old refined_surface.obj')


class UITests(unittest.TestCase):
    def test_ui_explains_disabled_action_and_links_inspect_selection(self):
        ui=(ROOT/'apps/web/src/App.tsx').read_text()
        for needle in ('Refinement starting surface','Refinement action unavailable',
                       'REFINE FROM SELECTED SURFACE','source_variant: refinementSource',
                       'refinementInputErrors.map(reason',"setCorrectionMode('full')"):
            self.assertIn(needle,ui)
        self.assertNotIn('Update 1C: training with exact', (ROOT/'render_guided_refinement.py').read_text())

if __name__=='__main__':unittest.main()
