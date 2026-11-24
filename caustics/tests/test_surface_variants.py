"""Update 3 API compatibility tests. Run: python -m unittest tests/test_surface_variants.py -v"""
import asyncio
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


class VariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('rune_variant_api', ROOT / 'apps/api/main.py')
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name)
        self.patch_data = patch.object(self.module, 'DATA', self.data)
        self.patch_data.start()
        self.addCleanup(self.patch_data.stop)
        self.pid, self.rid = 'a'*32, 'b'*32
        self.run = self.data/self.pid/'runs'/self.rid
        self.run.mkdir(parents=True)
        self.current = self.run/'refinement'
        self.old = self.run/'refinement_history'/('c'*32)
        self.current.mkdir()
        self.old.mkdir(parents=True)
        for folder, accepted in ((self.current, True),(self.old,False)):
            (folder/'job.json').write_text(json.dumps({'status':'complete','accepted':accepted,'job_id':'c'*32,'created_at':'2026-11-06T15:00:00Z'}))
            (folder/'refinement.json').write_text(json.dumps({'accepted':accepted,'status':'accepted' if accepted else 'rejected', 'validation':{'checks':[]}}))
            for name in ('refined_surface.obj','refined_plate.obj','refined_plate.stl'):
                (folder/name).write_text(f'geometry {folder.name}')
        self.client = TestClient(self.module.app)
        self.base = f'/api/projects/{self.pid}/runs/{self.rid}'

    def test_archived_candidate_is_listed_and_downloadable_even_if_not_accepted(self):
        r = self.client.get(self.base+'/variants')
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(len(r.json()['variants']),2)
        archive = next(x for x in r.json()['variants'] if not x['is_latest'])
        self.assertFalse(archive['accepted_historical'])
        self.assertTrue(archive['has_geometry'])
        response=self.client.get(self.base+'/variants/'+archive['id']+'/assets/refined_surface.obj')
        self.assertEqual(response.status_code,200,response.text)
        self.assertIn(b'geometry', response.content)

    def test_every_archived_refinement_is_numbered_and_selectable(self):
        """Multiple archives have stable chronological labels and unique IDs.

        An incomplete attempt stays in the catalog and keeps its number, but
        cannot be chosen as an inspectable geometry variant.
        """
        self._set_created_at(self.old, '2026-11-01T12:00:00Z')
        for name, created, has_geometry in (
            ('d'*32, '2026-11-02T12:00:00Z', True),
            ('e'*32, '2026-11-03T12:00:00Z', True),
            ('f'*32, '2026-11-04T12:00:00Z', False),
        ):
            folder = self.run/'refinement_history'/name
            folder.mkdir(parents=True)
            (folder/'job.json').write_text(json.dumps({
                'status':'complete' if has_geometry else 'failed',
                'job_id':name, 'created_at':created,
                'accepted':False,
            }))
            if has_geometry:
                for filename in ('refined_surface.obj','refined_plate.obj','refined_plate.stl'):
                    (folder/filename).write_text(f'mesh {name}')
        self._set_created_at(self.current, '2026-11-05T12:00:00Z')
        response = self.client.get(self.base+'/variants')
        self.assertEqual(response.status_code,200,response.text)
        variants = response.json()['variants']
        self.assertEqual(len(variants), 5)
        self.assertEqual([(v['refinement_number'],v['id']) for v in variants], [
            (5,'latest'),(4,'f'*32),(3,'e'*32),(2,'d'*32),(1,'c'*32)
        ])
        self.assertEqual(sum(v['has_geometry'] for v in variants), 4)
        self.assertFalse(next(v for v in variants if v['id'] == 'f'*32)['has_geometry'])
        for v in variants:
            if v['has_geometry']:
                surface = self.client.get(self.base+f"/variants/{v['id']}/assets/refined_surface.obj")
                self.assertEqual(surface.status_code,200,surface.text)
        self.assertEqual(self.client.post(self.base+'/preferred-variant',json={
            'variant_id':'e'*32}).status_code,200)
        self.assertEqual(self.client.get(self.base+'/variants').json()['preferred_variant'],'e'*32)

    @staticmethod
    def _set_created_at(folder, value):
        job_path=folder/'job.json'
        job=json.loads(job_path.read_text())
        job['created_at']=value
        job_path.write_text(json.dumps(job))

    def test_preference_is_explicit_and_does_not_replace_baseline(self):
        self.assertEqual(self.client.get(self.base+'/variants').json()['preferred_variant'],'original')
        resp=self.client.post(self.base+'/preferred-variant',json={'variant_id':'c'*32})
        self.assertEqual(resp.status_code,200,resp.text)
        self.assertEqual(self.client.get(self.base+'/variants').json()['preferred_variant'],'c'*32)
        self.assertFalse((self.run/'optimized_surface.obj').exists())
        invalid=self.client.post(self.base+'/preferred-variant',json={'variant_id':'../../etc'})
        self.assertEqual(invalid.status_code,404)

    def test_no_path_traversal_or_unsafe_asset(self):
        self.assertEqual(self.client.get(self.base+'/variants/'+'c'*32+'/assets/job.json').status_code,404)
        self.assertEqual(self.client.get(self.base+'/variants/'+'d'*32+'/assets/refined_plate.obj').status_code,404)
        self.assertEqual(self.client.get(self.base+'/variants/'+'c'*32+'/assets/projection.png').status_code,404)

    def test_on_demand_render_preserves_geometry_and_checks_provenance(self):
        target_id = 'd'*32
        target = self.data/self.pid/'targets'/target_id
        target.mkdir(parents=True)
        density=target/'density.txt'
        density.write_text('dummy density')
        sha=hashlib.sha256(density.read_bytes()).hexdigest()
        (self.run/'run.json').write_text(json.dumps({
            'target_id':target_id,'optimization_density_sha256':sha,'distance_m':1.5
        }))
        stub=Path(self.tmp.name)/'fake_raytracer.py'
        stub.write_text("""
import argparse,hashlib,json,pathlib
p=argparse.ArgumentParser()
for n in ('surface','plate','density','output','rays','raw-output-dir','image-pixels','smooth-px','exposure-smoothing-px','distance','width-mm','height-mm','n-glass'):
 p.add_argument('--'+n,required=True)
a=p.parse_args()
out=pathlib.Path(a.raw_output_dir)
out.mkdir(exist_ok=True)
def hashf(n):return hashlib.sha256(pathlib.Path(n).read_bytes()).hexdigest()
(out/'projection.png').write_bytes(b'valid candidate')
(out/'metrics.json').write_text(json.dumps({'rays':int(a.rays),'metric_smoothing_px':0,
  'density_sha256':hashf(a.density),'surface_obj_sha256':hashf(a.surface),
  'plate_obj_sha256':hashf(a.plate)}))
""")
        with patch.object(self.module,'RAYTRACER',stub):
            (self.old/'inspect_render_status.json').write_text('{"status":"running"}')
            asyncio.run(self.module.render_variant(self.pid,self.rid,'c'*32,10_000_000))
        state=json.loads((self.old/'inspect_render_status.json').read_text())
        self.assertEqual(state['status'],'ready',state)
        self.assertEqual((self.old/'inspect_render'/'projection.png').read_bytes(),b'valid candidate')
        self.assertEqual((self.old/'refined_surface.obj').read_text(),'geometry '+self.old.name)

    def test_validation_render_fallback(self):
        folder=self.old/'validation'/'10000000_seed19'/'candidate'
        folder.mkdir(parents=True)
        (folder/'projection.png').write_bytes(b'PNG TEST')
        (folder/'metrics.json').write_text('{"rays":10000000}')
        catalog=self.client.get(self.base+'/variants').json()
        archive=next(v for v in catalog['variants'] if not v['is_latest'])
        self.assertTrue(archive['has_projection'])
        self.assertEqual(archive['projection_rays'],10000000)
        response=self.client.get(self.base+'/variants/'+('c'*32)+'/assets/projection.png')
        self.assertEqual(response.content,b'PNG TEST')


if __name__=='__main__': unittest.main()
