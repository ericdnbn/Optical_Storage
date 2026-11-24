"""Phase 0 API compatibility checks. No GPU, C++ optimization or ray tracing."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from apps.api import main as api


def image_bytes():
    buffer = io.BytesIO()
    Image.new('RGB', (32, 48), (200, 210, 220)).save(buffer, 'PNG')
    return buffer.getvalue()


class WorkspaceFirstTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.patch = patch.object(api, 'DATA', Path(self.temp.name))
        self.patch.start()
        self.client = TestClient(api.app)

    def tearDown(self):
        self.client.close()
        self.patch.stop()
        self.temp.cleanup()

    def test_new_project_is_blank_object_and_listed(self):
        result = self.client.post('/api/projects/from-template', json={
            'template_id': 'fused_silica_card', 'name': 'Voltaic Pile Card',
        })
        self.assertEqual(result.status_code, 201, result.text)
        project = result.json()
        self.assertFalse(project['has_source'])
        self.assertIsNone(project['original_url'])
        self.assertEqual(project['object']['dimensions_mm'],
                         {'width': 63.5, 'height': 88.9, 'thickness': 3.0})
        self.assertEqual([f['id'] for f in project['object']['faces']], ['front', 'back'])
        pid = project['project_id']
        self.assertEqual(self.client.get(f'/api/projects/{pid}/original').status_code, 404)
        self.assertEqual(self.client.get(f'/api/projects/{pid}/targets').json(), [])
        self.assertEqual(self.client.get(f'/api/projects/{pid}/runs').json(), [])
        listed = self.client.get('/api/projects').json()
        self.assertEqual(listed[0]['project_id'], pid)
        self.assertFalse(listed[0]['has_source'])
        saved = (Path(self.temp.name) / pid / 'project.json').read_text()
        self.assertIn('fused_silica_card', saved)

    def test_first_image_attached_to_same_project_without_overwrite(self):
        pid = self.client.post('/api/projects/from-template', json={}).json()['project_id']
        upload = self.client.post(f'/api/projects/{pid}/source',
            files={'file': ('line.png', image_bytes(), 'image/png')})
        self.assertEqual(upload.status_code, 201, upload.text)
        self.assertEqual(upload.json()['project_id'], pid)
        self.assertTrue(upload.json()['has_source'])
        self.assertIsNotNone(upload.json()['source_id'])
        self.assertEqual(self.client.get(f'/api/projects/{pid}/original').status_code, 200)
        original = (Path(self.temp.name) / pid / 'original.png').read_bytes()
        second = self.client.post(f'/api/projects/{pid}/source',
            files={'file': ('replace.png', image_bytes(), 'image/png')})
        self.assertEqual(second.status_code, 409)
        self.assertEqual((Path(self.temp.name) / pid / 'original.png').read_bytes(), original)

    def test_legacy_image_project_gets_compatible_object_without_disk_mutation(self):
        import json
        pid = 'e' * 32
        directory = Path(self.temp.name) / pid
        directory.mkdir()
        (directory / 'project.json').write_text(json.dumps({
            'id': pid, 'name': 'Old Image', 'created_at': '2026-11-01T00:00:00Z',
        }))
        (directory / 'original.png').write_bytes(image_bytes())
        before = (directory / 'project.json').read_bytes()
        loaded = self.client.get(f'/api/projects/{pid}').json()
        self.assertEqual(loaded['object']['id'], f'optic-{pid}')
        self.assertTrue(loaded['has_source'])
        self.assertEqual((directory / 'project.json').read_bytes(), before)
        self.assertEqual(self.client.get('/api/projects').json()[0]['template_id'], 'fused_silica_card')

    def test_template_restriction_and_blank_project_preview_are_safe(self):
        response = self.client.post('/api/projects/from-template', json={
            'template_id': 'necklace', 'name': 'Unsupported',
        })
        self.assertEqual(response.status_code, 422)
        pid = self.client.post('/api/projects/from-template', json={}).json()['project_id']
        self.assertEqual(self.client.post(f'/api/projects/{pid}/preview', json={}).status_code, 409)

    def test_legacy_image_first_create_still_operates(self):
        created = self.client.post('/api/projects',
            files={'file': ('old-way.png', image_bytes(), 'image/png')})
        self.assertEqual(created.status_code, 201, created.text)
        self.assertTrue(created.json()['has_source'])
        pid = created.json()['project_id']
        self.assertEqual(self.client.get(f'/api/projects/{pid}/original').status_code, 200)


if __name__ == '__main__':
    unittest.main()
