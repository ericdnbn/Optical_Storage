"""Workspace/inspection and physical short-throw regression checks.

The renderer tests deliberately use unsmoothed raw physical flux rather than the
presentation PNG. They verify that changing throw changes projected light.
"""
import importlib.util
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from pydantic import ValidationError

from optics.flux_render import render_flux

ROOT = Path(__file__).resolve().parents[1]


class WorkspaceHotfixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('rune_hotfix_api', ROOT / 'apps/api/main.py')
        cls.api = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.api
        spec.loader.exec_module(cls.api)

    def test_short_throw_and_one_50_million_ray_baseline(self):
        Request = self.api.StartRunRequest
        request = Request(target_id='a'*32, columns=32, rows=44, rays=50_000_000, distance_m=0.20)
        self.assertEqual(request.distance_m, 0.20)
        self.assertEqual(request.rays, self.api.BASELINE_RAYS)
        for invalid in (0.19999, -1.0, 10.01):
            with self.assertRaises(ValidationError):
                Request(target_id='a'*32, columns=32, rows=44, distance_m=invalid)
        with self.assertRaises(ValidationError):
            Request(target_id='a'*32, columns=32, rows=44, rays=10_000_000)

    def test_short_throw_changes_actual_physical_flux_projection(self):
        # 2 triangles representing a gently tilted patch inside the card.
        vertices = np.array([
            [0.012, 0.013, 0.0036],
            [0.042, 0.013, 0.0051],
            [0.012, 0.060, 0.0036],
            [0.042, 0.060, 0.0051],
        ], dtype=np.float64)
        faces = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.int64)
        def render(distance):
            out = render_flux(vertices, faces, distance_m=distance,
                              width_m=0.0635, height_m=0.0889,
                              columns=64, rows=64)
            return out
        near, far = render(0.20), render(0.30)
        self.assertGreater(near.captured_fraction, 0.99)
        self.assertGreater(far.captured_fraction, 0.99)
        self.assertFalse(np.allclose(near.image, far.image, rtol=0, atol=1e-8),
                         'Changing optical distance must change the flux distribution')
        x = np.arange(64, dtype=np.float64) + 0.5
        center_near = float(np.sum(near.image * x[None, :]) / near.image.sum())
        center_far = float(np.sum(far.image * x[None, :]) / far.image.sum())
        self.assertGreater(abs(center_near - center_far), 0.2,
                           'The 0.20m and 0.30m surfaces must have different detector centroids')

    def test_ui_has_no_diagnostic_rendering_or_user_ray_controls(self):
        app = (ROOT/'apps/web/src/App.tsx').read_text()
        panel = (ROOT/'apps/web/src/SimpleProjectionPanel.tsx').read_text()
        self.assertIn('50_000_000', app)
        self.assertIn('50M-RAY TRACE · OPTIONAL', panel)
        self.assertIn('DETERMINISTIC FLUX · PRIMARY', panel)
        self.assertIn('PREPARED TARGET', panel)
        self.assertIn('FLUX PROJECTION', panel)
        self.assertNotIn('Samples per triangle', app)
        self.assertNotIn('Ray samples (baseline', app)
        self.assertNotIn('GAUSSIAN SMOOTHING', app)
        self.assertIn('min={0.20}', app)

    def test_viewport_modal_and_actions_are_stage_relative(self):
        welcome = (ROOT/'apps/web/src/WorkspaceObjectViewer.tsx').read_text()
        active = (ROOT/'apps/web/src/GlassViewer.tsx').read_text()
        css = (ROOT/'apps/web/src/App.css').read_text()
        self.assertIn('{overlay}', welcome)
        self.assertIn('{overlay}', active)
        self.assertIn('.glass-viewer-stage > .rune-viewport-chrome', css)
        self.assertIn('.glass-viewer-footer.rune-welcome-footer', css)
        self.assertNotIn('.rune-viewport-frame:has(.rune-viewport-modal-layer) .rune-welcome-footer-hint', css)
        self.assertIn('z-index:20', css)  # modal above hint
        self.assertIn('.object-first-viewer .glass-viewer-stage { z-index: 1; }', css)  # footer stays behind dialog
        self.assertIn('bottom:18px', css)  # pinned actions


if __name__ == '__main__':
    unittest.main()
