"""Flux-first scoring, hash-qualified cache, index parity and UI/API contracts."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from refinement_quality import WEIGHTS, optical_index
from tools.flux_primary import evaluate, cache_valid, VERSION
from tests.test_flux_render_1b import regular_grid, write_fixture

ROOT=Path(__file__).resolve().parents[1]


class FluxPrimaryTests(unittest.TestCase):
    def test_same_edge_first_formula_applies_to_independent_flux(self):
        from forward_raytrace_image import quality_diagnostics
        from tools.flux_primary import image_and_score
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            # Realistic project/run layout required for resolve_run density lookup.
            prj=root/'projects'/('a'*32)
            rid='b'*32;tid='c'*32
            run=prj/'runs'/rid;run.mkdir(parents=True)
            target=prj/'targets'/tid;target.mkdir(parents=True)
            v,f=regular_grid(slope=.055)
            surface,plate,_=write_fixture(run,v,f)
            density=np.ones((32,32),float)
            density[:, :16]=1.8
            density[10:15,20:29]=2.6
            (target/'density.txt').write_text('32\n'+'\n'.join(' '.join(map(str,r)) for r in density)+'\n')
            (run/'run.json').write_text(json.dumps({'target_id':tid,'width_mm':63.5,
                'height_mm':88.9,'distance_m':.3,'n_glass':1.4585}))
            cache=run/'independent_flux_metrics'
            output=evaluate(run,cache)
            self.assertEqual(output['quality_index']['version'],VERSION)
            self.assertIsNotNone(cache_valid(cache,run))
            self.assertTrue((cache/'projection.png').is_file())
            self.assertAlmostEqual(output['quality_index']['original'],optical_index(output['original']),places=9)
            original=output['original'];self.assertEqual(output['original'],output['refined'])
            self.assertGreater(original['captured_fraction'],0.5)
            self.assertIsNotNone(original['edge'])
            # Saved candidate uses EXACT same formula, detector and physical setup.
            vp=v.copy();vp[:,2]+=.0002*(vp[:,0]/.0635)**2
            candroot=root/'candidate';candroot.mkdir()
            _,cand,_=write_fixture(candroot,vp,f)
            scored=evaluate(run,candroot/'comparison',cand)
            self.assertAlmostEqual(scored['quality_index']['delta_points'],
                scored['refined']['index']-scored['original']['index'],places=9)
            contributions=scored['quality_index']['contributions_points']
            self.assertAlmostEqual(sum(contributions.values()),scored['quality_index']['delta_points'],places=7)
            self.assertEqual(scored['quality_index']['weights'],WEIGHTS)
            self.assertIsNotNone(cache_valid(candroot/'comparison',run,cand))
            # Mutable geometry invalidates both cached projection and metrics.
            with cand.open('a') as out: out.write('\n# modified geometry\n')
            self.assertIsNone(cache_valid(candroot/'comparison',run,cand))

    def test_scoring_separate_from_monte_carlo_and_optional_image(self):
        app=(ROOT/'apps/web/src/App.tsx').read_text()
        simple=(ROOT/'apps/web/src/SimpleProjectionPanel.tsx').read_text()
        api=(ROOT/'apps/api/main.py').read_text()
        self.assertIn('FLUX MODEL · PRIMARY',app)
        self.assertIn('RAY TRACING · VERIFICATION',app)
        self.assertIn('Independent ray-trace verification',app)
        self.assertIn('DETERMINISTIC FLUX · PRIMARY',simple)
        self.assertIn('50M-RAY TRACE · OPTIONAL',simple)
        self.assertIn('build_original_flux, path',api)
        self.assertIn("'--publish-rays', '0'",api)
        self.assertIn("'--validation-levels', '1000000,5000000,10000000'",api)
        self.assertIn("'--validation-seeds', '7,19,31,43,59'",api)
        self.assertIn("@app.get('/api/projects/{pid}/runs/{rid}/flux')",api)
        self.assertIn("@app.get('/api/projects/{pid}/runs/{rid}/flux/projection.png')",api)


if __name__=='__main__': unittest.main()
