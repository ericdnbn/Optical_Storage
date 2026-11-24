"""Saved refinement selection and independent per-variant performance contracts."""
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('variant_performance_api', ROOT / 'apps/api/main.py')
api = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = api
spec.loader.exec_module(api)


def h(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report_fixture():
    return {
        'source_variant_id':'original',
        'convergence':{'initial_loss':2.2,'best_loss':0.4,'attempted_iterations':500,'accepted_steps':500},
        'validation':{'checks':[
            {'rays':10000000,'seed':7,
             'original':{'raw':0.82,'edge':0.74,'highpass':0.71,'capture':1.0},
             'candidate':{'raw':0.95,'edge':0.90,'highpass':0.84,'capture':0.999}}
        ]},
    }


class VariantMetricsTests(unittest.TestCase):
    def test_ui_selects_latest_for_design_and_inspect_and_documents_model(self):
        app = (ROOT/'apps/web/src/App.tsx').read_text()
        self.assertIn('SAVED REFINEMENT RESULTS', app)
        self.assertIn('aria-label="Refinement result"', app)
        self.assertIn('setMeshVariant(\'latest\')',app)
        self.assertIn('value={meshVariant}',app)
        self.assertIn('<GlassViewer key={`${project?.project_id}-${run.id}-${meshVariant}`}',app)
        self.assertIn('INDEPENDENT DETERMINISTIC FLUX · PRIMARY SCORE',app)
        self.assertIn('MONTE CARLO RAY TRACING · SECONDARY VERIFICATION',app)
        self.assertIn('RAY TRACING · VERIFICATION',app)
        for term in ('Raw correlation','Flux TV distance','Pixel MSE',
                     'Background excess (%)','Captured light (%)','Edge correlation',
                     'High-pass detail','Edge-first optical index (points)',
                     'Differentiable training loss','95% paired interval'):
            self.assertIn(term,app)
        self.assertIn('HelpLabel label={name} help={help}',app)

    def test_monte_carlo_is_available_when_flux_is_not_yet_computed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'run';run.mkdir()
            folder=run/'refinement';folder.mkdir()
            (folder/'refinement.json').write_text(json.dumps(report_fixture()))
            (folder/'refined_plate.obj').write_text('dummy')
            with patch.object(api,'run_directory',return_value=run),\
                 patch.object(api,'variant_folder',return_value=folder):
                result=api.get_variant_performance('a'*32,'b'*32,'latest')
            self.assertEqual(result['status'],'not_started')
            self.assertIsNone(result['metrics']['deterministic_flux_1b'])
            mc=result['metrics']['independent_monte_carlo']
            self.assertAlmostEqual(mc['original']['raw'],0.82)
            self.assertAlmostEqual(mc['refined']['raw'],0.95)
            self.assertEqual(mc['seeds'],[7])

    def test_cached_flux_includes_matching_source_hashes_and_both_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'run';run.mkdir();folder=run/'refinement';folder.mkdir()
            target=root/'density.txt';target.write_text('density')
            for f in ('optimized_surface.obj','optimized_plate.obj'):(run/f).write_text(f)
            candidate=folder/'refined_plate.obj';candidate.write_text('refined mesh')
            (folder/'refinement.json').write_text(json.dumps(report_fixture()))
            output=folder/'independent_flux_metrics';output.mkdir()
            fakecfg={'density':target,'surface':run/'optimized_surface.obj',
                     'plate':run/'optimized_plate.obj','width_mm':63.5,'height_mm':88.9,
                     'distance_m':0.3,'n_glass':1.4585}
            from tools.flux_primary import PIXELS, VERSION
            flux={'renderer':'independent_forward_exact_flux_1b', 'version':VERSION,
                  'pixels':PIXELS,'settings':{'pixels':PIXELS,'distance_m':0.3,
                    'width_mm':63.5,'height_mm':88.9,'n_glass':1.4585},
                  'sha256':{'plate':h(run/'optimized_plate.obj'),
                            'surface':h(run/'optimized_surface.obj'),
                            'density':h(target),'candidate_plate':h(candidate)},
                  'original':{'correlation':0.81},'refined':{'correlation':0.951},
                  'delta':{'correlation':0.141},
                  'score':{'index':90},
                  'quality_index':{'original':75,'refined':90,'delta_points':15}}
            (output/'comparison.json').write_text(json.dumps(flux))
            (output/'projection.png').write_bytes(b'PNG TEST')
            with patch.object(api,'run_directory',return_value=run),\
                 patch.object(api,'variant_folder',return_value=folder),\
                 patch('tools.flux_primary.resolve_run',return_value=fakecfg):
                result=api.get_variant_performance('a'*32,'b'*32,'latest')
                self.assertEqual(result['status'],'ready')
                self.assertAlmostEqual(result['metrics']['deterministic_flux_1b']['delta']['correlation'],0.141)
                candidate.write_text('changed mesh')
                changed=api.get_variant_performance('a'*32,'b'*32,'latest')
                self.assertEqual(changed['status'],'not_started')
                self.assertIsNone(changed['metrics']['deterministic_flux_1b'])

    def test_flux_task_saves_cache_independently_without_modifying_refinement(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'run';run.mkdir();folder=run/'refinement';folder.mkdir()
            (folder/'refinement.json').write_text(json.dumps(report_fixture()))
            (folder/'refined_plate.obj').write_text('candidate')
            def pretend_evaluate(run_arg,output_arg,candidate_arg):
                output_arg.mkdir(parents=True,exist_ok=True)
                (output_arg/'comparison.json').write_text(json.dumps({'renderer':'independent_forward_exact_flux_1b','pixels':256}))
                (output_arg/'projection.png').write_bytes(b'PNG')
            with patch.object(api,'run_directory',return_value=run),\
                 patch.object(api,'variant_folder',return_value=folder),\
                 patch('tools.flux_primary.evaluate',side_effect=pretend_evaluate):
                asyncio.run(api.compute_variant_flux('a'*32,'b'*32,'latest'))
            self.assertTrue((folder/'independent_flux_metrics/comparison.json').is_file())
            self.assertFalse((folder/'flux_metric_error.json').exists())
            self.assertEqual(json.loads((folder/'refinement.json').read_text()),report_fixture())

if __name__=='__main__':unittest.main()
