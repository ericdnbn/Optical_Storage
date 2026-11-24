"""Update 1A CLI integration + optical geometry provenance smoke tests."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


class TestCLIConsistency(unittest.TestCase):
    def test_refiner_accepts_512_validation_pixels(self):
        proc=subprocess.run([sys.executable,str(ROOT/'render_guided_refinement.py'),
                             '--help'],capture_output=True,text=True,cwd=ROOT)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertIn('--validation-pixels',proc.stdout)
        self.assertIn('--width-m',proc.stdout)
        self.assertIn('--detector-pixels',proc.stdout)

    def test_saved_target_dimensions_are_read_for_future_runs(self):
        from apps.api.main import target_geometry_mm,run_geometry_mm
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'targets'/'sample';target.mkdir(parents=True)
            (target/'target.json').write_text(json.dumps({'settings':{'width_mm':55.0,'height_mm':75.0,'floor':0.009}}))
            self.assertEqual(target_geometry_mm(Path(tmp),'sample'),(55.0,75.0))
        self.assertEqual(run_geometry_mm({'width_mm':55,'height_mm':75}),(55,75))
        self.assertEqual(run_geometry_mm({}),(63.5,88.9))

    def test_floor_is_live_in_preparation_arguments(self):
        from apps.api.main import PreprocessSettings,cli_arguments
        s=PreprocessSettings(floor=.002,invert=True)
        a=cli_arguments(s)
        self.assertEqual(a[a.index('--floor')+1],'0.002')
        self.assertIn('--invert',a)

    def test_cpp_exposes_optical_geometry_without_changing_legacy_commands(self):
        src=(ROOT/'examples/optimize_image.cpp').read_text()
        self.assertIn('argc != 8',src)
        self.assertIn('width_mm height_mm',src)
        self.assertIn('W = parse_size',src)
        self.assertIn('H = parse_size',src)

    def test_reference_renderer_unchanged_by_default(self):
        src=(ROOT/'forward_raytrace_image.py').read_text()
        self.assertIn("p.add_argument('--counts-npy'",src)
        self.assertIn("p.add_argument('--pixels', type=int, default=256)",src)


if __name__=='__main__':
    unittest.main()
