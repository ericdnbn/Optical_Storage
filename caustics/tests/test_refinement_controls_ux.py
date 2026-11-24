"""UI controls, immutable refinement logs, and 10k budget regression tests."""
from pathlib import Path
import importlib.util
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]


class RefinementControlsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('rune_refinement_controls_api', ROOT / 'apps/api/main.py')
        cls.api = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.api
        spec.loader.exec_module(cls.api)

    def test_iteration_budget_is_validated_in_ui_api_and_cli(self):
        app = (ROOT/'apps/web/src/App.tsx').read_text()
        api = (ROOT/'apps/api/main.py').read_text()
        runner = (ROOT/'render_guided_refinement.py').read_text()
        self.assertEqual(self.api.RefineRequest(iterations=10_000).iterations,10_000)
        with self.assertRaises(ValidationError):
            self.api.RefineRequest(iterations=10_001)
        self.assertIn('max="10000"',app)
        self.assertIn('Number(refinementIterations) > 10000',app)
        self.assertIn('1<=args.iterations<=10000',runner)
        self.assertIn('timeout=max(6 * 3600, request.iterations * 12)',api)

    def test_refinement_action_is_unchanging_and_descriptive(self):
        app=(ROOT/'apps/web/src/App.tsx').read_text()
        self.assertIn("'RUN REFINEMENT'", app)
        self.assertNotIn('RUN NEW REFINEMENT EXPERIMENT',app)
        self.assertIn('Refinement starting surface',app)
        self.assertIn('CONTINUE FROM',app)
        self.assertIn('REFINEMENT LOG · COMPLETE HISTORY',app)
        self.assertIn('refinementLogFollowTail',app)
        self.assertNotIn("refinement.log?.slice(-2000)",app)

    def test_full_incremental_log_handles_chunking_and_end_of_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            full = 'preparing...\n' + ''.join(f'Refinement step {n}/10000: loss={1/n:.7g}\n' for n in range(5, 10001, 5))
            (folder/'refinement_console.log').write_text(full, encoding='utf-8')
            with patch.object(self.api,'refinement_directory', return_value=folder):
                parts=[]; offset=0; result=None
                for _ in range(100):
                    result=self.api.get_refinement_log('a'*32,'b'*32, offset)
                    self.assertGreaterEqual(result['next_offset'], offset)
                    parts.append(result['text'])
                    offset=result['next_offset']
                    if offset == result['total_bytes']:break
                self.assertEqual(''.join(parts),full)
                self.assertEqual(offset,len(full.encode('utf-8')))
                self.assertEqual(self.api.get_refinement_log('a'*32,'b'*32,offset)['text'],'')
                self.assertIn('Refinement step 5/10000', ''.join(parts))
                self.assertIn('Refinement step 10000/10000', ''.join(parts))

    def test_historical_refinement_uses_legacy_log_tail(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(self.api,'refinement_directory', return_value=Path(temporary)),\
                 patch.object(self.api,'read_refinement_state', return_value={'log':'past steps\n'}):
                result=self.api.get_refinement_log('a'*32,'b'*32,0)
                self.assertEqual(result['text'],'past steps\n')
                self.assertEqual(result['next_offset'],len('past steps\n'))

    def test_control_insets_and_persistent_footer(self):
        css=(ROOT/'apps/web/src/App.css').read_text()
        welcome=(ROOT/'apps/web/src/WorkspaceObjectViewer.tsx').read_text()
        self.assertIn('.rune-template-trigger { position:absolute;top:18px;right:18px; }',css)
        self.assertIn('position:absolute;right:18px;bottom:18px;',css)
        self.assertIn('right:10px;top:14px;',css)
        self.assertIn('right:10px;bottom:14px;',css)
        self.assertNotRegex(css,r'\.rune-viewport-frame:has\(\.rune-viewport-modal-layer\)\s+\.rune-welcome-footer-hint\s*\{')
        self.assertIn('Choose object template to begin.',welcome)
        self.assertIn('z-index:20',css)

    def test_viewer_does_not_expose_update_history_as_help(self):
        viewer=(ROOT/'apps/web/src/GlassViewer.tsx').read_text()
        self.assertNotIn('Legacy plate rim normalized for inspection only',viewer)
        self.assertNotIn('new designs export the corrected physical collar',viewer)
        self.assertNotIn('Drag to rotate · Scroll to zoom · Right-drag to pan.',viewer)
        self.assertIn('exposedLegacyCollarPreview',viewer)

if __name__=='__main__':unittest.main()
