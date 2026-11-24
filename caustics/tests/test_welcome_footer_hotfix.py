"""Focused regression contracts for the welcome footer / modal layering fix."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
VIEWER = (ROOT / 'apps/web/src/WorkspaceObjectViewer.tsx').read_text()
CSS = (ROOT / 'apps/web/src/App.css').read_text()
APP = (ROOT / 'apps/web/src/App.tsx').read_text()


class WelcomeFooterHotfixTests(unittest.TestCase):
    def test_one_real_footer_line_has_three_labels_in_order(self):
        footer = VIEWER.split('<div className={`glass-viewer-footer', 1)[1].split('</div>', 1)[0]
        labels = ['RUNE STUDIO · SHOWCASE', 'rune-welcome-footer-hint', 'DRAG · ZOOM']
        offsets = [footer.index(label) for label in labels]
        self.assertEqual(offsets, sorted(offsets))
        self.assertIn('Choose object template to begin.', footer)
        self.assertIn("mode === 'welcome'", footer)

    def test_hint_is_never_mounted_in_canvas_stage(self):
        stage = VIEWER.split('<div className="glass-viewer-stage', 1)[1].split('<div className={`glass-viewer-footer', 1)[0]
        self.assertNotIn('Choose object template to begin.', stage)
        self.assertNotIn('rune-welcome-hint', VIEWER)
        self.assertIn('grid-template-columns: max-content minmax(0, 1fr) max-content', CSS)

    def test_both_dialogs_share_one_modal_layer_and_keep_center_hint(self):
        self.assertIn("browserMode === 'templates'", APP)
        self.assertIn("browserMode === 'recent'", APP)
        self.assertIn('className="rune-viewport-modal-layer"', APP)
        self.assertNotRegex(CSS, r'\.rune-viewport-frame:has\(\.rune-viewport-modal-layer\)\s+\.rune-welcome-footer-hint\s*\{\s*visibility: hidden;')
        self.assertIn('.object-first-viewer .glass-viewer-footer.rune-welcome-footer', CSS)
        self.assertIn('.object-first-viewer .glass-viewer-stage { z-index: 1; }', CSS)
        self.assertIn('position:absolute;inset:0;z-index:20', CSS)

    def test_blank_card_footer_unchanged(self):
        self.assertIn("mode === 'welcome' ? ' rune-welcome-footer' : ''", VIEWER)
        self.assertIn('MM · NOMINAL BASE', VIEWER)
        self.assertIn('viewer-mesh-stats', VIEWER)


if __name__ == '__main__':
    unittest.main()
