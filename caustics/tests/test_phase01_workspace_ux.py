"""Phase 0.1 lightweight source-contract checks; no browser/server required.

These are deliberately not a replacement for `npm run build` and manual UI testing.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'apps/web/src/App.tsx'
STYLE = ROOT / 'apps/web/src/App.css'


class WorkspaceUXTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = APP.read_text(encoding='utf-8')
        cls.css = STYLE.read_text(encoding='utf-8')

    def test_every_viewer_state_gets_shared_controls(self):
        self.assertIn('const viewportChrome =', self.app)
        self.assertIn("<WorkspaceObjectViewer mode={project ? 'blank-card' : 'welcome'} dimensions={project?.object.dimensions_mm} overlay={viewportChrome} />", self.app)
        self.assertIn('overlay={viewportChrome}', self.app)
        self.assertRegex(self.app, re.compile(r'<GlassViewer[^>]+overlay=\{viewportChrome\}\s*/>', re.S))

    def test_template_library_is_dialog_in_viewport_not_above_viewer(self):
        self.assertIn('className="rune-viewport-modal-layer"', self.app)
        self.assertIn('role="dialog" aria-modal="true"', self.app)
        self.assertIn('onMouseDown={event => {', self.app)
        self.assertNotIn("stage === 'workspace' && browserMode && <section", self.app)
        self.assertIn('position:absolute;inset:0;z-index:20', self.css)

    def test_no_horizontal_navigation_or_duplicate_below_viewer_controls(self):
        self.assertNotIn('<nav className="steps object-navigation"', self.app)
        self.assertIn('className="rune-actions-dock"', self.app)
        self.assertIn('className="rune-focused-tool-header"', self.app)
        self.assertNotIn('studio-welcome-actions', self.app)
        self.assertNotIn('studio-blank-actions', self.app)

    def test_actions_preserve_existing_workflows(self):
        for operation in ('edit', 'design', 'projection', 'variants', 'export', 'projects', 'close'):
            self.assertIn(f"case '{operation}':", self.app)
        self.assertIn("setShowProjection(true)", self.app)
        self.assertIn('id="rune-variants"', self.app)
        self.assertIn('id="rune-export"', self.app)
        self.assertIn('Open Saved Project', self.app)

    def test_other_template_does_not_destructively_replace_existing_project(self):
        self.assertIn("method: 'POST'", self.app)
        self.assertIn("'/api/projects/from-template'", self.app)
        self.assertIn('await switchProject(newProject.project_id)', self.app)
        self.assertIn('unsaved image edits are not retained', self.app)
        self.assertNotIn('deleteProject(', self.app)

    def test_previous_typescript_build_error_is_fixed(self):
        self.assertNotIn("run && run.status !== 'complete' ?", self.app)
        self.assertIn("run?.status !== 'complete' ?", self.app)


if __name__ == '__main__':
    unittest.main()
