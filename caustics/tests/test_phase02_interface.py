"""Phase 0.2 regression/contract checks; no browser or frontend runtime required."""
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / 'apps/web/src/App.tsx').read_text()
CSS = (ROOT / 'apps/web/src/App.css').read_text()
VIEWER = (ROOT / 'apps/web/src/WorkspaceObjectViewer.tsx').read_text()
SCRIPT = ROOT / 'start_rune.sh'

class Phase02Interface(unittest.TestCase):
    def test_workspace_action_is_dynamic(self):
        self.assertIn("project.has_source ? 'Edit Image' : 'Upload Image'", APP)

    def test_upload_button_is_stably_named(self):
        self.assertIn("{uploadBusy ? 'UPLOADING…' : 'UPLOAD IMAGE'}", APP)
        self.assertNotIn('↺ NEW IMAGE PROJECT', APP)

    def test_upload_keeps_editor_visible(self):
        self.assertIn("await switchProject(data.project_id, 'prepare')", APP)
        self.assertIn("async function switchProject(id: string, destination: Stage = 'workspace')", APP)
        self.assertIn('setStage(destination)', APP)
        self.assertNotIn("await switchProject(data.project_id)\n      setStage('prepare')", APP)

    def test_second_image_creates_separate_project_with_confirmation(self):
        self.assertIn('project?.has_source && !window.confirm(', APP)
        self.assertIn("? `/api/projects/${project.project_id}/source` : '/api/projects'", APP)

    def test_welcome_prompt_and_removal_of_xy_jargon(self):
        self.assertIn('Choose object template to begin.', VIEWER)
        self.assertIn('rune-welcome-footer-hint', VIEWER)
        self.assertIn('.glass-viewer-footer.rune-welcome-footer', CSS)
        self.assertIn('grid-template-columns: max-content minmax(0, 1fr) max-content', CSS)
        self.assertNotIn('XY PLATE', VIEWER)

    def test_one_consistent_back_action_per_tool(self):
        self.assertEqual(APP.count('← WORKSPACE'), 1)
        self.assertNotIn('← RETURN TO 3D OBJECT', APP)
        self.assertNotIn('RETURN TO OBJECT', APP)
        self.assertNotIn('GENERATE SURFACE // REFRACTIVE SOLVER', APP)
        self.assertNotIn('TARGET LAB // LIVE PREVIEW', APP)
        self.assertIn("stage === 'prepare' ? 'IMAGE EDITOR' : 'SURFACE DESIGN'", APP)

    def test_saved_target_navigation_and_identical_actions(self):
        self.assertIn('>← TARGET IMAGE</button>', APP)
        self.assertIn('GENERATE SURFACE →', APP)
        self.assertNotIn('DESIGN →', APP)

    def test_distinguishes_unsaved_edit_from_selected_target(self):
        self.assertIn('hasUnsavedImageEdits', APP)
        self.assertIn('Live edits differ from this saved target.', APP)

    def test_existing_surface_optimization_explanation_retained(self):
        self.assertIn('The existing image optimizer uses 10 Ceres passes', APP)
        self.assertIn('The differentiable flux model optimizes the surface against the prepared target.', APP)

    def test_all_design_resolution_fields_have_click_help(self):
        self.assertNotIn('Ray samples (baseline ≥10M)', APP)
        for label in ('Surface columns', 'Surface rows', 'Screen distance (m)'):
            self.assertIn(f'<HelpLabel label="{label}" help=', APP)

    def test_all_refinement_fields_have_click_help(self):
        for label in ('Correction detail','Training / validation detector',
                      'Max height correction (µm)', 'Edge weight', 'Max iterations',
                      'Initial learning rate', 'Early-stop patience', 'Min height step (µm)'):
            self.assertIn(f'<HelpLabel label="{label}" help=', APP)
        self.assertNotIn('<HelpLabel label="Samples per triangle"', APP)

    def test_all_active_prepare_fields_have_help(self):
        for label in ('Fit mode','Auto crop','Invert image','Contrast','Brightness','Gamma','Tone mapping',
                      'Sharpen','Preserve line art','Cleaning strength','Paper radius','Adaptive stroke thickening',
                      'Minimum stroke','Remove tiny marks','Minimum feature','Ink polarity'):
            self.assertRegex(APP, fr'(?:<HelpLabel|<(?:Slider|Toggle)) label="{re.escape(label)}" help=')
        self.assertIn('aria-expanded={open}', APP)
        self.assertIn("event.key === 'Escape'", APP)

    def test_shell_script_has_correct_startup_steps(self):
        self.assertTrue(SCRIPT.is_file())
        subprocess.run(['bash','-n',str(SCRIPT)], check=True)
        for token in ('RUNE_REFINEMENT_PYTHON', 'find_named_conda_python', 'conda create -y',
                      'npm run build', 'npm run dev', 'uvicorn', 'trap cleanup EXIT'):
            self.assertIn(token, SCRIPT.read_text())

if __name__ == '__main__': unittest.main()
