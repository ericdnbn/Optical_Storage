"""Isolated regression checks for the uploaded split_step.py; run from anywhere.
No project imports or modifications required. This tests local mask/phase behavior,
not numerical convergence of finite-grid propagation or full Maxwell physics.
"""
import importlib.util
import json
import sys
import types
from pathlib import Path
import torch

SOURCE = Path(__file__).with_name('split_step(6).py')
package = types.ModuleType('_audit_optics')
package.__path__ = []
base = types.ModuleType('_audit_optics.base')
base.OpticalSolver = type('OpticalSolver', (), {})
sys.modules[package.__name__] = package
sys.modules[base.__name__] = base
spec = importlib.util.spec_from_file_location('_audit_optics.split_step', SOURCE)
ss = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ss
spec.loader.exec_module(ss)

class MockVolume:
    def __init__(self):
        self.device = torch.device('cpu')
        self.dtype = torch.float64
        self.grid_shape = (5, 16, 16)
        self.object_shape = (5, 12, 12)
        self.object_slices = (slice(None), slice(2, 14), slice(2, 14))
        self.object_mask = torch.zeros(self.object_shape, dtype=self.dtype)
        self.object_mask[1:4, 3:9, 3:9] = 1
        self.base_index = 1.46

v = MockVolume()
dn = torch.zeros(v.object_shape, dtype=v.dtype)
n = ss.build_refractive_index_volume(v, dn)
mask = ss.embed_mask_in_grid(v).bool()
assert torch.all(n[~mask] == 1.0)
assert torch.all(n[mask] == 1.46)

wl = torch.tensor([532e-9], dtype=torch.float64)
phase = ss.phase_delay_from_index_map_batch(n[2], wl, 10e-6)
assert torch.all(phase[:, ~mask[2]] == 0)

# Air pixels unaffected by local boundary operations, including arbitrary fields.
fields = torch.randn(1, 16, 16, dtype=torch.float64).to(torch.complex128)
entry, exit_ = ss.build_boundary_masks(mask.to(v.dtype))
normals = torch.zeros(3, 16, 16, dtype=torch.float64)
normals[2] = -1
th = torch.zeros(1, dtype=torch.float64)
out = ss.apply_entry_fresnel(fields, th, th, entry[1], normals, n[1])
assert torch.equal(out[:, ~entry[1]], fields[:, ~entry[1]])

# Pure air propagation must not destroy a uniform field for on-axis incidence.
H = ss.make_transfer_function_batch(wl, 10e-6, 16, 10e-6)
plane = torch.ones(1, 16, 16, dtype=torch.complex128)
prop = ss.propagate(plane, H)
relative_intensity_error = float((prop.abs().square() - 1).abs().max())
assert relative_intensity_error < 1e-12

# A finite constant exit field is modeled as a square aperture by detector Fresnel.
# Therefore its result is NOT the infinite-plane-wave background.
f, meta = ss.propagate_to_detector_fresnel(plane, wl, 10e-6, 0.5, 64, 0.01)
ratio = float(f.abs().square().max() / f.abs().square().min().clamp_min(1e-30))
assert ratio > 1.01
print(json.dumps({
    'status': 'passed',
    'air_index_exact': True,
    'outside_sphere_phase_zero': True,
    'entry_mask_preserves_bypass_pixels': True,
    'pure_air_internal_intensity_max_error': relative_intensity_error,
    'finite_aperture_far_field_max_min_intensity_ratio': ratio,
    'conclusion': 'Local bypass handling works; finite exit window is not an infinite background.'
}, indent=2))
