"""End-to-end sphere + sunlight + manufactured index + detector smoke test.
Run from repository root: python tests/test_31_sphere_end_to_end.py
Writes results/test_31_sphere_end_to_end/diagnostics.json.
This is a small-grid diagnostic, not a full-physics validation or convergence proof.
"""
from pathlib import Path
import json, sys, argparse
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from optics.volume import Sphere
from optics.manufacturing import TypeIManufacturingModel
from optics.solar_sampler import SolarSampler
from optics.illumination import Sunlight
try:
    from optics.solvers.split_step import SplitStepSolver
except ImportError:
    from optics.split_step import SplitStepSolver


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--diameter-um', type=float, default=120)
    parser.add_argument('--voxel-um', type=float, default=10)
    parser.add_argument('--samples', type=int, default=2)
    parser.add_argument('--detector-pixels', type=int, default=64)
    parser.add_argument('--detector-width-mm', type=float, default=10)
    parser.add_argument('--distance-m', type=float, default=0.5)
    args = parser.parse_args()
    torch.manual_seed(42)
    dx = args.voxel_um*1e-6
    width = args.detector_width_mm*1e-3
    sphere = Sphere(diameter=args.diameter_um*1e-6, voxel_size=dx,
                    padding_fraction=.1, device='cpu', dtype=torch.float64)
    sampler = SolarSampler(spectrum_path=str(ROOT/'data'/'ASTMG173.csv'),
        wavelength_range_nm=(400.,700.), solar_radius_deg=.2666,
        limb_darkening_u=.6, scramble=True, seed=42,
        device='cpu', dtype=torch.float64)
    illumination = Sunlight(solar_sampler=sampler, irradiance=None,
                             device='cpu', dtype=torch.float64)
    model = TypeIManufacturingModel(volume=sphere, voxel_size=dx,
        max_delta_n=.003, sigma_xy=.4e-6, sigma_z=.8e-6,
        initial_strength=.01)
    solver = SplitStepSolver(use_checkpoint=False, use_fresnel=True)
    mask = sphere.object_mask.to(torch.float64)
    dn_zero = torch.zeros_like(mask)
    # Strong but manufacturable structured perturbation, restricted to sphere.
    z,y,x = torch.meshgrid(*(torch.linspace(-1,1,n,dtype=torch.float64)
                             for n in mask.shape), indexing='ij')
    dn_pattern = .003 * ((torch.sin(5*x)+1)/2) * mask
    def forward(dn):
        result = solver.forward(delta_n_raw=dn, voxel_size=dx,
            illumination=illumination, volume=sphere,
            distance_after_volume=args.distance_m,
            num_samples=args.samples, batch_size=1, resample=False,
            detector_pixels=args.detector_pixels, detector_width_m=width)
        image = result['combined']
        assert image.shape == (args.detector_pixels,)*2
        assert torch.isfinite(image).all()
        return image, result
    # Fix one solar sample set across all comparisons.
    illumination.sample(args.samples, resample=True)
    with torch.no_grad():
        base, meta = forward(dn_zero)
        uniform, _ = forward(model())
        patterned, _ = forward(dn_pattern)
    # Gradient of a nonuniform detector objective, not just total power.
    trial = model()
    image, _ = forward(trial)
    m = image.shape[0]
    region = image[:,m//2-3:m//2+3].mean()
    grad = torch.autograd.grad(region, model.logits, allow_unused=True)[0]
    if grad is None: raise AssertionError('No gradient reaches manufacturing logits')
    gmax = float(grad.abs().max())
    if not torch.isfinite(grad).all() or gmax == 0:
        raise AssertionError('Nonfinite or zero gradient through complete sphere solver')
    pixel_area = float(meta['detector_pixel_area_m2'])
    def stats(im):
        return dict(mean_irradiance_w_m2=float(im.mean()),
                    std_irradiance_w_m2=float(im.std()),
                    detector_power_w=float(im.sum())*pixel_area)
    diff = float((patterned-base).square().mean().sqrt())
    baseline_rms = float(base.square().mean().sqrt())
    result = dict(status='passed', diameter_um=args.diameter_um,
        detector_distance_m=args.distance_m,
        detector_width_m=float(meta['detector_width_m']),
        detector_pixels=args.detector_pixels,
        solar_samples=args.samples,
        incident_irradiance_w_m2=float(sampler.band_irradiance_w_m2),
        baseline=stats(base), uniform_manufactured=stats(uniform),
        patterned=stats(patterned),
        patterned_minus_baseline_rms_w_m2=diff,
        patterned_relative_rms_change=diff/max(baseline_rms,1e-30),
        manufacturing_gradient_max=gmax,
        note='Detector power is finite-window captured power, not necessarily total exit power.')
    if diff < 1e-10:
        raise AssertionError('Patterned delta_n has negligible effect on detector image')
    output=ROOT/'results'/'test_31_sphere_end_to_end'
    output.mkdir(parents=True,exist_ok=True)
    (output/'diagnostics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__ == '__main__': main()
