"""Test 35: physical/numerical validation of automatic observation geometry.

Run from repository root:
  python tests/test_35_physical_numerical_validation.py --mode quick
  python tests/test_35_physical_numerical_validation.py --mode full

Requires updated optics/solvers/split_step.py (or optics/split_step.py),
optics/observation.py, optics/volume.py, optics/illumination.py,
optics/solar_sampler.py and data/ASTMG173.csv.

Exit code 0: all configured checks pass. Exit code 1: at least one fails.
This is a forward-only scalar-model convergence audit, not Maxwell validation.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import traceback
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from optics.volume import Sphere
from optics.illumination import SingleBeamIllumination, Sunlight
from optics.solar_sampler import SolarSampler
from optics.observation import (discover_observation_region, evaluate_observation_region,
                                observation_power)
try:
    from optics.solvers.split_step import SplitStepSolver, propagate_reference_plus_scattered
except ImportError:
    from optics.split_step import SplitStepSolver, propagate_reference_plus_scattered


def number(x):
    return float(x.detach().item()) if torch.is_tensor(x) else float(x)


def rms_relative(a, b):
    return number((a - b).square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-20))


def record(results, name, value, threshold=None, *, upper=True, info=None):
    value = number(value)
    passed = math.isfinite(value) and (threshold is None or
             (value <= threshold if upper else value >= threshold))
    results[name] = {'value': value, 'threshold': threshold, 'passed': passed,
                     'info': info}
    print(f"{'PASS' if passed else 'FAIL'} {name}: {value:.6g}" +
          (f' (limit {threshold:.6g})' if threshold is not None else ''))
    return passed


def patterned_dn(sphere):
    mask = sphere.object_mask
    z, y, x = torch.meshgrid(*[torch.linspace(-1, 1, s, dtype=mask.dtype,
                                             device=mask.device) for s in mask.shape], indexing='ij')
    return (0.0015 * (1 + torch.sin(5*x + 2*y)) * 0.5 * mask).detach()


def image(solver, region, dn, dx, illum, sphere, samples=1, resample=False):
    return evaluate_observation_region(solver, region, delta_n_raw=dn,
        voxel_size=dx, illumination=illum, volume=sphere,
        distance_after_volume=region.distance_m, num_samples=samples,
        batch_size=1, resample=resample)['combined']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['quick', 'full'], default='quick')
    ap.add_argument('--distance-m', type=float, default=1.5)
    ap.add_argument('--output', default=None)
    ap.add_argument('--padding-tolerance', type=float, default=.05)
    ap.add_argument('--resolution-tolerance', type=float, default=.05)
    ap.add_argument('--sunlight-tolerance', type=float, default=.15)
    args = ap.parse_args()
    torch.manual_seed(42)
    dx = 10e-6
    diameter = (120 if args.mode == 'quick' else 1000) * 1e-6
    samples = 4 if args.mode == 'quick' else 16
    discovery_pixels = 64 if args.mode == 'quick' else 128
    pixels = 64 if args.mode == 'quick' else 128
    results = {'mode': args.mode, 'diameter_m': diameter, 'voxel_m': dx,
               'distance_m': args.distance_m, 'checks': {}, 'warnings': []}
    checks = results['checks']
    solver = SplitStepSolver(use_checkpoint=False, use_fresnel=True)
    sphere = Sphere(diameter=diameter, voxel_size=dx, padding_fraction=.10,
                    device='cpu', dtype=torch.float64)
    padded = Sphere(diameter=diameter, voxel_size=dx, padding_fraction=.35,
                    device='cpu', dtype=torch.float64)
    dn = patterned_dn(sphere)
    dn_padded = patterned_dn(padded)
    laser = SingleBeamIllumination(wavelength=532e-9, irradiance=120.0,
                                   device='cpu', dtype=torch.float64)
    print('Grid sizes:', sphere.grid_shape, padded.grid_shape)

    # No-object reference consistency, isolated from material and boundaries.
    wl = torch.tensor([532e-9], dtype=torch.float64)
    n = 32
    incoming = torch.ones((1,n,n), dtype=torch.complex128)
    from_module = sys.modules[propagate_reference_plus_scattered.__module__]
    H = from_module.make_transfer_function_batch(wl, dx, n, dx)
    air_exit = from_module.propagate(incoming, H ** 4)
    no_object, _ = propagate_reference_plus_scattered(air_exit, incoming, wl,
        torch.zeros_like(wl), torch.zeros_like(wl), dx, 4*dx, args.distance_m,
        observation_pixels=32, observation_width_m=.015)
    record(checks, 'no_object_background_relative_error',
           (no_object.abs().square()-1).abs().max(), 1e-8)

    # Discover a physical observation region from the actual material sphere.
    with torch.no_grad():
        region = discover_observation_region(solver=solver, delta_n_raw=dn,
            voxel_size=dx, illumination=laser, volume=sphere,
            distance_after_volume=args.distance_m, num_samples=1, batch_size=1,
            discovery_pixels=discovery_pixels, final_pixels=pixels,
            strict=False, resample=True)
    results['region'] = region.as_dict()
    record(checks, 'discovery_preliminary_checks',
           float(region.diagnostics['preliminary_checks_passed']), 1.0, upper=False)
    record(checks, 'discovery_exit_boundary_fraction',
           region.exit_boundary_fraction, .01)
    record(checks, 'discovery_search_edge_fraction',
           region.edge_power_fraction, .01)
    record(checks, 'discovery_scattered_power_fraction',
           region.scattered_power_fraction, .985, upper=False)
    record(checks, 'discovery_sampling_error',
           region.resolution_relative_error, args.resolution_tolerance)

    # Both spheres evaluated on IDENTICAL physical observation coordinates.
    with torch.no_grad():
        baseline = image(solver, region, dn, dx, laser, sphere)
        baseline2 = image(solver, region, dn_padded, dx, laser, padded)
    record(checks, 'air_padding_image_relative_rms',
           rms_relative(baseline2, baseline), args.padding_tolerance)
    record(checks, 'air_padding_power_relative_error',
           abs(number(observation_power(baseline2,region)) /
               max(number(observation_power(baseline,region)),1e-20) - 1),
           args.padding_tolerance)
    record(checks, 'laser_irradiance_finite', float(torch.isfinite(baseline).all()),
           1.0, upper=False)

    # Test actual total irradiance resolution (not only scattered intensity).
    from dataclasses import replace
    fine_region = replace(region, pixels=2*pixels)
    with torch.no_grad():
        fine = image(solver, fine_region, dn, dx, laser, sphere)
    import torch.nn.functional as F
    down = F.avg_pool2d(fine[None,None], 2)[0,0]
    record(checks, 'total_irradiance_resolution_relative_rms',
           rms_relative(baseline, down), args.resolution_tolerance)

    # Different wavelengths and solar-disk angles: frozen QMC samples.
    spectrum = ROOT/'data'/'ASTMG173.csv'
    if not spectrum.exists():
        raise FileNotFoundError(f'Missing spectrum at {spectrum}')
    sampler = SolarSampler(spectrum_path=str(spectrum),
        wavelength_range_nm=(400.,700.), solar_radius_deg=.2666,
        limb_darkening_u=.6, scramble=True, seed=42,
        device='cpu', dtype=torch.float64)
    sun = Sunlight(solar_sampler=sampler, irradiance=None,
                   device='cpu', dtype=torch.float64)
    # The laser-discovered width can exceed the shortest sunlight wavelength's
    # sampled Fresnel period. Compare sunlight on a safe COMMON physical width.
    sun_width_limit = 400e-9 * args.distance_m / dx
    sun_region = replace(region, width_m=min(region.width_m, .95 * sun_width_limit))
    results['sunlight_comparison_width_m'] = sun_region.width_m
    record(checks, 'sunlight_width_within_400nm_sampling_limit',
           sun_region.width_m / sun_width_limit, 1.0)
    with torch.no_grad():
        sun_small = image(solver, sun_region, dn, dx, sun, sphere,
                          samples=samples, resample=True)
        sun_large = image(solver, sun_region, dn, dx, sun, sphere,
                          samples=2*samples, resample=True)
    record(checks, 'sunlight_sample_convergence_relative_rms',
           rms_relative(sun_small,sun_large), args.sunlight_tolerance)
    record(checks, 'sunlight_irradiance_finite',float(torch.isfinite(sun_large).all()),
           1.0, upper=False)
    results['warnings'].append('Sunlight is evaluated on the laser-discovered region; '
                               'sunlight-specific region discovery is required before optimization.')

    # Autograd vs central finite difference for a smooth index perturbation.
    # Use Fresnel-disabled model here to avoid unstable, direction-estimation
    # derivatives at hard voxel interfaces; this checks core phase propagation.
    grad_solver = SplitStepSolver(use_checkpoint=False, use_fresnel=False)
    parameter = torch.tensor(0.0005, dtype=torch.float64, requires_grad=True)
    pattern = (dn / max(number(dn.max()), 1e-12))
    def objective(scale):
        im = image(grad_solver, region, pattern * scale, dx, laser, sphere)
        return im[:, im.shape[1]//2].mean()
    obj = objective(parameter)
    derivative = torch.autograd.grad(obj, parameter)[0]
    h = 1e-7
    with torch.no_grad():
        finite = (objective(parameter.detach()+h)-objective(parameter.detach()-h))/(2*h)
    relative = abs(number(derivative-finite))/max(abs(number(finite)),1e-8)
    record(checks, 'phase_only_gradient_finite_difference_relative_error',relative,.05)
    results['warnings'].append('Gradient check disables interface Fresnel factors; '
                               'full-interface gradient validation remains separate.')
    results['warnings'].append('Forward-only scalar model omits backward reflected waves; '
                               'absolute energy conservation cannot be certified from observed window power.')
    results['warnings'].append('Observation-region discovery uses sampled spectral minimum; '
                               'verify configured 400 nm endpoint separately.')
    results['status'] = 'passed' if all(x['passed'] for x in checks.values()) else 'failed'
    out = Path(args.output) if args.output else ROOT/'results'/'test_35_physical_numerical_validation'/f'{args.mode}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f'\nSTATUS: {results["status"].upper()} | saved {out}')
    return 0 if results['status']=='passed' else 1

if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
