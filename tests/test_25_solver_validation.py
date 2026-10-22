"""Comprehensive zero-perturbation glass-sphere propagation benchmark.

Copy to tests/test_25_solver_validation.py and run:
    python -m tests.test_25_solver_validation

No changes to production code. Default CPU run: 8/4/2 um, two padding
fractions at 8/4 um. Fresnel is disabled to isolate propagation. Use --quick for 8/4 um.

IMPORTANT: This is a convergence/consistency benchmark, not a complete
Maxwell-equation validation. Scalar BPM and geometric rays need not have
identical peak-intensity focal positions because of diffraction/aberration.
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from optics.volume import Sphere
from optics.solvers import split_step as ss

D = 500e-6
LAMBDA = 550e-9
N_AIR = 1.0
SCAN_UM = np.arange(20., 801., 10.)
ROI_RADII_UM = (5., 10., 20.)


def tfloat(v):
    return float(v.detach().cpu()) if torch.is_tensor(v) else float(v)


def sphere_index(sphere):
    return tfloat(sphere.base_index)


def power(field, dx):
    return tfloat(field.abs().square().sum()) * dx * dx


def transfer(wavelengths, dx, n, z):
    return ss.make_transfer_function_batch(
        wavelengths=wavelengths, voxel_size=dx, N=n, z=float(z),
        refractive_index=1.0,
    )


def propagate(field, wavelengths, dx, z):
    if abs(z) < 1e-15:
        return field
    return ss.propagate(field, transfer(wavelengths, dx, field.shape[-1], z))


def make_exit(sphere, dx, wavelength, fresnel=False):
    """Mirror the production index/FFT loop with Fresnel disabled."""
    lam = torch.tensor([wavelength], dtype=torch.float64)
    dn = torch.zeros(sphere.object_shape, dtype=torch.float64)
    index = ss.build_refractive_index_volume(
        volume=sphere, delta_n_raw=dn, background_index=1.0,
    )
    nz, ny, nx = index.shape
    if ny != nx:
        raise RuntimeError('Test requires square transverse grid')
    field = torch.ones((1, ny, nx), dtype=torch.complex128)
    initial = field.clone()
    H = transfer(lam, dx, nx, dx)
    for k in range(nz):
        phase = ss.phase_delay_from_index_map_batch(
            n_layer=index[k], wavelengths=lam, voxel_size=dx,
            background_index=1.0,
        )
        field = ss.propagate(field * torch.exp(1j * phase), H)
    mask = ss.embed_mask_in_grid(sphere).bool()
    occupied = torch.where(mask.any(dim=(1, 2)))[0]
    last = int(occupied[-1])
    # Layer k occupies [k*dx, (k+1)*dx]. Exit field lies at nz*dx.
    # Back surface is approximated by the end of last occupied voxel.
    back_pad = (nz - last - 1) * dx
    # The exit field includes the same air propagation as an air-only control.
    # A constant plane wave remains constant under this angular spectrum step.
    return {
        'field': field, 'air': initial, 'lam': lam,
        'rear_padding_m': back_pad, 'index': sphere_index(sphere),
        'grid': nx, 'incident_W': power(initial, dx),
        'exit_W': power(field, dx),
        'edge_power_fraction': edge_fraction(field, dx),
    }


def edge_fraction(field, dx):
    I = field[0].abs().square()
    n = I.shape[-1]
    b = max(2, int(round(n * .05)))
    rim = torch.zeros_like(I, dtype=torch.bool)
    rim[:b, :] = True
    rim[-b:, :] = True
    rim[:, :b] = True
    rim[:, -b:] = True
    return tfloat(I[rim].sum() / I.sum())


def circle_sum(I, dx, radius_m):
    n = I.shape[-1]
    c = (n - 1) / 2
    v = (torch.arange(n, dtype=torch.float64) - c) * dx
    Y, X = torch.meshgrid(v, v, indexing='ij')
    inside = X.square() + Y.square() <= radius_m**2
    return tfloat(I[inside].sum()) * dx**2, int(inside.sum())


def ray_trace_reference(n, radius=D / 2, samples=6000):
    """Independent geometric-optics refraction for meridional rays.

    Trace rays through front and rear spherical surfaces via vector Snell.
    Returns RMS ray spot radii for both paraxial and wide pupil subsets.
    """
    b = np.linspace(0., .95 * radius, samples)
    # Ray travels +z; sphere center at z=0, front z<0.
    z1 = -np.sqrt(radius**2 - b**2)
    p1 = np.stack((b, z1), axis=-1)
    # Normal oriented from incident medium into glass.
    normal1 = p1 / radius
    d0 = np.broadcast_to(np.array([0., 1.]), p1.shape)

    def refract(d, normal, n1, n2):
        # normal points into incident medium; dot(d, normal) <= 0.
        cos_i = -np.sum(d * normal, axis=-1)
        eta = n1 / n2
        discriminant = 1 - eta**2 * (1 - cos_i**2)
        out = eta * d + (eta * cos_i - np.sqrt(np.maximum(discriminant, 0)))[:, None] * normal
        return out / np.linalg.norm(out, axis=-1, keepdims=True), discriminant >= 0

    d1, ok1 = refract(d0, normal1, 1., n)
    # Next positive intersection with sphere (initial point lies on sphere).
    dot = np.sum(p1 * d1, axis=-1)
    t = -2 * dot
    p2 = p1 + t[:, None] * d1
    normal2 = -p2 / radius
    d2, ok2 = refract(d1, normal2, n, 1.)
    ok = ok1 & ok2 & (d2[:, 1] > 0)
    zscan = SCAN_UM * 1e-6 + radius
    outputs = {}
    for pupil_frac, label in ((.20, 'paraxial'), (.90, 'wide')):
        selection = ok & (b > 0) & (b <= pupil_frac * radius)
        hits = p2[selection, 0, None] + d2[selection, 0, None] * (
            (zscan[None, :] - p2[selection, 1, None]) / d2[selection, 1, None]
        )
        # Annular illumination weighting: pupil area element ~b db.
        w = b[selection]
        rms = np.sqrt(np.average(hits**2, axis=0, weights=w))
        i = int(np.argmin(rms))
        outputs[label] = {'best_um': float(SCAN_UM[i]),
                          'rms_spot_um': float(rms[i] * 1e6)}
    return outputs


def scan(field_data, dx):
    field = field_data['field']
    lam = field_data['lam']
    rear = field_data['rear_padding_m']
    n = field.shape[-1]
    center = (n - 1) / 2
    results = []
    for z_um in SCAN_UM:
        # Backward propagation through the last few air-padding layers is
        # mathematically legitimate for propagating waves, but unstable for
        # evanescent waves. Skip it, rather than reporting unreliable maxima.
        dz = z_um * 1e-6 - rear
        if dz < -1e-12:
            continue
        f = propagate(field, lam, dx, max(dz, 0.))
        I = f[0].abs().square()
        # Central pixel, fixed physical-radius ROI powers, and local contrast.
        cy = int(round(center))
        central = tfloat(I[cy, cy])
        metrics = {'z_um': float(z_um), 'central': central,
                   'rim_fraction': edge_fraction(f, dx)}
        for r_um in ROI_RADII_UM:
            P, pixels = circle_sum(I, dx, r_um * 1e-6)
            metrics[f'roi_{r_um:g}_W'] = P
            metrics[f'roi_{r_um:g}_pixels'] = pixels
        # Coherent difference from the air-only plane wave, NOT physical
        # transmitted intensity. Useful to expose interference/background.
        delta = f - field_data['air']
        metrics['scattered_W'] = power(delta, dx)
        results.append(metrics)
    if not results:
        raise RuntimeError('No scan positions after last occupied sphere layer')
    peaks = {}
    for key in ['central'] + [f'roi_{r:g}_W' for r in ROI_RADII_UM]:
        best = max(results, key=lambda x: x[key])
        peaks[key] = {'z_um': best['z_um'], 'value': best[key],
                      'at_scan_edge': best is results[0] or best is results[-1]}
    return results, peaks


def run_case(dx, padding, wavelength):
    start = time.perf_counter()
    sphere = Sphere(diameter=D, voxel_size=dx, padding_fraction=padding,
                    device='cpu', dtype=torch.float64)
    data = make_exit(sphere, dx, wavelength)
    samples, peaks = scan(data, dx)
    n = data['index']
    EFL = n * D / (4 * (n - 1))
    BFL = EFL - D / 2
    out = {
        'pitch_um': dx * 1e6, 'padding_fraction': padding,
        'grid': data['grid'], 'wavelength_nm': wavelength * 1e9,
        'n': n, 'paraxial_BFL_um': BFL * 1e6,
        'incident_W': data['incident_W'], 'exit_W': data['exit_W'],
        'power_ratio': data['exit_W'] / data['incident_W'],
        'rear_padding_um': data['rear_padding_m'] * 1e6,
        'exit_rim_fraction': data['edge_power_fraction'],
        'peaks': peaks, 'scan': samples,
        'runtime_s': time.perf_counter() - start,
    }
    del sphere, data
    gc.collect()
    return out


def summary(case):
    focus = case['peaks']['roi_10_W']
    central = case['peaks']['central']
    return (f"dx={case['pitch_um']:4.1f} um pad={case['padding_fraction']:.2f} "
            f"N={case['grid']:4d} 10um-ROI-focus={focus['z_um']:5.0f} um "
            f"pixel-focus={central['z_um']:5.0f} um "
            f"power={case['power_ratio']:.8f} "
            f"rim={case['exit_rim_fraction']:.3f} "
            f"time={case['runtime_s']:.1f}s")


def diagnose(cases, rays):
    primary = sorted([c for c in cases if abs(c['padding_fraction'] - .25) < 1e-9],
                     key=lambda c: -c['pitch_um'])
    findings = []
    if len(primary) >= 3:
        zs = [c['peaks']['roi_10_W']['z_um'] for c in primary]
        d1, d2 = abs(zs[1] - zs[0]), abs(zs[2] - zs[1])
        if d2 <= 20. and not primary[-1]['peaks']['roi_10_W']['at_scan_edge']:
            findings.append('FOCUS: promising fine-grid stabilization (not proof of Maxwell accuracy).')
        else:
            findings.append(f'FOCUS: not demonstrated converged; consecutive changes {d1:.0f}, {d2:.0f} um.')
    else:
        findings.append('FOCUS: insufficient resolutions for convergence verdict.')
    for c in cases:
        if abs(c['power_ratio'] - 1) > 1e-6:
            findings.append(f"POWER: unexpected loss at dx={c['pitch_um']} pad={c['padding_fraction']}.")
        if c['peaks']['roi_10_W']['at_scan_edge']:
            findings.append(f"SCAN: maximum at scan edge at dx={c['pitch_um']} pad={c['padding_fraction']}.")
    for pitch in sorted(set(c['pitch_um'] for c in cases)):
        group = [c for c in cases if c['pitch_um'] == pitch]
        if len(group) > 1:
            a, b = group[:2]
            drift = abs(a['peaks']['roi_10_W']['z_um'] - b['peaks']['roi_10_W']['z_um'])
            findings.append(f'PADDING dx={pitch:g} um: focus shift {drift:.0f} um; '
                            + ('boundary-sensitive.' if drift > 20 else 'reasonably stable.'))
    findings.append(f"RAY REFERENCE: paraxial RMS minimum {rays['paraxial']['best_um']:.0f} um; "
                    f"wide-pupil RMS minimum {rays['wide']['best_um']:.0f} um.")
    findings.append('DECISION: If fine-grid focus and padding do not stabilize, do not use this '
                    'configuration for quantitative inverse design. Benchmark a reduced '
                    'geometry against maxwell.py before replacing the architecture.')
    return findings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true', help='Only 8 and 4 um; one padding')
    parser.add_argument('--fine', action='store_true', help='Also run 1 um (potentially costly)')
    parser.add_argument('--out', default='test_25_results.json')
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    print('TEST 25: COMPREHENSIVE SPLIT-STEP VALIDATION', flush=True)
    pitches = [8e-6, 4e-6] if args.quick else [8e-6, 4e-6, 2e-6]
    if args.fine:
        pitches.append(1e-6)
    cases = []
    for dx in pitches:
        pads = [.25] if args.quick or dx < 4e-6 else [.25, .40]
        for pad in pads:
            print(f'Running {dx * 1e6:g} um, padding {pad:.2f}...', flush=True)
            c = run_case(dx, pad, LAMBDA)
            cases.append(c)
            print(summary(c), flush=True)
    n = cases[0]['n']
    rays = ray_trace_reference(n)
    findings = diagnose(cases, rays)
    print('\nINDEPENDENT GEOMETRIC-OPTICS REFERENCE')
    print(f"n={n:.6f}; paraxial BFL={cases[0]['paraxial_BFL_um']:.2f} um")
    print(f"Ray paraxial RMS best: {rays['paraxial']}")
    print(f"Ray wide-pupil RMS best: {rays['wide']}")
    print('\nDIAGNOSTIC DECISION')
    for item in findings:
        print(' - ' + item)
    result = {'configuration': {'diameter_um': D * 1e6,
                                'wavelength_nm': LAMBDA * 1e9,
                                'scan_um': SCAN_UM.tolist(),
                                'roi_radii_um': ROI_RADII_UM},
              'cases': cases, 'ray_reference': rays, 'findings': findings}
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f'\nSaved complete curves to {args.out}')
    print('TEST 25 COMPLETED')


if __name__ == '__main__':
    main()
