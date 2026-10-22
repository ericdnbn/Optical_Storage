"""Fast, independent numerical checks for optics.split_step detector propagation.
Run: python tests/test_30_detector_propagation.py
Writes results/test_30_detector_propagation/diagnostics.json.
No full sphere simulation or Meep required.
"""
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from optics.solvers.split_step import propagate_to_detector_fresnel


def main():
    torch.manual_seed(4)
    dtype = torch.float64
    lam = torch.tensor([550e-9], dtype=dtype)
    N = 64
    dx = 10e-6
    z = 0.2
    x = (torch.arange(N, dtype=dtype) - (N-1)/2) * dx
    X, Y = torch.meshgrid(x, x, indexing='ij')
    width = float(lam[0]) * z / dx
    area_in = dx**2

    # 1. Discrete Parseval check at Fourier-conjugate detector sampling.
    field = torch.randn(1, N, N, dtype=dtype) + 1j * torch.randn(1, N, N, dtype=dtype)
    out, meta = propagate_to_detector_fresnel(field, lam, dx, z)
    p_in = (field.abs()**2).sum() * area_in
    p_out = (out.abs()**2).sum() * meta['detector_pixel_pitch_m']**2
    parseval_error = float((p_out / p_in - 1).abs())
    assert parseval_error < 1e-10, parseval_error

    # 2. Square-aperture Fraunhofer pattern, sinc² at detector x coordinates.
    side = 16
    square = torch.zeros((1, N, N), dtype=torch.complex128)
    square[:, (N-side)//2:(N+side)//2, (N-side)//2:(N+side)//2] = 1
    # Use high-resolution detector sampling inside one non-aliased period.
    M = 256
    pattern, m2 = propagate_to_detector_fresnel(square, lam, dx, z, detector_pixels=M)
    intensity = pattern.abs().square()[0]
    middle = M//2
    axis = (torch.arange(M, dtype=dtype)-(M-1)/2) * m2['detector_pixel_pitch_m']
    a = side * dx
    theory = torch.sinc(a * axis / (float(lam[0])*z)).square()
    # Even-sized grid: central two pixels flank zero.
    theory /= theory.max()
    observed = intensity[middle, :] / intensity[middle, :].max()
    central = axis.abs() < 0.002
    sinc_rmse = float(torch.mean((observed[central]-theory[central])**2).sqrt())
    assert sinc_rmse < 0.04, sinc_rmse

    # 3. Increasing distance spreads the diffraction pattern physically.
    p_near, near = propagate_to_detector_fresnel(square, lam, dx, z, detector_pixels=M)
    p_far, far = propagate_to_detector_fresnel(square, lam, dx, 2*z, detector_pixels=M)
    assert abs(far['detector_width_m'] / near['detector_width_m'] - 2) < 1e-10
    assert torch.isfinite(p_far).all() and torch.isfinite(p_near).all()
    assert abs(float((p_far.abs().square().sum()*far["detector_pixel_pitch_m"]**2) / (p_near.abs().square().sum()*near["detector_pixel_pitch_m"]**2)) - 1) < 1e-8

    # 4. Finite detector loses power outside its area; do not renormalize it.
    small, sm = propagate_to_detector_fresnel(square, lam, dx, z, detector_pixels=M, detector_width_m=width/4)
    full, fm = propagate_to_detector_fresnel(square, lam, dx, z, detector_pixels=M)
    small_power = float((small.abs().square().sum()*sm['detector_pixel_pitch_m']**2))
    full_power = float((full.abs().square().sum()*fm['detector_pixel_pitch_m']**2))
    assert small_power < full_power

    # 5. Backpropagation through detector propagation must be finite and nonzero.
    trial = torch.nn.Parameter(square.clone())
    pred, _ = propagate_to_detector_fresnel(trial, lam, dx, z, detector_pixels=M)
    loss = pred.abs().square()[:, M//2-4:M//2+4, :].mean()
    loss.backward()
    grad = trial.grad
    assert grad is not None and torch.isfinite(grad).all() and float(grad.abs().max()) > 0

    results = dict(
        parseval_relative_error=parseval_error,
        aperture_sinc_rmse=sinc_rmse,
        near_detector_width_m=near['detector_width_m'],
        far_detector_width_m=far['detector_width_m'],
        full_detector_power_w=full_power,
        cropped_detector_power_w=small_power,
        gradient_max=float(grad.abs().max()),
        status='passed',
    )
    output = ROOT / 'results' / 'test_30_detector_propagation'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'diagnostics.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
