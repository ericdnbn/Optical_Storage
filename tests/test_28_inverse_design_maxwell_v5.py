"""Test 28 v5: physical-irradiance inverse design + checkpointed Maxwell validation.

Requires public additions:
  optics.targets.scale_target_to_power
  optics.solvers.maxwell.MaxwellSolver.run_checkpointed

Run:
  python -m tests.test_28_inverse_design_maxwell_v5 optimize --epochs 1500
  python -m tests.test_28_inverse_design_maxwell_v5 validate --max-checkpoints 40
  python -m tests.test_28_inverse_design_maxwell_v5 import-v4 --source test_28_v4_results/best_design.pt
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from optics.volume import Sphere
from optics.illumination import SingleBeamIllumination
from optics.manufacturing import TypeIManufacturingModel
from optics.targets import scale_target_to_power
from optics.loss import optics_mse
from optics.observation import observe

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results"
DEFAULT_OUTPUT = RESULTS_ROOT / "test_28_v5"
from optics.solvers.split_step import SplitStepSolver, build_refractive_index_volume
from optics.solvers.maxwell import MaxwellSolver


def resolve_output(path):
    """Keep all experiment outputs in the repository-level results/ directory."""
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    resolved = (RESULTS_ROOT / (path or 'test_28_v5')).resolve()
    if not resolved.is_relative_to(RESULTS_ROOT.resolve()):
        raise ValueError(f'Output must be inside {RESULTS_ROOT}')
    return resolved


def import_v4_design(args):
    """Copy a v4 best_design.pt to a new v5 run without retraining."""
    source = Path(args.source).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    target = resolve_output(args.output)
    target.mkdir(parents=True, exist_ok=True)
    dest = target / 'best_design.pt'
    if dest.exists():
        raise FileExistsError(dest)
    import shutil
    shutil.copy2(source, dest)
    print(f'Imported saved design: {source} -> {dest}')


def atomic_save(path, payload):
    path = Path(path)
    temp = path.with_name(path.name + '.partial')
    torch.save(payload, temp)
    os.replace(temp, path)


def atomic_npz(path, **arrays):
    path = Path(path)
    temp = path.with_name(path.stem + '.partial.npz')
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)


def setup(config, device):
    sphere = Sphere(
        diameter=config['diameter_um'] * 1e-6,
        voxel_size=config['voxel_um'] * 1e-6,
        padding_fraction=config['padding_fraction'],
        material='Fused Silica', device=device, dtype=torch.float64,
    )
    illumination = SingleBeamIllumination(
        wavelength=config['wavelength_nm'] * 1e-9,
        irradiance=config['incident_irradiance'],
        polarization=config.get("polarization", "s"),
        device=device, dtype=torch.float64,
    )
    manufacturing = TypeIManufacturingModel(
        volume=sphere, voxel_size=sphere.voxel_size,
        max_delta_n=config['max_delta_n'],
        sigma_xy=config['sigma_xy_um'] * 1e-6,
        sigma_z=config['sigma_z_um'] * 1e-6,
        initial_strength=config['initial_strength'],
    )
    X, Y = sphere.entrance_coordinates
    pattern = torch.exp(-0.5 * (
        ((X - config['target_x_um'] * 1e-6) / (config['target_sigma_um'] * 1e-6))**2
        + (Y / (config['target_sigma_um'] * 1e-6))**2
    ))
    detector_area = (sphere.grid_shape[2] * sphere.voxel_size) * (sphere.grid_shape[1] * sphere.voxel_size)
    incident_power = config['incident_irradiance'] * detector_area
    target = scale_target_to_power(
        pattern, detector_area, incident_power * config['target_power_fraction']
    )
    return sphere, illumination, manufacturing, target


def forward_image(solver, sphere, illumination, delta_n, distance):
    result = solver.forward(
        delta_n_raw=delta_n, voxel_size=sphere.voxel_size,
        illumination=illumination, volume=sphere,
        distance_after_volume=distance,
        num_samples=1, batch_size=1, resample=False,
    )
    return result['combined']


def optimize(args):
    config = dict(
        diameter_um=args.diameter_um, voxel_um=args.voxel_um,
        padding_fraction=args.padding_fraction,
        wavelength_nm=args.wavelength_nm,
        incident_irradiance=args.incident_irradiance,
        max_delta_n=args.max_delta_n,
        sigma_xy_um=args.sigma_xy_um, sigma_z_um=args.sigma_z_um,
        initial_strength=args.initial_strength,
        target_x_um=args.target_x_um, target_sigma_um=args.target_sigma_um,
        target_power_fraction=args.target_power_fraction,
        detector_distance_um=args.detector_distance_um,
        lr=args.lr, lr_decay_every=args.lr_decay_every,
        polarization=args.polarization,
    )
    output = resolve_output(args.output)
    output.mkdir(parents=True, exist_ok=True)
    latest = output / 'training_latest.pt'
    best_file = output / 'best_design.pt'
    history_file = output / 'history.csv'
    if args.resume:
        state = torch.load(latest, map_location='cpu', weights_only=False)
        if state['config'] != config:
            raise ValueError('Resume configuration differs from saved run')
    elif latest.exists() or best_file.exists():
        raise FileExistsError('Run already exists; use --resume or another --output')
    device = torch.device(args.device)
    sphere, illumination, manufacturing, target = setup(config, device)
    solver = SplitStepSolver(use_checkpoint=True, use_fresnel=True, splitting='symmetric')
    optimizer = torch.optim.Adam(manufacturing.parameters(), lr=args.lr)
    epoch_start = 0
    best_mse = float('inf')
    if args.resume:
        manufacturing.load_state_dict(state['manufacturing'])
        optimizer.load_state_dict(state['optimizer'])
        epoch_start = int(state['epoch'])
        best_mse = float(state['best_mse'])
    else:
        with history_file.open('w', newline='') as file:
            csv.writer(file).writerow(['epoch', 'physical_mse_W2_m4', 'best_mse', 'concentration', 'lr'])
    distance = config['detector_distance_um'] * 1e-6
    zero = torch.zeros(sphere.object_shape, dtype=torch.float64, device=device)
    with torch.no_grad():
        baseline = forward_image(solver, sphere, illumination, zero, distance)
        baseline_mse = float(optics_mse(baseline, target))
    print(f'Baseline physical MSE: {baseline_mse:.8g} (W/m^2)^2', flush=True)
    if args.epochs <= epoch_start:
        raise ValueError('Requested epochs must exceed saved epoch')
    for epoch in range(epoch_start + 1, args.epochs + 1):
        lr = args.lr * (0.5 ** ((epoch - 1) // args.lr_decay_every))
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        delta_n = manufacturing()
        image = forward_image(solver, sphere, illumination, delta_n, distance)
        mse = optics_mse(image, target)
        # Fixed scaling for conditioning: equivalent minimum to physical MSE.
        (mse / config['incident_irradiance']**2).backward()
        torch.nn.utils.clip_grad_norm_(manufacturing.parameters(), 10.0)
        optimizer.step()
        if epoch % args.save_every and epoch != args.epochs and epoch != 1:
            continue
        with torch.no_grad():
            delta_n = manufacturing()
            image = forward_image(solver, sphere, illumination, delta_n, distance)
            mse_value = float(optics_mse(image, target))
            region = target > (target.max() * 0.1)
            concentration = float(image[region].sum() / image.sum().clamp_min(1e-30))
            if mse_value < best_mse:
                best_mse = mse_value
                atomic_save(best_file, {
                    'config': config, 'epoch': epoch,
                    'delta_n': delta_n.detach().cpu(),
                    'n_volume': build_refractive_index_volume(sphere, delta_n).detach().cpu(),
                    'target': target.detach().cpu(),
                    'split_baseline': baseline.detach().cpu(),
                    'split_optimized': image.detach().cpu(),
                    'baseline_mse': baseline_mse, 'optimized_mse': mse_value,
                })
        atomic_save(latest, {
            'config': config, 'epoch': epoch,
            'manufacturing': manufacturing.state_dict(),
            'optimizer': optimizer.state_dict(), 'best_mse': best_mse,
        })
        with history_file.open('a', newline='') as file:
            csv.writer(file).writerow([epoch, mse_value, best_mse, concentration, lr])
        print(f'epoch={epoch} physical_MSE={mse_value:.8g} best={best_mse:.8g} '
              f'concentration={concentration:.3%}', flush=True)
    print(f'Best design saved to {best_file}')


def validate(args):
    output = resolve_output(args.output)
    best = torch.load(output / 'best_design.pt', map_location='cpu', weights_only=False)
    config = best['config']
    sphere, illumination, manufacturing, target = setup(config, torch.device('cpu'))
    delta_n = best['delta_n'].to(torch.float64)
    n_optimized = build_refractive_index_volume(sphere, delta_n).detach().numpy()
    n_baseline = build_refractive_index_volume(sphere, torch.zeros_like(delta_n)).detach().numpy()
    solver = MaxwellSolver(
        resolution_per_um=args.meep_resolution,
        pml_um=args.pml_um,
        air_padding_um=args.air_padding_um,
        run_after_sources=args.run_after_sources,
        max_estimated_cells=args.max_cells,
    )
    checkpoint_dir = output / 'maxwell_checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    air_mean = None
    for case in ('air', 'baseline', 'optimized'):
        case_dir = checkpoint_dir / case
        case_dir.mkdir(exist_ok=True)
        if (case_dir / 'history.jsonl').exists() and not args.overwrite_validation:
            raise FileExistsError(f'{case_dir} already contains checkpoint history; use --overwrite-validation or another output directory')
        if args.overwrite_validation:
            for old in case_dir.glob('checkpoint_*.npz'):
                old.unlink()
            (case_dir / 'history.jsonl').unlink(missing_ok=True)
        n_volume = n_optimized if case == 'optimized' else n_baseline
        def on_checkpoint(record, fields, flux, irradiance):
            # Physical detector coordinates match split-step transverse grid.
            image = None
            mse = None
            concentration = None
            if irradiance is not None:
                image = observe(torch.from_numpy(irradiance).to(torch.float64), target.shape).numpy()
                mse = float(optics_mse(torch.from_numpy(image), target))
                region = target > (target.max() * 0.1)
                concentration = float(torch.from_numpy(image)[region].sum() / max(image.sum(), 1e-30))
            arrays = dict(flux=flux, Ex=fields['Ex'], Ey=fields['Ey'],
                          Hx=fields['Hx'], Hy=fields['Hy'])
            if image is not None:
                arrays['irradiance'] = image
            atomic_npz(case_dir / f"checkpoint_{record['checkpoint']:03d}.npz", **arrays)
            record['physical_mse'] = mse
            record['concentration'] = concentration
            with (case_dir / 'history.jsonl').open('a') as file:
                file.write(json.dumps(record) + '\n')
            print(f"{case} checkpoint={record['checkpoint']} t={record['meep_time']:.2f} "
                  f"MSE={mse} flux_change={record['flux_change']} "
                  f"complex_change={record['complex_change']}", flush=True)
        result = solver.run_checkpointed(
            n_volume=n_volume, voxel_size=sphere.voxel_size,
            illumination=illumination, include_object=(case != 'air'),
            distance_after_volume=config['detector_distance_um'] * 1e-6,
            reference_flux_mean=air_mean,
            max_checkpoints=args.max_checkpoints,
            checkpoint_interval=args.checkpoint_interval,
            tolerance=args.tolerance,
            consecutive_passes=args.consecutive_passes,
            callback=on_checkpoint,
        )
        if case == 'air':
            air_mean = result['reference_mean']
            if air_mean <= 0:
                raise RuntimeError('Air reference has nonpositive flux')
            cv = float(np.std(result['flux']) / abs(air_mean))
            if cv > solver.reference_cv_tolerance:
                raise RuntimeError(f'Air reference CV={cv:.3%} exceeds tolerance')
        final_mse = None
        if case != 'air':
            image = observe(torch.from_numpy(result['irradiance']).to(torch.float64), target.shape)
            final_mse = float(optics_mse(image, target))
        summaries[case] = dict(
            converged=result['converged'],
            checkpoints=len(result['history']), physical_mse=final_mse,
        )
        (checkpoint_dir / 'summary.json').write_text(json.dumps(summaries, indent=2))
    a = summaries['baseline']['physical_mse']
    b = summaries['optimized']['physical_mse']
    print(f'Baseline Maxwell physical MSE: {a:.8g}')
    print(f'Optimized Maxwell physical MSE: {b:.8g}')
    print(f'Maxwell MSE improvement: {100*(a-b)/a:.3f}%')
    print('Convergence:', {k:v['converged'] for k,v in summaries.items()})
    if not all(v['converged'] for v in summaries.values()):
        print('WARNING: One or more Maxwell cases remain numerically unconverged.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    o = sub.add_parser('optimize')
    o.add_argument('--output', default=None, help='Relative paths are resolved under results/; default results/test_28_v5')
    o.add_argument('--device', default='cpu')
    o.add_argument('--polarization', choices=['s','p','x','y'], default='s')
    o.add_argument('--epochs', type=int, default=1500)
    o.add_argument('--lr', type=float, default=0.025)
    o.add_argument('--lr-decay-every', type=int, default=500)
    o.add_argument('--save-every', type=int, default=25)
    o.add_argument('--resume', action='store_true')
    o.add_argument('--diameter-um', type=float, default=10.0)
    o.add_argument('--voxel-um', type=float, default=0.2)
    o.add_argument('--padding-fraction', type=float, default=0.5)
    o.add_argument('--wavelength-nm', type=float, default=550.0)
    o.add_argument('--incident-irradiance', type=float, default=120.0)
    o.add_argument('--max-delta-n', type=float, default=0.003)
    o.add_argument('--sigma-xy-um', type=float, default=0.4)
    o.add_argument('--sigma-z-um', type=float, default=0.8)
    o.add_argument('--initial-strength', type=float, default=0.01)
    o.add_argument('--target-x-um', type=float, default=1.0)
    o.add_argument('--target-sigma-um', type=float, default=0.7)
    o.add_argument('--target-power-fraction', type=float, default=0.5)
    o.add_argument('--detector-distance-um', type=float, default=0.5)
    v = sub.add_parser('validate')
    v.add_argument('--output', default=None, help='Relative paths are resolved under results/; default results/test_28_v5')
    v.add_argument('--meep-resolution', type=int, default=10)
    v.add_argument('--max-cells', type=int, default=12000000)
    v.add_argument('--pml-um', type=float, default=0.6)
    v.add_argument('--air-padding-um', type=float, default=1.0)
    v.add_argument('--run-after-sources', type=float, default=42.0)
    v.add_argument('--checkpoint-interval', type=float, default=10.0)
    v.add_argument('--max-checkpoints', type=int, default=40)
    v.add_argument('--tolerance', type=float, default=0.01)
    v.add_argument('--consecutive-passes', type=int, default=2)
    v.add_argument('--overwrite-validation', action='store_true')
    i = sub.add_parser('import-v4', help='Copy existing v4 best design into results/test_28_v5')
    i.add_argument('--source', required=False, help='Path to existing v4 best_design.pt', default="results/test_28_v4_results/best_design.pt",)
    i.add_argument('--output', default="results/test_28_v5_results")
    args = p.parse_args()
    if args.mode == 'optimize':
        optimize(args)
    elif args.mode == 'validate':
        validate(args)
    else:
        import_v4_design(args)


if __name__ == '__main__':
    main()
