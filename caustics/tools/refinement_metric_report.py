#!/usr/bin/env python3
"""Read-only, clearly separated summary of refinement loss and independent metrics.

Flux metrics must be supplied from the independent 1B comparison utility; no
training-renderer values are mislabeled as independent validation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(refinement: dict, flux: dict | None = None) -> dict:
    conv=refinement.get('convergence') or {}
    checks=(refinement.get('validation') or {}).get('checks') or []
    report={
        'training': {
            'interpretation':'weighted differentiable flux-rendering objective (not Monte Carlo loss)',
            'initial_loss':conv.get('initial_loss',refinement.get('initial_surrogate_loss')),
            'best_loss':conv.get('best_loss',refinement.get('best_surrogate_loss')),
            'stopping_reason':conv.get('stopping_reason'),
            'accepted_steps':conv.get('accepted_steps'),
            'attempted_iterations':conv.get('attempted_iterations'),
        },
        'deterministic_flux_1b': None,
        'independent_monte_carlo': None,
        'ray_tracing_verification': {
            'status':(refinement.get('validation') or {}).get('status') or ('completed' if checks else 'not_run'),
            'classification':(refinement.get('quality') or {}).get('classification','not_evaluated'),
            'reason':(refinement.get('validation') or {}).get('reason'),
            'parent_status':(refinement.get('continuation_validation') or {}).get('status'),
            'parent_classification':((refinement.get('continuation_validation') or {}).get('quality') or {}).get('classification'),
            'acceptance_gate':False,
        },
    }
    if flux is not None:
        if flux.get('renderer') != 'independent_forward_exact_flux_1b':
            raise ValueError('Flux comparison must come from independent 1B renderer')
        report['deterministic_flux_1b'] = {
            'interpretation':'independent, incident-normalized deterministic irradiance vs same prepared target',
            'pixels':flux.get('pixels'), 'quality_index':flux.get('quality_index'),
            'original':flux.get('original'),
            'refined':flux.get('refined'), 'delta':flux.get('delta'),
        }
    if checks:
        top=max(int(c['rays']) for c in checks)
        subset=[c for c in checks if int(c['rays']) == top]
        metrics=('raw','edge','highpass','capture')
        original={k:mean(float(c['original'][k]) for c in subset) for k in metrics}
        candidate={k:mean(float(c['candidate'][k]) for c in subset) for k in metrics}
        quality=refinement.get('quality') or {}
        comparison=quality.get('comparison') or {}
        report['independent_monte_carlo']={
            'interpretation':'mean unsmoothed ray-trace metrics over independent paired highest-ray seeds',
            'rays_per_surface_per_seed':top,
            'seeds':[int(c['seed']) for c in subset],
            'original':original, 'refined':candidate,
            'delta':{k:candidate[k]-original[k] for k in metrics},
            'quality_index':{
                'classification':quality.get('classification'),
                'original':comparison.get('original_mean_index'),
                'refined':comparison.get('candidate_mean_index'),
                'delta_points':comparison.get('mean_delta_points'),
                'contributions_points':comparison.get('mean_contributions_points'),
                'weights':quality.get('weights'),
                'approximate_95pct_t_interval_points':comparison.get('approximate_95pct_t_interval_points'),
            },
        }
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--flux-comparison',type=Path,default=None,
                        help='Optional comparison.json produced by tools/compare_flux_refinement.py')
    opts=parser.parse_args()
    ref=opts.run_dir.expanduser().resolve()/'refinement/refinement.json'
    if not ref.is_file():
        parser.error('Cannot find refinement/refinement.json in the supplied run directory')
    refinement=json.loads(ref.read_text())
    flux=json.loads(opts.flux_comparison.expanduser().read_text()) if opts.flux_comparison else None
    print(json.dumps(summarize(refinement,flux),indent=2))

if __name__=='__main__':main()
