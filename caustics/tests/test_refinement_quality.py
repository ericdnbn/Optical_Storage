"""Update 2: deterministic optical-quality scoring regression tests."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from refinement_quality import (WEIGHTS, optical_index, quality_from_checks,
                                enrich_refinement_report)


def pair(seed, rays=10_000_000, gain=0.1):
    a = {'edge': .5, 'raw': .92, 'highpass': .54, 'capture': 1.0,
         'coarse': .95}
    b = {'edge': .5 + gain, 'raw': .92 + gain/5,
         'highpass': .54 + gain/2, 'capture': .9999,
         'coarse': .96}
    return {'rays': rays, 'seed': seed, 'original': a, 'candidate': b,
            'delta': {'edge': gain}}


class QualityTests(unittest.TestCase):
    def test_index_range_and_weights(self):
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0)
        self.assertAlmostEqual(optical_index({'edge': 1, 'raw':1,
             'highpass':1,'capture':1}), 100)
        self.assertAlmostEqual(optical_index({'edge': -1, 'raw':-1,
             'highpass':-1,'capture':0}), 0)

    def test_five_seeds_confirm_strong_gain(self):
        checks = [pair(7,1_000_000,.05), pair(7,5_000_000,.08)]
        checks += [pair(s, gain=.1 + i*.0001) for i,s in
                   enumerate([7,19,31,43,59])]
        s = quality_from_checks(checks)
        self.assertEqual(s['classification'], 'confirmed_improvement')
        self.assertEqual(s['high_ray_seed_count'], 5)
        self.assertGreater(s['comparison']['mean_delta_points'], 0)
        self.assertGreater(s['comparison']['approximate_95pct_t_interval_points'][0], 0)
        self.assertAlmostEqual(sum(s['comparison']['mean_contributions_points'].values()),
                               s['comparison']['mean_delta_points'], places=8)
        self.assertEqual([x['rays'] for x in s['comparison']['by_ray_count']],
                         [1_000_000, 5_000_000, 10_000_000])

    def test_two_seeds_remain_tentative_for_legacy(self):
        checks = [pair(7), pair(19,gain=.101)]
        q = quality_from_checks(checks)
        self.assertEqual(q['classification'], 'tentative_improvement')
        self.assertEqual(q['high_ray_seed_count'], 2)

    def test_repeated_negative_effect(self):
        checks = [pair(seed, gain=-.05-i*.0001) for i,seed in
                  enumerate([7,19,31,43,59])]
        q = quality_from_checks(checks)
        self.assertEqual(q['classification'], 'confirmed_regression')
        self.assertLess(q['comparison']['approximate_95pct_t_interval_points'][1], 0)

    def test_insufficient_or_no_validation(self):
        self.assertEqual(quality_from_checks([])['classification'], 'not_evaluated')
        q = quality_from_checks([pair(7)])
        self.assertEqual(q['classification'], 'tentative_improvement')
        self.assertIsNone(q['comparison']['approximate_95pct_t_interval_points'])

    def test_invalid_duplicate_seed_and_metric(self):
        with self.assertRaises(ValueError):
            quality_from_checks([pair(7),pair(7)])
        bad=pair(7); bad['candidate']['edge']=2.0
        with self.assertRaises(ValueError):
            quality_from_checks([bad])

    def test_existing_report_scored_without_mutation(self):
        old={'accepted':True, 'validation':{'checks':[pair(7),pair(19)]}}
        improved=enrich_refinement_report(old)
        self.assertNotIn('quality',old)
        self.assertEqual(improved['quality']['classification'],'tentative_improvement')
        self.assertTrue(improved['accepted'])

    def test_real_uploaded_report_if_present(self):
        path=Path('/mnt/data/refinement(1).json')
        if not path.is_file():
            self.skipTest('User report not available')
        report=json.loads(path.read_text())
        q=enrich_refinement_report(report)['quality']
        self.assertEqual(q['high_ray_seed_count'],2)
        self.assertAlmostEqual(q['comparison']['mean_delta_points'],7.37837417,places=4)
        self.assertAlmostEqual(q['comparison']['mean_raw_deltas']['edge'],.236263723,places=4)


class IndependentEvaluatorTests(unittest.TestCase):
    def test_evaluate_convergence_consumes_new_quality_score(self):
        import render_guided_refinement as refiner
        original = {'edge_correlation_raw':.5, 'highpass_correlation_raw':.54,
                    'multiscale_correlation':{'0.0': .92,'0.5':.95},
                    'screen_ray_fraction':1.0}
        candidate = {'edge_correlation_raw':.61, 'highpass_correlation_raw':.59,
                    'multiscale_correlation':{'0.0':.94,'0.5':.96},
                    'screen_ray_fraction':.9999}
        calls=[]
        def fake_trace(args,surface,plate,folder,density,rays,seed):
            calls.append((rays,seed,str(surface)))
            return candidate if str(surface)=='candidate' else original
        config=SimpleNamespace(validation_levels='1000000,5000000,10000000',
                               validation_seeds='7,19,31,43,59',
                               min_detail_improvement=0.002)
        with patch.object(refiner,'independently_raytrace',fake_trace):
            result=refiner.evaluate_convergence(config,'original','plate',
                            'candidate','plate2','density',Path('/tmp/rune_fake'))
        self.assertTrue(result['accepted'])
        self.assertEqual(len(calls),14) # seven paired comparisons
        self.assertEqual(result['quality']['classification'],'confirmed_improvement')
        self.assertGreater(result['quality']['comparison']['mean_delta_points'],0)


if __name__=='__main__': unittest.main()
