"""A/B metrics must not conflate training loss, deterministic flux, and MC."""
import unittest
from tools.refinement_metric_report import summarize

class MetricReportTests(unittest.TestCase):
    def test_independent_scoring_and_training_separated(self):
        data={'convergence':{'initial_loss':2.1,'best_loss':0.3,'attempted_iterations':500},
              'quality':{'version':'rune-detail-v1'},
              'validation':{'checks':[
                  {'rays':1_000_000,'seed':7,'original':{'raw':.5,'edge':.1,'highpass':.1,'capture':1},
                    'candidate':{'raw':.6,'edge':.2,'highpass':.2,'capture':1}},
                  {'rays':10_000_000,'seed':7,'original':{'raw':.80,'edge':.60,'highpass':.50,'capture':1.},
                    'candidate':{'raw':.90,'edge':.70,'highpass':.65,'capture':.999}},
                  {'rays':10_000_000,'seed':19,'original':{'raw':.82,'edge':.62,'highpass':.52,'capture':1.},
                    'candidate':{'raw':.94,'edge':.72,'highpass':.67,'capture':.999}},
              ]}}
        r=summarize(data)
        self.assertEqual(r['training']['initial_loss'],2.1)
        self.assertEqual(r['training']['best_loss'],0.3)
        self.assertIsNone(r['deterministic_flux_1b'])
        self.assertAlmostEqual(r['independent_monte_carlo']['original']['raw'],.81)
        self.assertAlmostEqual(r['independent_monte_carlo']['refined']['raw'],.92)
        self.assertEqual(r['independent_monte_carlo']['seeds'],[7,19])
        flux={'renderer':'independent_forward_exact_flux_1b','pixels':256,
              'original':{'correlation':0.82},'refined':{'correlation':0.95},'delta':{'correlation':.13}}
        combined=summarize(data,flux)
        self.assertEqual(combined['deterministic_flux_1b']['pixels'],256)
        self.assertAlmostEqual(combined['deterministic_flux_1b']['delta']['correlation'],.13)

    def test_wrong_flux_renderer_rejected(self):
        with self.assertRaisesRegex(ValueError,'independent 1B'):
            summarize({}, {'renderer':'training_flux'})

if __name__=='__main__':unittest.main()
