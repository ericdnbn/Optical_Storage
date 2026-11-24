"""Unit tests for additive V6 4x3 initializer/refinement experiment."""
import unittest
from unittest.mock import patch
import numpy as np
from types import SimpleNamespace

from experiments.ot_free_xyz.benchmark_v6 import (
    INITIALIZERS, METHODS, FULL_PLANS, plan,stage_sizes,
    interpolate_vertices,basis_surfaces_v6,parser,run_v6)
from experiments.ot_free_xyz.optimize import rectangular_mesh
from experiments.ot_free_xyz.v6_irradiance import weighted_potential,apply_correction

class V6MatrixTests(unittest.TestCase):
    def test_twelve_expected_combinations(self):
        self.assertEqual(len(INITIALIZERS)*len(METHODS),12)
        self.assertEqual(INITIALIZERS,('poisson','poisson_corrected','ot_ceres','saved_1c'))
        self.assertEqual(METHODS,('A','B','C'))

    def test_exact_200_budget_all_plans(self):
        self.assertEqual(FULL_PLANS['A'],(200,))
        self.assertEqual(FULL_PLANS['B'],(25,25,25,125))
        self.assertEqual(FULL_PLANS['C'],(50,50,100))
        for k in METHODS:
            self.assertEqual(sum(plan(k)),200)

    def test_300_is_not_accepted(self):
        args=parser().parse_args(['--budget','300'])
        with self.assertRaisesRegex(ValueError,'exactly 200'):
            run_v6(args,progress=lambda x:None)

    def test_test_only_budgets(self):
        self.assertEqual(plan('A',12),(12,))
        self.assertEqual(plan('B',12),(2,2,2,6))
        self.assertEqual(plan('C',12),(3,3,6))
        with self.assertRaises(ValueError):plan('B',300)

    def test_resolution_no_implicit_downsampling(self):
        self.assertEqual(stage_sizes(256,352),((64,88),(128,176),(256,352)))
        with self.assertRaises(ValueError):stage_sizes(32,44)
        self.assertEqual(stage_sizes(32,44,allow_small_test=True),((8,11),(16,22),(32,44)))

    def test_true_xyz_prolongation(self):
        cols,rows=16,24;w=.0635;h=.0889
        xy,_=rectangular_mesh(cols,rows,w,h)
        y,x=np.meshgrid(np.linspace(0,1,rows),np.linspace(0,1,cols),indexing='ij')
        v=np.column_stack((xy,np.full(cols*rows,.004)))
        v[:,0]+=2e-6*(np.sin(np.pi*x)*np.sin(np.pi*y)).ravel()
        v[:,2]+=(1e-5*x*y).ravel()
        fine=interpolate_vertices(v,cols,rows,32,48,w,h)
        regular,_=rectangular_mesh(32,48,w,h)
        self.assertGreater(float(np.max(fine[:,0]-regular[:,0])),1e-6)
        self.assertGreater(float(np.ptp(fine[:,2])),1e-6)
        self.assertTrue(np.allclose(fine.reshape(48,32,3)[0,:,:2],regular.reshape(48,32,2)[0],atol=1e-15))

    def test_true_64_nested_modes(self):
        old=[]
        for count in (24,48,64):
            basis,modes=basis_surfaces_v6(16,24,count)
            self.assertEqual(basis.shape,(count,24,16))
            self.assertEqual(modes[:len(old)],old)
            self.assertEqual(len(set(modes)),count)
            old=modes

    def test_neumann_solver_nontrivial(self):
        y,x=np.indices((24,24))
        source=np.exp(-((x-6)**2+(y-12)**2)/30)+.02
        target=np.exp(-((x-18)**2+(y-12)**2)/30)+.02
        potential,meta=weighted_potential(source,target,.002,.002,floor=.1,maxiter=3000)
        self.assertTrue(np.isfinite(potential).all())
        self.assertGreater(np.ptp(potential),1e-10)
        self.assertLess(meta['relative_residual'],.001)

    def test_weighted_poisson_identity(self):
        arr=np.ones((24,24));arr[6:18,6:18]=4
        potential,_=weighted_potential(arr,arr,.002,.002)
        self.assertLess(np.max(np.abs(potential)),1e-12)

    def test_feedback_accepted_only_on_independent_photometric_improvement(self):
        v=np.array([[0.,0.,.004]])
        def score(vertices,*_):
            z=vertices[0,2]
            return {'dual':{'photometric_score':1-abs(z-.0041)*1e3}},np.ones((16,16))/256
        with (patch('experiments.ot_free_xyz.v6_irradiance.correction_direction',return_value=(np.array([.0001]),{})),
              patch('experiments.ot_free_xyz.v6_irradiance.hard_geometry'),
              patch('experiments.ot_free_xyz.benchmark_v5._score',side_effect=score)):
            updated,meta=apply_correction(v,np.empty((0,3),int),np.ones((16,16)),SimpleNamespace())
            self.assertTrue(meta['accepted'])
            self.assertAlmostEqual(updated[0,2],.0041)
        def reject(vertices,*_):
            return {'dual':{'photometric_score':1-(vertices[0,2]-.004)}},np.ones((16,16))/256
        with (patch('experiments.ot_free_xyz.v6_irradiance.correction_direction',return_value=(np.array([.0001]),{})),
              patch('experiments.ot_free_xyz.v6_irradiance.hard_geometry'),
              patch('experiments.ot_free_xyz.benchmark_v5._score',side_effect=reject)):
            updated,meta=apply_correction(v,np.empty((0,3),int),np.ones((16,16)),SimpleNamespace())
            self.assertFalse(meta['accepted'])
            self.assertTrue(np.array_equal(updated,v))

    def test_parser_has_ten_feedback_passes_by_default(self):
        a=parser().parse_args([])
        self.assertEqual(a.budget,200)
        self.assertEqual(a.poisson_feedback_steps,10)
        self.assertFalse(a.compare_seeded)

    def test_production_disallows_wrong_correction_passes(self):
        a=parser().parse_args(['--poisson-feedback-steps','3'])
        a.saved_run_dir='placeholder'
        with self.assertRaisesRegex(ValueError,'exactly 10'):
            run_v6(a,progress=lambda x:None)

if __name__=='__main__':unittest.main()
