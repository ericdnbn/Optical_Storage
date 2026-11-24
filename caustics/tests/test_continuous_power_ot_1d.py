"""Mathematical/geometry tests for continuous semi-discrete power OT."""
import unittest
import numpy as np
from optics.continuous_power_ot import (ContinuousPowerTransport,clip,polygon_moments,
                                          raster_moments)


class PowerDiagramOTTests(unittest.TestCase):
    def test_green_theorem_moments_rectangle(self):
        p=np.array([[0,0],[1,0],[1,1],[0,1]],float)
        a,x,y,r=polygon_moments(p)
        self.assertAlmostEqual(a,1,12)
        self.assertAlmostEqual(x,.5,12)
        self.assertAlmostEqual(y,.5,12)
        self.assertAlmostEqual(r,2/3,12)

    def test_polygon_split_through_raster_pixels(self):
        p=np.array([[0,0],[.3,0],[.3,1],[0,1]],float)
        img=np.ones((4,6),float)/24
        mass,mx,my,r=raster_moments(p,img)
        self.assertAlmostEqual(mass,.3,12)
        self.assertAlmostEqual(mx/mass,.15,12)
        self.assertAlmostEqual(my/mass,.5,12)

    def test_unequal_capacities_power_cells_exact(self):
        sites=np.array([[.25,.5],[.75,.5]])
        solver=ContinuousPowerTransport(sites,[.3,.7],np.ones((8,8)))
        s=solver.solve(maxiter=35,l1_tolerance=1e-8)
        self.assertTrue(s.converged)
        self.assertAlmostEqual(s.masses[0],.3,9)
        self.assertAlmostEqual(s.centroids[0,0],.15,9)
        self.assertAlmostEqual(s.centroids[1,0],.65,9)
        self.assertAlmostEqual(s.mass_sum,1.,12)

    def test_quadratic_dual_gradient_agrees_finite_difference(self):
        pts=np.array([[.15,.20],[.80,.15],[.18,.85],[.87,.82],[.52,.55]],float)
        density=np.arange(1,101,dtype=float).reshape(10,10)
        solver=ContinuousPowerTransport(pts,np.ones(5),density,initial_neighbors=1)
        w=np.array([-.013,.018,.004,.006,-.015])
        _,grad=solver.evaluate(w)
        for j in range(len(w)):
            eps=5e-7
            high=w.copy();high[j]+=eps
            low=w.copy();low[j]-=eps
            numerical=(solver.evaluate(high)[0]-solver.evaluate(low)[0])/(2*eps)
            self.assertAlmostEqual(numerical,grad[j],places=6)

    def test_certificate_matches_global_all_sites(self):
        """Against O(N^2) all-halfplane clipping, even with nonlocal potentials."""
        rng=np.random.default_rng(72)
        sites=rng.uniform(.08,.92,(45,2))
        weights=rng.uniform(-.02,.02,45)
        solver=ContinuousPowerTransport(sites,np.ones(45),np.ones((10,12)),initial_neighbors=3)
        from optics.continuous_power_ot import intersect_power
        for i in range(45):
            actual=solver.cell(i,weights)
            brute=solver.domain.copy()
            for j in range(45):
                if i!=j:brute=intersect_power(brute,sites[i],sites[j],weights[i],weights[j])
            a=polygon_moments(actual)[0]
            b=polygon_moments(brute)[0]
            self.assertAlmostEqual(a,b,places=9)
        self.assertAlmostEqual(solver.evaluate(weights)[1].sum(),0,places=9)

    def test_discrete_pixel_center_assignment_is_not_used(self):
        """Target with only four pixels still allocates continuous fractional masses."""
        s=ContinuousPowerTransport(np.array([[.2,.5],[.8,.5]]),[.3,.7],np.ones((2,2)))
        out=s.solve(maxiter=40,l1_tolerance=1e-8)
        self.assertAlmostEqual(out.masses[0],.3,9)
        self.assertAlmostEqual(out.mass_sum,1,12)

    def test_invalid_duplicate_centers_rejected(self):
        with self.assertRaisesRegex(ValueError,'Coincident'):
            ContinuousPowerTransport(np.array([[.1,.3],[.1,.3]]),[.5,.5],np.ones((4,4)))

if __name__=='__main__':unittest.main()
