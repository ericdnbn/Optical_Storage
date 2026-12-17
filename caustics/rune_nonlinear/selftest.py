"""Non-destructive numerical regression and end-to-end smoke tests."""
import tempfile,unittest
from pathlib import Path
from dataclasses import asdict
import numpy as np
from .run import Config,configure,run,target_load,faces,optical
from . import solver as s,numerics as n
from .physical import MeshFeasibility
from .spectral import row_weights
from .multigrid import get_preconditioner
from .io_utils import dump,load,sha

class TestNative(unittest.TestCase):
    def setUp(self):
        self.cfg=Config(columns=24,rows=32,detector_columns=24,detector_rows=32,method='multigrid',inexact=True,tangent_predictor=True,goal=.03,steps_per_trial=3,linear_maxiter=25,max_trials=4)
        self.t=np.ones((32,24));self.t[8:24,8:16]=10;self.t/=self.t.sum();self.eq=s.equation(self.t,self.cfg.profile(),(32,24));configure(self.eq,self.cfg);self.v=n.seed(self.eq)
    def test_jacobian(self):
        e=self.eq;z=self.v[:,2].reshape(e.shape);rng=np.random.default_rng(19);d=rng.normal(size=z.size);eps=1e-3;f=.2
        a=e.jacobian(z,f)@d;b=(e.residual(z+eps*d.reshape(e.shape)*1e-6,f)[0]-e.residual(z-eps*d.reshape(e.shape)*1e-6,f)[0])/(2*eps)
        # Bilinear density derivative at interpolation kinks need not be unique.
        self.assertLess(np.linalg.norm(a-b)/np.linalg.norm(b),1e-3)
    def test_mg_adjoint_reuse(self):
        e=self.eq;z=self.v[:,2].reshape(e.shape);J=e.jacobian(z,0);W=row_weights(e);P,_=get_preconditioner(e,z,J,W);rng=np.random.default_rng(17);x=rng.normal(size=z.size);y=rng.normal(size=z.size)
        self.assertEqual(e.preconditioner_name,'MG');self.assertLess(abs(x@P.matvec(y)-P.rmatvec(x)@y)/max(abs(x@P.matvec(y)),1),1e-10);self.assertGreater(x@P.matvec(x),0)
        get_preconditioner(e,z,J,W);self.assertFalse(e.preconditioner_info['rebuilt']);self.assertEqual(e.preconditioner_info['uses'],2)
    def test_corner(self):
        e=self.eq;z=self.v[:,2].reshape(e.shape);f=.1;det,G=s.corner_data(e,z);d=np.random.default_rng(3).normal(size=z.size);eps=1e-3
        a=s.corner_data(e,z+eps*d.reshape(e.shape)*1e-6)[0];b=s.corner_data(e,z-eps*d.reshape(e.shape)*1e-6)[0]
        self.assertLess(np.linalg.norm((a-b)/(2*eps)-G@d)/np.linalg.norm(G@d),1e-5)
        R=e.residual(z,f)[0];J=e.jacobian(z,f);W=row_weights(e);K,lift,d0,m=s.projected_operator(e,z,R,J,W,G[:1],np.array([.01]));rng=np.random.default_rng(11);x=rng.normal(size=K.shape[1]);y=rng.normal(size=K.shape[0]);a=K.matvec(x)@y;b=x@K.rmatvec(y);self.assertLess(abs(a-b)/max(abs(a),abs(b),1),1e-8);self.assertLess(abs(G[:1]@(d0+lift(x))-.01).max(),1e-8)
    def test_effective(self):
        T=self.eq.density;img=(.3+.7*T)/T.size;m=s.effective_density(img,T,.8);self.assertAlmostEqual(m['effective_fraction'],.7);self.assertAlmostEqual(m['gap_fraction'],.1)
        streak,halt,decision=s.stop_decision(dict(effective_fraction=.5,gap_fraction=.12),dict(effective_fraction=.5),2);self.assertTrue(halt)
        self.assertFalse(s.stop_decision(dict(effective_fraction=.5,gap_fraction=.12),dict(effective_fraction=.5),2,enabled=False)[1])
    def test_run_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);dump(p/'config.json',asdict(self.cfg));np.save(p/'target.npy',self.t);run(p);r=load(p/'summary.json');self.assertAlmostEqual(r['requested_fraction'],.03);self.assertIsNotNone(r['optical']);h=sha(p/'checkpoint.npz');run(p,resume=True);self.assertEqual(h,sha(p/'checkpoint.npz'));self.assertTrue((p/'latest.json').is_file())
    def test_faces(self):self.assertTrue(np.array_equal(faces((4,4))[:2],[[0,1,4],[4,1,5]]))

if __name__=='__main__':unittest.main(verbosity=2)
