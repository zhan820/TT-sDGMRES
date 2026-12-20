"""Independent small dense verification of the stress TT fixture."""
import unittest
from stress_problems import (make_stress_problem, audit_stress, operator_audit_stress,
                              np, common, core)


class StressFixtureTests(unittest.TestCase):
    def test_dense_spectrum_projector_and_drazin(self):
        for shear in (0.,4.,16.):
            p=make_stress_problem(n=4,d=2,shear=shear)
            units=[common._rank_one([np.eye(n)[:,i] for n,i in zip(p['shape'],indices)])
                   for indices in np.ndindex(p['shape'])]
            a=np.column_stack([p['action'](e).dense().numpy().reshape(-1) for e in units])
            q=p['constant'].dense().numpy().reshape(-1)
            ell=p['left'].dense().numpy().reshape(-1)
            projector=np.outer(q,ell)
            ref=p['reference'].dense().numpy().reshape(-1)
            b=p['b'].dense().numpy().reshape(-1)
            self.assertEqual(np.linalg.matrix_rank(a,tol=1e-9),15)
            self.assertEqual(np.linalg.matrix_rank(a@a,tol=1e-9),15)
            ev=np.linalg.eigvals(a)
            self.assertTrue(np.min(ev.real)<-.1 and np.max(ev.real)>.1)
            self.assertLess(np.max(abs(ev.imag)),1e-8)
            self.assertLess(np.linalg.norm(a@q),1e-12)
            self.assertLess(np.linalg.norm(ell@a),1e-9)
            self.assertLess(np.linalg.norm(projector@projector-projector),1e-8)
            self.assertAlmostEqual(np.linalg.norm(projector,2),(1+shear**2),places=9)
            self.assertAlmostEqual(np.linalg.norm(a),p['operator_frobenius'],places=10)
            self.assertAlmostEqual(np.linalg.norm(a@a),p['transformed_operator_frobenius'],places=9)
            expected=np.linalg.solve(a+projector,b-projector@b)
            self.assertLess(np.linalg.norm(expected-ref),2e-8)
            self.assertLess(abs(ell@ref),1e-10)
            diagnostics=audit_stress(p,p['reference'])
            self.assertLess(diagnostics['drazin_relative_error'],1e-13)
            self.assertLess(diagnostics['true_transformed_residual'],1e-12)

    def test_oblique_metric_scaling(self):
        p=make_stress_problem(n=4,d=2,shear=4.)
        eps=1e-7
        direction=p['left'].scaled(1./np.sqrt(core.ttn_inner(p['left'],p['left'])))
        x=core.ttn_axpy(p['reference'],direction,eps,eps=None)
        diagnostic=audit_stress(p,x)
        self.assertAlmostEqual(diagnostic['drazin_relative_error'],eps,delta=1e-14)
        self.assertAlmostEqual(diagnostic['null_relative_error'],eps*17,delta=1e-13)
        self.assertAlmostEqual(diagnostic['distance_to_range_relative'],eps,delta=1e-14)

    def test_few_mixed_spectrum_and_index(self):
        p=make_stress_problem(n=4,d=2,shear=4.,spectrum='few_mixed')
        units=[common._rank_one([np.eye(n)[:,i] for n,i in zip(p['shape'],indices)])
               for indices in np.ndindex(p['shape'])]
        a=np.column_stack([p['action'](e).dense().numpy().reshape(-1) for e in units])
        eigenvalues=np.linalg.eigvals(a)
        unique=np.unique(np.round(eigenvalues.real,9))
        self.assertLess(np.max(abs(eigenvalues.imag)),1e-8)
        self.assertEqual(len(unique),6)
        self.assertEqual(p['metadata']['distinct_nonzero_eigenvalues'],5)
        self.assertEqual(np.linalg.matrix_rank(a,tol=1e-9),15)
        self.assertEqual(np.linalg.matrix_rank(a@a,tol=1e-9),15)
        np.testing.assert_allclose(unique,np.array([-4.,-3.,0.,1.,4.,5.])/5,atol=1e-8)
        # Changing only local eigenvalue multiplicities preserves manufactured
        # reference and the random rotation stream, as required for the control.
        old=make_stress_problem(n=4,d=2,shear=4.)
        np.testing.assert_array_equal(p['reference'].dense().numpy(),old['reference'].dense().numpy())
        self.assertEqual(p['metadata']['case'],'oblique_few_mixed_shear_4')
        self.assertLess(audit_stress(p,p['reference'])['true_transformed_residual'],1e-12)


if __name__=='__main__':
    unittest.main(verbosity=2)
