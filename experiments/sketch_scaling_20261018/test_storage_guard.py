"""Check that the optional storage guard never reports false convergence."""
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/sketch_comparison_20261018'))
from problem_solver import setup_problem,solve,core
from bounded_sketches import make_bounded_sketch
import torch
from threadpoolctl import threadpool_limits


class StorageGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_tiny_cap_is_a_resource_stop(self):
        problem=setup_problem(4,3,901)
        sk=make_bounded_sketch('kr',problem['shape'],32,12)
        result=solve(problem,sk,maxit=6,tol=1e-12,round_eps=1e-8,window=4,
                     seed=91,max_seconds=60,max_basis_bytes=1)
        s=result['summary']
        self.assertEqual(s['status'],'basis_storage_limit')
        self.assertEqual(s['iterations'],1)
        self.assertEqual(s['physical_residual_checks_in_solver'],0)

    def test_nonbinding_cap_preserves_computation(self):
        problem=setup_problem(4,3,901)
        common=dict(maxit=6,tol=1e-12,round_eps=1e-8,window=4,seed=91,max_seconds=60)
        a=solve(problem,make_bounded_sketch('kr',problem['shape'],32,12),**common)
        b=solve(problem,make_bounded_sketch('kr',problem['shape'],32,12),max_basis_bytes=1024**3,**common)
        self.assertEqual(a['summary']['status'],b['summary']['status'])
        self.assertEqual(a['summary']['iterations'],b['summary']['iterations'])
        for ga,gb in zip(a['solution'].cores,b['solution'].cores):
            torch.testing.assert_close(ga,gb,rtol=0,atol=0)


if __name__=='__main__':
    with threadpool_limits(limits=1):unittest.main()
