"""Tiny integration checks for the convergence experiment, not performance tests."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
import unittest
from unittest.mock import patch
from solver import solve, common
from problems import setup_problem
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sketch_scaling_20261018"))
from bounded_sketches import make_bounded_sketch
import torch
from threadpoolctl import threadpool_limits


class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def problem_and_sketch(self):
        p=setup_problem(3,3,102,"neumann")
        return p, make_bounded_sketch("otts_r4",p["shape"],32,107)

    def test_control_reproduces_existing_solver(self):
        p,s=self.problem_and_sketch()
        kwargs=dict(seed=20261018,maxit=7,tol=1e-30,round_eps=1e-11)
        a=common.solve(p,s,window=1,image_contraction="fused",**kwargs)
        b=solve(p,s,basis_style="two_round",final_modes=("sequential",),**kwargs)
        self.assertEqual([h["sketched_relative_residual"] for h in a["history"]],
                         [h["sketched_relative_residual"] for h in b["history"]])
        for ga,gb in zip(a["solution"].cores,b["reconstructions"][0]["solution"].cores):
            torch.testing.assert_close(ga,gb,rtol=0,atol=0)

    def test_whole_reconstruction_does_not_consume_sequential_rng(self):
        p,s=self.problem_and_sketch()
        kwargs=dict(seed=20261018,maxit=7,tol=1e-30,round_eps=1e-11)
        a=solve(p,s,final_modes=("whole","sequential"),**kwargs)
        b=solve(p,s,final_modes=("sequential",),**kwargs)
        self.assertEqual(a["history"][-1]["sketched_relative_residual"],b["history"][-1]["sketched_relative_residual"])
        for ga,gb in zip(a["reconstructions"][1]["solution"].cores,b["reconstructions"][0]["solution"].cores):
            torch.testing.assert_close(ga,gb,rtol=0,atol=0)

    def test_pure_rr_path_has_no_deterministic_rounding(self):
        p,s=self.problem_and_sketch()
        with patch.object(common.core,"ttn_round",side_effect=AssertionError("Deterministic rounding forbidden")), \
             patch.object(common,"diagnose",side_effect=AssertionError("No in-solver diagnostic")):
            result=solve(p,s,seed=20261018,maxit=7,tol=1e-30,round_eps=1e-11)
        summary=result["summary"]
        self.assertIsNone(summary["iteration_error"])
        self.assertEqual(summary["local_round_stats"]["single_calls"],0)
        self.assertEqual(summary["local_round_stats"]["sum_calls"],6)
        self.assertEqual(result["reconstructions"][0]["reconstruction_status"],"ok")
        self.assertEqual(result["reconstructions"][0]["final_round_stats"]["sum_calls"],1)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        unittest.main(verbosity=2)
