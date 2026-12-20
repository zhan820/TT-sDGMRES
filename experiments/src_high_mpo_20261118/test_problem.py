import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
os.environ['OMP_NUM_THREADS']='1'
import unittest
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from problem import setup_problem,tt_to_dense,core
torch.set_num_threads(1)


class ProblemTests(unittest.TestCase):
    def test_small_independent_matrix_and_nullspace(self):
        p=setup_problem(n=3,d=3,terms=4)
        identity=np.eye(27)
        matrix=np.column_stack([p['dense_action'](identity[:,i]) for i in range(27)])
        self.assertLess(np.linalg.norm(matrix-matrix.T),1e-13)
        lam=np.linalg.eigvalsh(matrix)
        self.assertLess(abs(lam[0]),2e-14)
        self.assertGreater(lam[1],.02-1e-13)
        v=tt_to_dense(p['reference'])
        self.assertLess(np.linalg.norm(tt_to_dense(p['action'](p['reference']))-matrix@v),1e-13)
        q=tt_to_dense(p['constant'])
        self.assertLess(np.linalg.norm(matrix@q),2e-14)
        self.assertLess(abs(q@v),1e-14)
        self.assertLess(np.linalg.norm(tt_to_dense(p['b'])-matrix@v-.1*q),2e-13)

    def test_default_operator_has_actual_rank_sixteen(self):
        p=setup_problem()
        self.assertEqual(p['metadata']['rank_audit']['numerical_operator_ranks'],[16]*4)
        self.assertLess(p['metadata']['max_local_constant_defect'],1e-13)


if __name__=='__main__':
    with threadpool_limits(limits=1):unittest.main()
