"""Small independent dense oracles for the core-only Kronecker-sum projection.

These checks deliberately construct full matrices only for N<=12.  The large
benchmark must never call these helpers.  In particular the reference nearest
sum is an ordinary redundant-design least-squares solve, not a reimplementation
of the production partial-trace formula.
"""
from __future__ import annotations
import os
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
import itertools
import math
import unittest
import projection as subject  # Configure this Windows numerical runtime first.
import numpy as np
from threadpoolctl import threadpool_limits

torch = subject.torch


def kron_all(matrices):
    result = np.ones((1, 1))
    for matrix in matrices:
        result = np.kron(result, matrix)
    return result


def embedded(matrix, mode, shape):
    return kron_all([matrix if mu == mode else np.eye(n) for mu, n in enumerate(shape)])


def dense_to_mpo(matrix, shape):
    """Exact small TT-SVD with all singular directions retained, test inputs only."""
    order = len(shape)
    permutation = [axis for mu in range(order) for axis in (mu, order+mu)]
    work = matrix.reshape(tuple(shape)+tuple(shape)).transpose(permutation)
    left, cores = 1, []
    for mu, n in enumerate(shape[:-1]):
        work = work.reshape(left*n*n, -1)
        u, singular, vh = np.linalg.svd(work, full_matrices=False)
        rank = len(singular)
        cores.append(torch.as_tensor(u.reshape(left, n, n, rank).copy(), dtype=torch.float64))
        work = singular[:, None]*vh
        left = rank
    n = shape[-1]
    cores.append(torch.as_tensor(work.reshape(left, n, n, 1).copy(), dtype=torch.float64))
    return tuple(cores)


def dense_mpo(cores):
    value = cores[0][0]
    for g in cores[1:]:
        value = torch.tensordot(value, g, dims=([-1], [0]))
    value = value[..., 0]
    order = len(cores)
    permutation = tuple(range(0, 2*order, 2))+tuple(range(1, 2*order, 2))
    n = math.prod(int(g.shape[1]) for g in cores)
    return value.permute(permutation).reshape(n, n).detach().numpy()


def dense_design(shape):
    columns = []
    for mu, n in enumerate(shape):
        for i in range(n):
            for j in range(n):
                elementary = np.zeros((n, n))
                elementary[i, j] = 1
                columns.append(embedded(elementary, mu, shape).ravel())
    return np.column_stack(columns)


def partial_trace_enumerated(matrix, shape, mu):
    """Reference definition: sum explicit global entries, without TT contractions."""
    n = shape[mu]
    result = np.zeros((n, n))
    other_modes = [j for j in range(len(shape)) if j != mu]
    for fixed in itertools.product(*(range(shape[j]) for j in other_modes)):
        row = [0]*len(shape)
        for j, index in zip(other_modes, fixed):
            row[j] = index
        for i in range(n):
            for j in range(n):
                column = row.copy()
                row[mu], column[mu] = i, j
                result[i, j] += matrix[np.ravel_multi_index(tuple(row), shape),
                                        np.ravel_multi_index(tuple(column), shape)]
    return result/(math.prod(shape)/n)


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.threads = threadpool_limits(limits=1)
        cls.threads.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.threads.__exit__(None, None, None)

    def test_heterogeneous_nonsymmetric_dense_least_squares_oracle(self):
        shape = (2, 3, 2)
        rng = np.random.default_rng(32017)
        matrix = rng.normal(size=(12, 12))
        cores = dense_to_mpo(matrix, shape)
        np.testing.assert_allclose(dense_mpo(cores), matrix, atol=2e-14)
        result = subject.project_kronecker_sum(cores)
        design = dense_design(shape)
        coefficient = np.linalg.lstsq(design, matrix.ravel(), rcond=None)[0]
        oracle = (design@coefficient).reshape(matrix.shape)
        actual = dense_mpo(result['mpo'])
        np.testing.assert_allclose(actual, oracle, atol=2e-13, rtol=2e-13)
        np.testing.assert_allclose(dense_mpo(result['residual_mpo']), matrix-oracle,
                                   atol=3e-13, rtol=3e-13)
        np.testing.assert_allclose(design.T@(matrix-actual).ravel(), 0, atol=5e-13)
        self.assertAlmostEqual(result['scalar'], np.trace(matrix)/12, places=13)
        for mu, partial in enumerate(result['partials']):
            np.testing.assert_allclose(partial.numpy(), partial_trace_enumerated(matrix, shape, mu),
                                       atol=1e-13, rtol=1e-13)
        expected_norm = np.linalg.norm(matrix)/math.sqrt(12)
        self.assertAlmostEqual(result['input_norm_normalized'], expected_norm, places=12)
        flattened_norm = torch.linalg.vector_norm(subject.flatten_mpo(cores).dense()).item()
        self.assertAlmostEqual(flattened_norm, expected_norm, places=12)
        self.assertAlmostEqual(result['relative_error'], np.linalg.norm(matrix-oracle)/np.linalg.norm(matrix),
                               places=12)

    def test_random_gauge_invariance_and_no_input_mutation(self):
        rng = np.random.default_rng(972)
        shape = (2, 3, 2)
        matrix = rng.normal(size=(12, 12))
        original = dense_to_mpo(matrix, shape)
        gauged = [g.clone() for g in original]
        for mu in range(len(gauged)-1):
            rank = gauged[mu].shape[-1]
            q, _ = np.linalg.qr(rng.normal(size=(rank, rank)))
            gauge = q@np.diag(np.exp(rng.uniform(-.4, .4, size=rank)))
            s = torch.as_tensor(gauge, dtype=torch.float64)
            inv = torch.as_tensor(np.linalg.inv(gauge), dtype=torch.float64)
            gauged[mu] = torch.einsum('aijb,bc->aijc', gauged[mu], s)
            gauged[mu+1] = torch.einsum('ab,bijc->aijc', inv, gauged[mu+1])
        before = [g.clone() for g in gauged]
        np.testing.assert_allclose(dense_mpo(gauged), matrix, atol=3e-14)
        plain = subject.project_kronecker_sum(original)
        changed = subject.project_kronecker_sum(gauged)
        np.testing.assert_allclose(dense_mpo(plain['mpo']), dense_mpo(changed['mpo']), atol=3e-13)
        self.assertAlmostEqual(plain['relative_error'], changed['relative_error'], places=12)
        for g, saved in zip(gauged, before):
            self.assertTrue(torch.equal(g, saved))

    def test_exact_special_sum_recovery_and_idempotence(self):
        shape = (2, 3, 2)
        rng = np.random.default_rng(511)
        local = [rng.normal(size=(n, n)) for n in shape]
        matrix = 1.7*np.eye(12)+sum(embedded(m, mu, shape) for mu, m in enumerate(local))
        result = subject.project_kronecker_sum(dense_to_mpo(matrix, shape))
        np.testing.assert_allclose(dense_mpo(result['mpo']), matrix, atol=2e-13)
        self.assertLess(result['relative_error'], 2e-13)
        for m in result['local_traceless']:
            self.assertLess(abs(float(torch.trace(m))), 3e-13)
        again = subject.project_kronecker_sum(result['mpo'])
        np.testing.assert_allclose(dense_mpo(again['mpo']), matrix, atol=3e-13)
        self.assertLess(again['relative_error'], 3e-13)

    def test_rank_one_coupling_has_zero_projection_and_error_one(self):
        x = torch.tensor([[0., 1.], [1., 0.]], dtype=torch.float64)
        z = torch.tensor([[1., 0.], [0., -1.]], dtype=torch.float64)
        cores = (x[None, :, :, None], z[None, :, :, None])
        result = subject.project_kronecker_sum(cores)
        np.testing.assert_allclose(dense_mpo(result['mpo']), 0, atol=1e-15)
        self.assertAlmostEqual(result['relative_error'], 1, places=14)
        self.assertAlmostEqual(result['input_norm_normalized'], 1, places=14)

    def test_zero_operator_and_one_mode(self):
        zero = (torch.zeros((1, 2, 2, 1), dtype=torch.float64),
                torch.eye(3, dtype=torch.float64)[None, :, :, None])
        result = subject.project_kronecker_sum(zero)
        self.assertEqual(result['relative_error'], 0)
        self.assertEqual(result['input_norm_normalized'], 0)
        self.assertEqual(result['residual_norm_normalized'], 0)
        matrix = np.array([[1., 2., 3.], [0., -1., 4.], [5., 0., 2.]])
        single = subject.project_kronecker_sum(dense_to_mpo(matrix, (3,)))
        np.testing.assert_allclose(dense_mpo(single['mpo']), matrix, atol=1e-14)
        self.assertLess(single['relative_error'], 1e-14)

    def test_tiny_residual_is_measured_directly_without_negative_squared_norm(self):
        x = np.array([[0., 1.], [1., 0.]])
        matrix_k = np.kron(np.diag([-.5, .5]), np.eye(2))+np.kron(np.eye(2), np.diag([-1., 1.]))
        for eps in (1e-10, 1e-12):
            with self.subTest(eps=eps):
                matrix = matrix_k+eps*np.kron(x, x)
                result = subject.project_kronecker_sum(dense_to_mpo(matrix, (2, 2)))
                expected = np.linalg.norm(eps*np.kron(x, x))/2
                self.assertTrue(math.isfinite(result['residual_norm_normalized']))
                self.assertGreater(result['residual_norm_normalized'], 0)
                np.testing.assert_allclose(result['residual_norm_normalized'], expected,
                                           rtol=5e-3, atol=3e-15)

    def test_construction_helpers_against_independent_dense_arithmetic(self):
        shape = (2, 3, 2)
        rng = np.random.default_rng(119)
        local = [rng.normal(size=(n, n)) for n in shape]
        local_torch = [torch.as_tensor(m, dtype=torch.float64) for m in local]
        expected = .7*np.eye(12)+sum(embedded(m, mu, shape) for mu, m in enumerate(local))
        actual = subject.kron_sum_mpo(local_torch, scalar=.7)
        np.testing.assert_allclose(dense_mpo(actual), expected, atol=3e-14)
        other_dense = rng.normal(size=(12, 12))
        other = dense_to_mpo(other_dense, shape)
        combined = subject.add_mpo(actual, other, alpha=-.3)
        np.testing.assert_allclose(dense_mpo(combined), expected-.3*other_dense, atol=5e-14)
        self.assertAlmostEqual(subject.mpo_norm_normalized(combined),
                               np.linalg.norm(expected-.3*other_dense)/math.sqrt(12), places=12)

    def test_rejects_bad_dimensions_boundaries_and_nonfinite_data(self):
        valid = [torch.ones((1, 2, 2, 2), dtype=torch.float64),
                 torch.ones((2, 3, 3, 1), dtype=torch.float64)]
        bad_cases = [[],
                     [torch.ones((1, 2, 3, 1), dtype=torch.float64)],
                     [torch.ones((2, 2, 2, 1), dtype=torch.float64)],
                     [torch.ones((1, 2, 2, 2), dtype=torch.float64)],
                     [valid[0], torch.ones((3, 3, 3, 1), dtype=torch.float64)],
                     [torch.full((1, 2, 2, 1), float('nan'), dtype=torch.float64)]]
        for bad in bad_cases:
            with self.subTest(shapes=[tuple(g.shape) for g in bad]):
                with self.assertRaises(ValueError):
                    subject.project_kronecker_sum(bad)


if __name__ == '__main__':
    unittest.main(verbosity=2)
