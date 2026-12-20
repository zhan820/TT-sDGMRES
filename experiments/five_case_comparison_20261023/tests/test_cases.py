"""Tiny dense oracles validate the mathematical problems, not solver internals."""
import math
import unittest
from ..backend import torch, np
from ..cases import CASES, build_case, get_defaults


def explicit_vector(x):
    result = x.cores[0][0]
    for g in x.cores[1:]:
        result = torch.tensordot(result, g, dims=([-1], [0]))
    return result[..., 0].reshape(-1).numpy()


def explicit_mpo(cores):
    result = cores[0][0]
    for g in cores[1:]:
        result = torch.tensordot(result, g, dims=([-1], [0]))
    result = result[..., 0]
    d = len(cores)
    return result.permute(tuple(range(0, 2*d, 2)) + tuple(range(1, 2*d, 2))).reshape(
        math.prod(g.shape[1] for g in cores), -1).numpy()


def kronecker(factors):
    value = np.ones((1, 1))
    for factor in factors:
        value = np.kron(value, factor)
    return value


def dense_oracle(name, p):
    """Independently assemble each stated formula only at n=4,d=3."""
    n, d = p["n"], p["d"]
    eye = np.eye(n)
    path = np.diag([1.] + [2.] * (n-2) + [1.]) - np.diag(np.ones(n-1), 1) - np.diag(np.ones(n-1), -1)
    shift = np.roll(eye, 1, axis=1)
    N = n**d
    out = np.zeros((N, N))
    def add(factors, coefficient=1.):
        nonlocal out
        out += coefficient * kronecker(factors)
    def single(mu, matrix, coefficient=1.):
        factors = [eye] * d
        factors[mu] = matrix
        add(factors, coefficient)
    def pair(mu, left, right, coefficient=1.):
        factors = [eye] * d
        factors[mu:mu+2] = [left, right]
        add(factors, coefficient)
    if name == "neumann":
        for mu in range(d):
            single(mu, path, p["diffusion"] / (4*d))
    elif name == "coupled_diffusion":
        diag = np.diag(1 + p["contrast"] * np.cos(2*np.pi*(np.arange(n)+.5)/n))
        scale = 4*d*(1+2*p["coupling"]*(1+p["contrast"]))
        for mu in range(d):
            single(mu, path, 1/scale)
        for mu in range(d-1):
            pair(mu, path, diag, p["coupling"]/scale)
            pair(mu, diag, path, p["coupling"]/scale)
    elif name == "convection_diffusion":
        lap = n*n*(2*eye-shift-shift.T)
        der = .5*n*(shift-shift.T)
        diag = np.diag(np.sin(2*np.pi*np.arange(n)/n))
        scale = 4*p["diffusion"]*d*n*n+2*p["convection"]*(d-1)*n
        for mu in range(d):
            single(mu, lap, p["diffusion"]/scale)
        for mu in range(d-1):
            pair(mu, der, diag, p["convection"]/scale)
            pair(mu, diag, der, p["convection"]/scale)
    elif name == "markov":
        swap = eye.copy()
        swap[[0,1]] = swap[[1,0]]
        scale = 2*((p["forward_rate"]+p["backward_rate"])*d*(1+p["rate_modulation"])+p["interaction_rate"]*(d-1))
        for mu in range(d):
            factor = 1+p["rate_modulation"]*(2*mu/(d-1)-1)
            single(mu, p["forward_rate"]*(eye-shift)+p["backward_rate"]*(eye-shift.T), factor/scale)
        for mu in range(d-1):
            add([eye]*d, p["interaction_rate"]/scale)
            pair(mu, shift, swap, -p["interaction_rate"]/scale)
    else:
        a = p["jordan_index"]
        head = np.zeros((n,n))
        for j in range(a-1):
            head[j,j+1] = p["jordan_strength"]
        if a < n:
            head[a:,a:] = np.diag(np.linspace(p["tail_min"],p["tail_max"],n-a))
        single(0, head)
        for mu in range(1,d):
            single(mu, path, 1/(4*(d-1)))
    return out


class CaseConstructionTests(unittest.TestCase):
    def test_mpo_formula_index_and_drazin_reference(self):
        for name in CASES:
            with self.subTest(case=name):
                problem = build_case(name, {"n": 4, "d": 3})
                A = explicit_mpo(problem["operator_cores"])
                np.testing.assert_allclose(A, dense_oracle(name, problem["metadata"]["parameters"]), atol=2e-15)
                reference = explicit_vector(problem["reference"])
                b = explicit_vector(problem["b"])
                np.testing.assert_allclose(explicit_vector(problem["action"](problem["reference"])), A @ reference, atol=3e-15)
                a = problem["index"]
                power = np.linalg.matrix_power(A, a)
                null = np.column_stack([explicit_vector(q) for q in problem["null_basis"]])
                np.testing.assert_allclose(null.T @ null, np.eye(null.shape[1]), atol=3e-15)
                np.testing.assert_allclose(power @ null, 0., atol=3e-15)
                np.testing.assert_allclose(null.T @ reference, 0., atol=3e-15)
                np.testing.assert_allclose(power @ (b - A @ reference), 0., atol=3e-15)
                self.assertEqual(np.linalg.matrix_rank(power, tol=1e-10), len(A)-a)
                self.assertEqual(np.linalg.matrix_rank(power @ A, tol=1e-10), len(A)-a)
                self.assertGreater(np.linalg.matrix_rank(np.linalg.matrix_power(A,a-1), tol=1e-10),len(A)-a)
                # Orthogonal generalized nullspace is invariant here, so adding
                # its projector makes the transformed equation invertible.
                projected = np.linalg.solve(power @ A + null @ null.T, power @ b)
                np.testing.assert_allclose(projected, reference, atol=2e-10, rtol=2e-10)

    def test_markov_generator_and_variable_convection(self):
        for name in ("markov", "convection_diffusion"):
            p = build_case(name, {"n": 4, "d": 3})
            A = explicit_mpo(p["operator_cores"])
            np.testing.assert_allclose(A.sum(axis=0), 0., atol=3e-15)
            np.testing.assert_allclose(A.sum(axis=1), 0., atol=3e-15)
            self.assertGreater(np.linalg.norm(A @ A.T - A.T @ A), 1e-5)
            if name == "markov":
                offdiagonal = A - np.diag(np.diag(A))
                self.assertLessEqual(offdiagonal.max(), 1e-15)

    def test_all_default_shapes_are_exactly_12_power_6(self):
        for name in CASES:
            with self.subTest(case=name):
                defaults = get_defaults(name)
                self.assertEqual((defaults["n"], defaults["d"]), (12,6))
                p = build_case(name)
                self.assertEqual(p["shape"], (12,)*6)
                self.assertEqual(p["metadata"]["N"], 12**6)
                self.assertLessEqual(max(p["metadata"]["operator_ranks"]), 4)
                self.assertFalse(p["metadata"]["dense_global_objects"])

    def test_parameter_mistakes_fail_early(self):
        with self.assertRaises(ValueError):
            build_case("neumann", {"unknown": 1})
        with self.assertRaises(ValueError):
            build_case("coupled_diffusion", {"contrast": 1.1})
        with self.assertRaises(ValueError):
            build_case("jordan", {"n": 4, "jordan_index": 5})


if __name__ == "__main__":
    unittest.main()
