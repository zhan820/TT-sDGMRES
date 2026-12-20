"""Check diagnostics against an independently assembled tiny matrix."""
from experiments.five_case_comparison_20261023.backend import np
from experiments.five_case_comparison_20261023.cases.jordan import build
from experiments.five_case_comparison_20261023.metrics import dense_vector
from experiments.restart_reuse_comparison_20261029.metrics import Evaluator


def test_matrix_free_action_norm_and_error_against_dense_oracle():
    n, d, a = 4, 3, 2
    p = build(n=n, d=d, jordan_index=a, jordan_strength=.2, reference_terms=3)
    evaluator = Evaluator(p)
    head = np.zeros((n, n))
    head[0, 1] = .2
    head[2:, 2:] = np.diag([.25, .75])
    difference = np.zeros((n-1, n))
    difference[np.arange(n-1), np.arange(n-1)] = -1
    difference[np.arange(n-1), np.arange(1, n)] = 1
    laplacian = difference.T@difference/(4*(d-1))
    locals_ = [head]+[laplacian]*(d-1)
    matrix = np.zeros((n**d, n**d))
    for mu, local in enumerate(locals_):
        term = np.ones((1, 1))
        for axis in range(d):
            term = np.kron(term, local if mu == axis else np.eye(n))
        matrix += term
    rng = np.random.default_rng(27)
    x = rng.normal(size=(n,)*d)
    np.testing.assert_allclose(evaluator.action(x).reshape(-1), matrix@x.reshape(-1), rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(evaluator.norm_A, np.linalg.norm(matrix, 2), rtol=2e-14)
    candidate = p["b"]
    vector = dense_vector(candidate).numpy().reshape(-1)
    rhs = dense_vector(p["b"]).numpy().reshape(-1)
    residual = np.linalg.matrix_power(matrix, a)@(rhs-matrix@vector)
    c = np.linalg.matrix_power(matrix, a)@rhs
    expected = np.linalg.norm(residual)/(np.linalg.norm(matrix, 2)**(a+1)*np.linalg.norm(vector)+np.linalg.norm(c))
    np.testing.assert_allclose(evaluator(candidate)["backward_error"], expected, rtol=3e-14)
