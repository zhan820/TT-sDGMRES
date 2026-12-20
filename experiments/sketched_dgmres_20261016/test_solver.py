"""Independent, tiny dense-oracle tests for the sketched TT-DGMRES port.

Dense reconstruction is confined to these tests. This file does not benchmark
the production algorithm and must not run alongside formal timing trials.
"""
from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if not BACKEND.is_dir():
    BACKEND = (Path(__file__).resolve().parents[1] / 'pytorch_version')
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime_setup  # Set the safe MKL sequential layer before numeric imports.
import numpy as np
import scipy.linalg
import torch
import tt_core as core
import solver


def dense(x):
    return x.dense().numpy().reshape(-1)


def tt(x, shape):
    return core.ttn_from_dense(np.asarray(x).reshape(shape), eps=0.0)


def relative(x, reference):
    return float(np.linalg.norm(x - reference) / max(np.linalg.norm(reference), 1e-300))


class DenseAction:
    """Exact small matrix action with an untruncated dense-to-TT conversion."""

    def __init__(self, matrix, shape):
        self.matrix, self.shape = matrix, shape
        self.last_output = None

    def __call__(self, x):
        self.last_output = tt(self.matrix @ dense(x), self.shape)
        return self.last_output


def config(index=1, maxit=10, local_window=1, **kwargs):
    settings = dict(index=index, maxit=maxit, sketch_rows=64,
                    local_window=local_window, round_eps=1e-13,
                    projected_tol=1e-11, target_eta=1e-10,
                    stta_rank=6, oversampling=8, seed=31,
                    max_seconds=20.0, check_every=1)
    settings.update(kwargs)
    return solver.Config(**settings)


def index_two_problem():
    """Nonorthogonally mixed nonsingular and nilpotent Drazin blocks."""
    invertible = np.array([[0.7, 0.4, 0.0, 0.0], [0.0, 1.2, -0.3, 0.0],
                           [0.0, 0.0, 1.8, 0.2], [0.0, 0.0, 0.0, 2.7]])
    canonical = scipy.linalg.block_diag(invertible, np.array([[0.0, 1.0], [0.0, 0.0]]))
    transform = np.eye(6) + 0.16 * np.random.default_rng(20261016).standard_normal((6, 6))
    matrix = transform @ canonical @ np.linalg.inv(transform)
    coordinates = np.array([1.0, 0.5, -0.4, 0.2, 2.0, -1.0])
    rhs = transform @ coordinates
    reference = transform @ np.r_[np.linalg.solve(invertible, coordinates[:4]), 0.0, 0.0]
    return matrix, rhs, reference, (2, 3)


def neumann_incompatible_test(local_window):
    one_d = np.array([[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]])
    matrix = np.kron(one_d, np.eye(3)) + np.kron(np.eye(3), one_d)
    reference = np.random.default_rng(83).standard_normal(9)
    reference -= reference.mean()
    incompatible = 0.7 * np.ones(9)
    rhs = matrix @ reference + incompatible
    # An independent eigendecomposition confirms the known Drazin solution.
    values, vectors = np.linalg.eigh(matrix)
    spectral = vectors[:, values > 1e-12] @ (
        (vectors[:, values > 1e-12].T @ rhs) / values[values > 1e-12])
    assert relative(spectral, reference) < 1e-13
    result = solver.solve(core, DenseAction(matrix, (3, 3)), tt(rhs, (3, 3)),
                          config(local_window=local_window), reference=tt(reference, (3, 3)),
                          operator_norm=float(np.linalg.norm(matrix, 2)))
    computed = dense(result["solution"])
    error = relative(computed, reference)
    actual_residual = rhs - matrix @ computed
    assert result["summary"]["target_met"], result["summary"]
    assert error < 1e-7, error
    assert np.linalg.norm(matrix @ actual_residual) / np.linalg.norm(matrix @ rhs) < 1e-8
    assert relative(actual_residual, incompatible) < 1e-7
    assert result["summary"]["ordinary_relative_residual"] > 0.05
    return dict(test="symmetric_incompatible_Neumann", local_window=local_window,
                iterations=result["summary"]["iterations"], relative_solution_error=error,
                transformed_relative_residual=result["summary"]["transformed_relative_residual"],
                ordinary_relative_residual=result["summary"]["ordinary_relative_residual"])


def index_two_drazin_test(local_window):
    matrix, rhs, reference, shape = index_two_problem()
    assert np.linalg.matrix_rank(matrix) == 5
    assert np.linalg.matrix_rank(matrix @ matrix, tol=1e-12) == 4
    assert np.linalg.matrix_rank(np.linalg.matrix_power(matrix, 3), tol=1e-12) == 4
    pseudoinverse_answer = np.linalg.pinv(matrix) @ rhs
    distinction = relative(pseudoinverse_answer, reference)
    assert distinction > 0.1, "This test must distinguish Drazin from ordinary least squares."
    result = solver.solve(core, DenseAction(matrix, shape), tt(rhs, shape),
                          config(index=2, maxit=6, local_window=local_window),
                          reference=tt(reference, shape), operator_norm=float(np.linalg.norm(matrix, 2)))
    error = relative(dense(result["solution"]), reference)
    assert result["summary"]["target_met"], result["summary"]
    assert error < 1e-7, error
    return dict(test="nonsymmetric_index_two_Drazin", local_window=local_window,
                iterations=result["summary"]["iterations"], relative_solution_error=error,
                pseudoinverse_relative_difference=distinction,
                transformed_relative_residual=result["summary"]["transformed_relative_residual"])


def dense_khatri_rao(shape, rows, seed):
    """Independent expansion of the small row-wise product sketch matrix."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    scale = rows ** (-1.0 / (2.0 * len(shape)))
    factors = [(torch.randn((rows, n), generator=generator,
                             dtype=torch.float64) * scale).numpy() for n in shape]
    rows_expanded = []
    for i in range(rows):
        row = factors[0][i]
        for factor in factors[1:]:
            row = np.kron(row, factor[i])
        rows_expanded.append(row)
    return np.vstack(rows_expanded)


def fixed_budget_oracle_test():
    matrix, rhs, _, shape = index_two_problem()
    cfg = config(index=2, maxit=2, check_every=0, projected_tol=1e-30, target_eta=1e-30)
    x0 = np.array([0.03, -0.08, 0.02, 0.04, 0.01, -0.02])
    # A finite budget must minimize the DGMRES objective, including a nonzero x0.
    transformed = np.linalg.matrix_power(matrix, cfg.index) @ (rhs - matrix @ x0)
    v1 = transformed / np.linalg.norm(transformed)
    v2 = matrix @ v1
    v2 -= v1 * (v1 @ v2)
    v2 /= np.linalg.norm(v2)
    basis = np.column_stack((v1, v2))
    sketch = dense_khatri_rao(shape, cfg.sketch_rows, cfg.seed)
    objective = sketch @ np.linalg.matrix_power(matrix, cfg.index + 1) @ basis
    expected_weights = np.linalg.lstsq(objective, sketch @ transformed, rcond=None)[0]
    expected = x0 + basis @ expected_weights
    # This assertion guards against the tempting but incorrect A^(a+1) Krylov recurrence.
    wrong_v2 = np.linalg.matrix_power(matrix, cfg.index + 1) @ v1
    wrong_v2 -= v1 * (v1 @ wrong_v2)
    wrong_v2 /= np.linalg.norm(wrong_v2)
    wrong_basis = np.column_stack((v1, wrong_v2))
    wrong_weights = np.linalg.lstsq(
        sketch @ np.linalg.matrix_power(matrix, cfg.index + 1) @ wrong_basis,
        sketch @ transformed, rcond=None)[0]
    wrong_answer = x0 + wrong_basis @ wrong_weights
    assert relative(wrong_answer, expected) > 1e-3
    result = solver.solve(core, DenseAction(matrix, shape), tt(rhs, shape), cfg,
                          x0=tt(x0, shape), operator_norm=float(np.linalg.norm(matrix, 2)))
    computed = dense(result["solution"])
    error = relative(computed, expected)
    assert result["summary"]["iterations"] == 2
    assert error < 1e-8, error
    expected_projected = np.linalg.norm(objective @ expected_weights - sketch @ transformed) / np.linalg.norm(sketch @ transformed)
    actual_projected = result["history"][-1]["projected_relative_residual"]
    assert abs(expected_projected - actual_projected) < 1e-10
    return dict(test="fixed_budget_dense_sketch_DGMRES_oracle", relative_solution_error=error,
                wrong_power_Krylov_relative_difference=relative(wrong_answer, expected),
                projected_relative_residual=actual_projected)


def no_round_before_image_sketch_test():
    matrix, rhs, _, shape = index_two_problem()
    action = DenseAction(matrix, shape)
    checks = []
    original = solver.KhatriRaoSketch

    class AuditedSketch(original):
        def apply(self, x):
            # Initial A^a r and every A^(a+1) v must be sketched directly from
            # the last operator output, with no intervening TT-round object.
            assert x is action.last_output, "Objective image was altered before sketching."
            checks.append(True)
            return super().apply(x)

    cfg = config(index=2, maxit=2, check_every=0, target_eta=1e-30, projected_tol=1e-30)
    with patch.object(solver, "KhatriRaoSketch", AuditedSketch):
        result = solver.solve(core, action, tt(rhs, shape), cfg,
                              operator_norm=float(np.linalg.norm(matrix, 2)))
    assert len(checks) == 1 + result["summary"]["iterations"]
    return dict(test="unrounded_objective_image_sketch", verified_sketch_calls=len(checks))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    core.configure_tt(device="cpu")
    results = []
    for window in (0, 1):
        results.append(neumann_incompatible_test(window))
        results.append(index_two_drazin_test(window))
    results.append(fixed_budget_oracle_test())
    results.append(no_round_before_image_sketch_test())
    output = json.dumps(dict(passed=len(results), tests=results), ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding='utf8')
    print(output)


if __name__ == "__main__":
    main()
