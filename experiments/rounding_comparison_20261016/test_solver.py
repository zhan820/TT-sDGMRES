"""Tiny independent dense-oracle integration tests for all three policies.

Dense operations appear only in this test file, never in the timed solver.
Do not execute these tests concurrently with formal benchmark trials.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BACKEND = (Path(__file__).resolve().parents[1] / 'pytorch_version')
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(HERE))
import runtime_setup
import numpy as np
import scipy.linalg
import torch
from threadpoolctl import threadpool_limits
import tt_core as core
import solver


METHODS = ("stta", "rr", "hybrid")


def dense(x):
    """Independent core contraction rather than the production TT dense method."""
    arrays = [g.detach().cpu().numpy() for g in x.cores]
    value = arrays[0][0]
    for tensor in arrays[1:]:
        value = np.tensordot(value, tensor, axes=([-1], [0]))
    return value[..., 0].reshape(-1)


def tt(x, shape):
    return core.ttn_from_dense(np.asarray(x).reshape(shape), eps=0.0)


def relative(value, expected):
    return float(np.linalg.norm(value - expected) / max(np.linalg.norm(expected), 1e-300))


class DenseAction:
    """Small, exact matrix action plus an untruncated TT conversion."""

    def __init__(self, matrix, shape):
        self.matrix, self.shape = matrix, shape
        self.last_output = None

    def __call__(self, x):
        self.last_output = tt(self.matrix @ dense(x), self.shape)
        return self.last_output


def config(method, **overrides):
    values = dict(method=method, index=1, maxit=10, sketch_rows=64,
                  local_window=1, round_eps=1e-11, target_eta=1e-10,
                  projected_tol=1e-11, check_every=1, stta_rank=6,
                  oversampling=8, rr_initial_block=4, rr_increment=4,
                  rr_validation_samples=12, seed=31, max_seconds=20.0)
    values.update(overrides)
    return solver.Config(**values)


def neumann_problem():
    one_d = np.array([[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]])
    matrix = np.kron(one_d, np.eye(3)) + np.kron(np.eye(3), one_d)
    reference = np.random.default_rng(83).standard_normal(9)
    reference -= reference.mean()
    incompatible = 0.7 * np.ones(9)
    rhs = matrix @ reference + incompatible
    projector = np.eye(9) - np.ones((9, 9)) / 9.0
    return matrix, rhs, reference, incompatible, projector, (3, 3)


def index_two_problem():
    invertible = np.array([[0.7, 0.4, 0.0, 0.0], [0.0, 1.2, -0.3, 0.0],
                           [0.0, 0.0, 1.8, 0.2], [0.0, 0.0, 0.0, 2.7]])
    canonical = scipy.linalg.block_diag(invertible, np.array([[0.0, 1.0], [0.0, 0.0]]))
    transform = np.eye(6) + 0.16 * np.random.default_rng(20261016).standard_normal((6, 6))
    inverse = np.linalg.inv(transform)
    matrix = transform @ canonical @ inverse
    coordinates = np.array([1.0, 0.5, -0.4, 0.2, 2.0, -1.0])
    rhs = transform @ coordinates
    reference = transform @ np.r_[np.linalg.solve(invertible, coordinates[:4]), 0.0, 0.0]
    projector = transform @ np.diag([1.0, 1.0, 1.0, 1.0, 0.0, 0.0]) @ inverse
    return matrix, rhs, reference, projector, (2, 3)


def neumann_incompatible_test(method):
    matrix, rhs, reference, incompatible, projector, shape = neumann_problem()
    values, vectors = np.linalg.eigh(matrix)
    keep = values > 1e-12
    spectral = vectors[:, keep] @ ((vectors[:, keep].T @ rhs) / values[keep])
    assert relative(spectral, reference) < 1e-13
    result = solver.solve(core, DenseAction(matrix, shape), tt(rhs, shape), config(method),
                          project=DenseAction(projector, shape), reference=tt(reference, shape),
                          operator_norm=float(np.linalg.norm(matrix, 2)))
    computed = dense(result["solution"])
    error = relative(computed, spectral)
    residual = rhs - matrix @ computed
    independent_eta = np.linalg.norm(matrix @ residual) / (
        np.linalg.norm(matrix, 2) ** 2 * np.linalg.norm(computed) + np.linalg.norm(matrix @ rhs))
    assert result["summary"]["target_met"], result["summary"]
    assert error < 1e-7, error
    assert relative(residual, incompatible) < 1e-7
    assert result["summary"]["ordinary_relative_residual"] > 0.05
    assert abs(independent_eta - result["summary"]["eta"]) < 1e-12
    assert abs(computed.mean()) < 1e-12
    return dict(method=method, iterations=result["summary"]["iterations"],
                relative_solution_error=error, independent_eta=float(independent_eta),
                ordinary_relative_residual=result["summary"]["ordinary_relative_residual"])


def index_two_drazin_test(method):
    matrix, rhs, reference, projector, shape = index_two_problem()
    assert np.linalg.matrix_rank(matrix) == 5
    assert np.linalg.matrix_rank(matrix @ matrix, tol=1e-12) == 4
    assert np.linalg.matrix_rank(np.linalg.matrix_power(matrix, 3), tol=1e-12) == 4
    assert np.linalg.norm(projector @ projector - projector) < 1e-12
    assert np.linalg.norm(projector @ matrix - matrix @ projector) < 1e-12
    pinv_difference = relative(np.linalg.pinv(matrix) @ rhs, reference)
    assert pinv_difference > 0.1
    result = solver.solve(core, DenseAction(matrix, shape), tt(rhs, shape),
                          config(method, index=2, maxit=6),
                          project=DenseAction(projector, shape), reference=tt(reference, shape),
                          operator_norm=float(np.linalg.norm(matrix, 2)))
    computed = dense(result["solution"])
    error = relative(computed, reference)
    residual = rhs - matrix @ computed
    numerator = np.linalg.norm(np.linalg.matrix_power(matrix, 2) @ residual)
    denominator = np.linalg.norm(matrix, 2) ** 3 * np.linalg.norm(computed) + np.linalg.norm(matrix @ matrix @ rhs)
    independent_eta = numerator / denominator
    assert result["summary"]["target_met"], result["summary"]
    assert error < 1e-7, error
    assert abs(independent_eta - result["summary"]["eta"]) < 1e-12
    assert relative(projector @ computed, computed) < 1e-12
    return dict(method=method, iterations=result["summary"]["iterations"],
                relative_solution_error=error, pseudoinverse_relative_difference=pinv_difference,
                independent_eta=float(independent_eta))


def dense_khatri_rao(shape, rows, seed):
    """Expand the product sketch independently, matching only its random draws."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    scale = rows ** (-1.0 / (2.0 * len(shape)))
    factors = [(torch.randn((rows, n), generator=generator, dtype=torch.float64) * scale).numpy()
               for n in shape]
    expanded = []
    for row_index in range(rows):
        row = factors[0][row_index]
        for factor in factors[1:]:
            row = np.kron(row, factor[row_index])
        expanded.append(row)
    return np.vstack(expanded)


def fixed_budget_oracle_test(method):
    matrix, rhs, _, projector, shape = index_two_problem()
    cfg = config(method, index=2, maxit=2, check_every=3, projected_tol=1e-30, target_eta=1e-30)
    transformed = matrix @ matrix @ rhs
    v1 = transformed / np.linalg.norm(transformed)
    v2 = matrix @ v1
    v2 -= v1 * (v1 @ v2)
    v2 /= np.linalg.norm(v2)
    basis = np.column_stack((v1, v2))
    sketch = dense_khatri_rao(shape, cfg.sketch_rows, cfg.seed)
    objective = sketch @ np.linalg.matrix_power(matrix, cfg.index + 1) @ basis
    rhs_sketch = sketch @ transformed
    expected_weights = np.linalg.lstsq(objective, rhs_sketch, rcond=None)[0]
    expected = basis @ expected_weights
    wrong_v2 = np.linalg.matrix_power(matrix, cfg.index + 1) @ v1
    wrong_v2 -= v1 * (v1 @ wrong_v2)
    wrong_v2 /= np.linalg.norm(wrong_v2)
    wrong_basis = np.column_stack((v1, wrong_v2))
    wrong_weights = np.linalg.lstsq(sketch @ np.linalg.matrix_power(matrix, cfg.index + 1) @ wrong_basis,
                                    rhs_sketch, rcond=None)[0]
    wrong_answer = wrong_basis @ wrong_weights
    wrong_difference = relative(wrong_answer, expected)
    assert wrong_difference > 1e-3
    result = solver.solve(core, DenseAction(matrix, shape), tt(rhs, shape), cfg,
                          project=DenseAction(projector, shape), operator_norm=float(np.linalg.norm(matrix, 2)))
    error = relative(dense(result["solution"]), expected)
    assert result["summary"]["iterations"] == 2
    assert result["summary"]["status"] == "iteration_limit"
    assert not result["summary"]["target_met"]
    assert error < 1e-8, error
    expected_projected = np.linalg.norm(objective @ expected_weights - rhs_sketch) / np.linalg.norm(rhs_sketch)
    actual_projected = result["history"][-1]["projected_relative_residual"]
    assert abs(expected_projected - actual_projected) < 1e-10
    return dict(method=method, relative_solution_error=error,
                wrong_power_Krylov_relative_difference=wrong_difference,
                projected_relative_residual=actual_projected)


def unrounded_objective_test(method):
    matrix, rhs, _, projector, shape = index_two_problem()
    action = DenseAction(matrix, shape)
    audited_calls = []
    original = solver.KhatriRaoSketch

    class AuditedSketch(original):
        def apply(self, tensor):
            assert tensor is action.last_output, "Objective image was altered before sketching"
            audited_calls.append(True)
            return super().apply(tensor)

    cfg = config(method, index=2, maxit=2, check_every=3, projected_tol=1e-30, target_eta=1e-30)
    with patch.object(solver, "KhatriRaoSketch", AuditedSketch):
        result = solver.solve(core, action, tt(rhs, shape), cfg,
                              project=DenseAction(projector, shape), operator_norm=float(np.linalg.norm(matrix, 2)))
    assert len(audited_calls) == 1 + result["summary"]["iterations"]
    return dict(method=method, verified_unrounded_sketch_calls=len(audited_calls))


def paired_rr_hybrid_basis_test():
    matrix, rhs, _, _, projector, shape = neumann_problem()
    results = []
    for method in ("rr", "hybrid"):
        cfg = config(method, maxit=4, check_every=1, round_eps=1e-8,
                     projected_tol=1e-30, target_eta=1e-30)
        result = solver.solve(core, DenseAction(matrix, shape), tt(rhs, shape), cfg,
                              project=DenseAction(projector, shape), operator_norm=float(np.linalg.norm(matrix, 2)))
        assert result["summary"]["iterations"] == 4
        results.append(result)
    errors = []
    for left, right in zip(results[0]["history"], results[1]["history"]):
        assert left["basis_ranks"] == right["basis_ranks"]
        difference = abs(left["projected_relative_residual"] - right["projected_relative_residual"])
        assert difference == 0.0, difference
        errors.append(difference)
    for result in results:
        timings = result["summary"]["timings"]
        key = "rr_reconstruction" if result["summary"]["method"] == "rr" else "stta_reconstruction"
        assert result["summary"]["counts"][key] == 4
    return dict(compared_iterations=4, reconstruction_calls_per_arm=4,
                maximum_projected_residual_difference=max(errors), basis_ranks_identical=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    core.configure_tt(device="cpu")
    results = []
    with threadpool_limits(limits=1):
        for test in (neumann_incompatible_test, index_two_drazin_test,
                     fixed_budget_oracle_test, unrounded_objective_test):
            for method in METHODS:
                try:
                    values = test(method)
                    entry = dict(test=test.__name__, passed=True, **values)
                except Exception as exc:
                    entry = dict(test=test.__name__, method=method, passed=False,
                                 error=repr(exc), traceback=traceback.format_exc())
                results.append(entry)
                print(json.dumps(entry, ensure_ascii=False), flush=True)
        try:
            entry = dict(test="paired_rr_hybrid_basis_test", passed=True, **paired_rr_hybrid_basis_test())
        except Exception as exc:
            entry = dict(test="paired_rr_hybrid_basis_test", passed=False,
                         error=repr(exc), traceback=traceback.format_exc())
        results.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
    report = dict(passed=all(r["passed"] for r in results),
                  passed_count=sum(r["passed"] for r in results), count=len(results), tests=results)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "tests"}), flush=True)
    if not report["passed"]:
        raise SystemExit("Solver integration tests failed")


if __name__ == "__main__":
    main()
