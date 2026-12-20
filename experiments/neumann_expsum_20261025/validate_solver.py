"""Independent small dense oracles for right-preconditioned TT-sDGMRES.

Dense matrices occur only in these 4-by-4-mode validation fixtures.  No
large Neumann solve, scientific plot, or timing comparison is launched.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from experiments.neumann_expsum_20261025 import solver
from experiments.neumann_papertruncation_20261024 import solver as unpreconditioned
from experiments.neumann_papertruncation_20261024.shared import core, np, torch
from experiments.neumann_papertruncation_20261024.validate_solver import (
    dense, problem, sketch_matrix,
)


def from_dense(vector, shape):
    """Independent exact two-mode SVD, used only for dense validation maps."""
    matrix = np.asarray(vector).reshape(shape)
    left, singular, right = np.linalg.svd(matrix, full_matrices=False)
    return core.TTN([
        torch.from_numpy(left.copy()).reshape(1, shape[0], len(singular)),
        torch.from_numpy((singular[:, None]*right).copy()).reshape(len(singular), shape[1], 1),
    ])


class DenseMap:
    def __init__(self, matrix, shape, nonlinear=False):
        self.matrix, self.shape, self.nonlinear = matrix, shape, nonlinear
        self.calls = 0

    def __call__(self, vector, tolerance):
        self.calls += 1
        value = self.matrix@dense(vector)
        if self.nonlinear:
            # A different inexact action on every call exposes an erroneous
            # final reapplication of B to the weighted unpreconditioned basis.
            modulation = 1.+0.002*self.calls*np.sin(np.arange(len(value))+0.4)
            value = modulation*value
        return from_dense(value, self.shape)


def oracle(matrix, rhs, sketch, preconditioner, count):
    """Dense ell=1 Arnoldi with C=A B, initial BAb, and actual stored Z."""
    calls = 0
    def apply(value):
        nonlocal calls
        calls += 1
        answer = preconditioner.matrix@value
        if preconditioner.nonlinear:
            answer = answer*(1.+0.002*calls*np.sin(np.arange(len(value))+0.4))
        return answer
    g = matrix@rhs
    v = apply(g)
    v /= np.linalg.norm(v)
    directions = []
    for k in range(count):
        z = apply(v)
        directions.append(z)
        if k+1 < count:
            u = matrix@z
            w = u-v*np.dot(v, u)
            v = w/np.linalg.norm(w)
    Z = np.column_stack(directions)
    W = sketch@matrix@matrix@Z
    weights = np.linalg.lstsq(W, sketch@g, rcond=None)[0]
    return Z@weights, W, weights


def relative(got, expected):
    return float(np.linalg.norm(got-expected)/np.linalg.norm(expected))


def main():
    p, matrix, rhs = problem()
    shape = p["b"].shape
    cfg = dict(maxit=3, rows=16, block_rank=4, stop_tol=1e-30,
        round_eps=1e-14, basis_cap=30, seed=47, max_seconds=120,
        workspace_mib=64, sketch_workspace_bytes=256*1024,
        preconditioner_eps=1e-14)
    sketch = sketch_matrix(shape, cfg)
    diagonal = np.diag(matrix)
    inverse = np.zeros_like(diagonal)
    inverse[diagonal > 0] = 1./diagonal[diagonal > 0]
    spectral = inverse*(1.+.25*np.sin(np.arange(len(diagonal))+.2))
    results = {}

    class NoReference(dict):
        def __getitem__(self, key):
            if key == "reference":
                raise AssertionError("Solver tried to read manufactured reference")
            return super().__getitem__(key)
        def get(self, key, default=None):
            if key == "reference":
                raise AssertionError("Solver tried to read manufactured reference")
            return super().get(key, default)

    p = NoReference(p)
    p["reference"] = "must never be used"
    with tempfile.TemporaryDirectory(prefix="validate_preconditioned_sdgmres_") as directory:
        root = Path(directory)
        # Identity B must reduce to the unpreconditioned algorithm, with
        # identical random maps, samples, LS weights and final update.
        identity = lambda x, tolerance: x
        x0, h0, s0 = unpreconditioned.solve(p, cfg, root/"old")
        with patch.object(solver.core, "inner_tt", wraps=core.inner_tt) as inner_calls, \
             patch.object(solver.core, "round_tt", wraps=core.round_tt) as round_calls:
            x1, h1, s1 = solver.solve(p, cfg, root/"identity", preconditioner=identity)
        assert x0 is not None and x1 is not None, (s0, s1)
        error = relative(dense(x1), dense(x0))
        assert error < 1e-12, error
        assert len(h1) == 3 and s1["status"] == "iteration_limit", s1
        assert inner_calls.call_count == 3 and round_calls.call_count == 5
        results["identity_reduces_to_old_solver_relative_error"] = error
        results["one_inner_and_round_per_step"] = True

        # With B=A^D, C is the range projector. The correct initial Cb gives
        # a one-step Drazin solution; initial Ab would give the wrong span.
        ideal = DenseMap(np.diag(inverse), shape)
        ideal_cfg = dict(cfg, stop_tol=1e-10)
        ideal_x, ideal_history, ideal_summary = solver.solve(
            p, ideal_cfg, root/"ideal", preconditioner=ideal)
        expected_ideal = inverse*rhs
        assert ideal_x is not None, ideal_summary
        ideal_error = relative(dense(ideal_x), expected_ideal)
        assert ideal_summary["status"] == "sketched_tolerance", ideal_summary
        assert len(ideal_history) == 1 and ideal.calls == 2, (ideal_summary, ideal.calls)
        assert ideal_error < 1e-10, ideal_error
        results["ideal_Drazin_inverse_one_step_error"] = ideal_error

        wrong_v = matrix@rhs
        wrong_v /= np.linalg.norm(wrong_v)
        wrong_z = np.diag(inverse)@wrong_v
        wrong_weights = np.linalg.lstsq((sketch@matrix@matrix@wrong_z)[:, None],
                                        sketch@matrix@rhs, rcond=None)[0]
        wrong_error = relative(wrong_z*wrong_weights[0], expected_ideal)
        assert wrong_error > .1, wrong_error
        results["wrong_Ab_initial_direction_relative_error"] = wrong_error

        # A fixed nonideal B checks the exact right-preconditioned Krylov
        # recurrence, A-weighted small problem and stored-Z final update.
        fixed = DenseMap(np.diag(spectral), shape)
        xf, hf, sf = solver.solve(p, cfg, root/"fixed", preconditioner=fixed)
        expected, W, weights = oracle(matrix, rhs, sketch, fixed, 3)
        assert xf is not None and len(hf) == 3, sf
        fixed_error = relative(dense(xf), expected)
        assert fixed_error < 2e-10, fixed_error
        assert fixed.calls == 4, fixed.calls
        results["nonideal_fixed_B_dense_oracle_error"] = fixed_error

        # Different inexact/nonlinear B on each call still uses exactly the
        # stored actual directions, without another B after the LS solve.
        nonlinear = DenseMap(np.diag(spectral), shape, nonlinear=True)
        xn, hn, sn = solver.solve(p, cfg, root/"nonlinear", preconditioner=nonlinear)
        expected_n, Wn, yn = oracle(matrix, rhs, sketch, nonlinear, 3)
        assert xn is not None and len(hn) == 3, sn
        nonlinear_error = relative(dense(xn), expected_n)
        assert nonlinear_error < 2e-10, nonlinear_error
        assert nonlinear.calls == 4, nonlinear.calls
        residual_identity = np.linalg.norm((Wn@yn-sketch@matrix@rhs)
                              +sketch@matrix@(rhs-matrix@dense(xn)))
        assert residual_identity < 2e-10, residual_identity
        results["inexact_B_stored_Z_dense_oracle_error"] = nonlinear_error
        results["post_recovery_sketched_residual_identity_absolute_error"] = float(residual_identity)
        results["no_final_reapplication_of_B"] = True

        calls = [0]
        def stop_after_two(phase, estimated):
            assert estimated >= 0
            if phase == "fused_S_A_squared_v":
                calls[0] += 1
                if calls[0] == 3:
                    raise MemoryError("independent injected bounded-resource stop")
        interrupted = DenseMap(np.diag(spectral), shape)
        xi, hi, si = solver.solve(p, cfg, root/"interrupted", guard=stop_after_two,
                                   preconditioner=interrupted)
        expected_i, _, _ = oracle(matrix, rhs, sketch, interrupted, 2)
        assert xi is not None and len(hi) == 2, si
        assert si["status"] == "resource_limit" and si["returned_iteration"] == 2, si
        interruption_error = relative(dense(xi), expected_i)
        assert interruption_error < 2e-10, interruption_error
        results["injected_failure_retains_last_completed_candidate_error"] = interruption_error
        results["manufactured_reference_not_accessed"] = True

    print(json.dumps(dict(passed=True, checks=results), indent=2))
    return results


if __name__ == "__main__":
    main()
