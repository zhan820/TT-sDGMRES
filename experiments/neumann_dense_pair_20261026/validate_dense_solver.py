"""Small full-matrix oracles for the ordinary matrix-free DGMRES solver.

All explicit matrices here are at most 9-by-9. Production solvers receive
only complete vectors and an action callback.
"""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neumann_dense_pair_20261026.dense_solver import solve
import numpy as np
import scipy.linalg as la


class NoOracle(dict):
    def __getitem__(self, key):
        if key in ("q", "reference", "xref"):
            raise AssertionError("Vector construction read "+key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in ("q", "reference", "xref"):
            raise AssertionError("Vector construction read "+key)
        return super().get(key, default)


def direct_oracle(A, b, k):
    """Independent QR of raw Krylov powers, followed by explicit A² LS."""
    g = A@b
    raw, v = [], g.copy()
    for _ in range(k):
        raw.append(v.copy())
        v = A@v
    basis, _ = la.qr(np.column_stack(raw), mode="economic")
    image = A@(A@basis)
    weights = la.lstsq(image, g, lapack_driver="gelsd")[0]
    x = basis@weights
    return x, la.norm(image@weights-g)/la.norm(g)


def main():
    rng = np.random.default_rng(20261026)
    eig = np.array([0.,.2,.25,.3,.4,.5,.6,.8,1.])
    Q = la.qr(rng.normal(size=(len(eig),len(eig))))[0]
    A = Q@np.diag(eig)@Q.T
    b = rng.normal(size=len(eig)).astype(np.float64)
    p = NoOracle(b=b,action=lambda x:A@x,index=1)
    cfg = dict(maxit=4,stop_tol=1e-30,max_seconds=30.,
        max_basis_bytes=32*1024**2,memory_reserve_mib=0,
        checkpoints=[1,2,4,8],dgks_reorthogonalize=True)
    checks = {}
    errors, residual_differences = [], []
    for k in range(1,5):
        x, history, summary = solve(p,dict(cfg,maxit=k),monitor=lambda x,row:False)
        expected, rho = direct_oracle(A,b,k)
        error = la.norm(x-expected)/max(1.,la.norm(expected))
        errors.append(float(error))
        residual_differences.append(abs(summary["latest_model_relative_residual"]-rho))
        assert error < 3e-11, (k,error)
        assert summary["completed_arnoldi_steps"] == k+1, summary
        assert summary["returned_correction_dimension"] == k
        assert summary["A_vector_applications"] == k+2
        assert not summary["TT_used"] and not summary["sketching"]
        assert summary["dgks_second_passes"] > 0
    checks["raw_Krylov_A_squared_oracle_max_relative_error"] = max(errors)
    checks["H_model_vs_direct_transformed_residual_max_difference"] = float(max(residual_differences))
    checks["regular_Arnoldi_action_and_correction_counts"] = True

    xref = Q[:,1:]@((Q[:,1:].T@b)/eig[1:])
    observations = []
    def actual_monitor(x, row):
        observations.append(dict(row))
        return la.norm(x-xref)/la.norm(xref) <= 1e-10
    x, history, summary = solve(p,dict(cfg,maxit=8),monitor=actual_monitor)
    target_error = la.norm(x-xref)/la.norm(xref)
    assert target_error < 2e-11, (target_error,summary)
    assert summary["actual_accuracy_target_met"] and summary["status"] == "actual_accuracy_target"
    assert observations[-1]["final"]
    checks["full_solution_Drazin_relative_error"] = float(target_error)
    checks["external_actual_accuracy_monitor_controls_stop"] = True

    diagonal = np.diag([0.,2.,3.,4.])
    one_b = np.array([.5,1.,0.,0.])
    x, _, summary = solve(NoOracle(b=one_b,action=lambda x:diagonal@x,index=1),cfg,
                          monitor=lambda x,row:False)
    expected = np.array([0.,.5,0.,0.])
    assert la.norm(x-expected) < 1e-14
    assert summary["completed_arnoldi_steps"] == 1 and summary["correction_dimension"] == 1
    checks["first_step_happy_breakdown_solution_error"] = float(la.norm(x-expected))

    zero_b = np.array([.5,0.,0.,0.])
    x, _, summary = solve(NoOracle(b=zero_b,action=lambda x:diagonal@x,index=1),cfg)
    assert la.norm(x) == 0 and summary["status"] == "zero_transformed_rhs"
    checks["zero_Ab_returns_zero_Drazin_solution"] = True

    attempted_actions = [0]
    def injected_guard(phase, amount):
        assert amount >= 0
        if phase == "dense_A_action":
            attempted_actions[0] += 1
            if attempted_actions[0] == 4:
                raise MemoryError("independent injected workspace stop")
    x, _, summary = solve(p,cfg,guard=injected_guard,monitor=lambda x,row:False)
    expected, _ = direct_oracle(A,b,1)
    failure_error = la.norm(x-expected)/max(1.,la.norm(expected))
    assert summary["status"] == "resource_limit" and summary["returned_correction_dimension"] == 1
    assert failure_error < 3e-11
    checks["failed_next_action_retains_last_complete_solution_error"] = float(failure_error)

    x, _, summary = solve(p,dict(cfg,max_basis_bytes=3*b.nbytes),monitor=lambda x,row:False)
    expected, _ = direct_oracle(A,b,2)
    storage_error = la.norm(x-expected)/max(1.,la.norm(expected))
    assert summary["status"] == "resource_limit" and summary["peak_basis_vectors"] == 3
    assert summary["returned_correction_dimension"] == 2 and storage_error < 3e-11
    checks["basis_budget_exit_retains_latest_solution_error"] = float(storage_error)
    checks["reference_or_nullspace_not_read_for_vector_construction"] = True
    print(json.dumps(dict(passed=True,checks=checks),indent=2))
    return checks


if __name__ == "__main__":
    main()
