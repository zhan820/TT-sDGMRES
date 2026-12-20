"""Independent small dense and polynomial checks for the TT DCA port.

Only these validation fixtures form n**d arrays.  Production solvers do not.
Coefficients are checked by numerical Gauss-Chebyshev integration, while
iterates are checked by an explicit spectral polynomial, not by copying the
four-term implementation.
"""
from __future__ import annotations

import hashlib
import json
import math

from experiments.neumann_papertruncation_20261024.shared import core, torch, np
from experiments.neumann_papertruncation_20261024.problem import build_problem
from experiments.neumann_papertruncation_20261024.neumann_kernels import structured_action
from experiments.neumann_papertruncation_20261024.validate_problem import dense, independent_matrix
from experiments.neumann_dca_comparison_20261025.dca_solver import solve


def coefficients_by_quadrature(lower, upper, count, samples=65536):
    """Equation (3.6)/(4.6): orthogonal projection of lambda**(-2).

    Midpoint Gauss-Chebyshev nodes integrate the weighted functions on
    [-1,1]; division by the analytic Chebyshev norm is independent of the
    closed-form coefficients used by the solver.
    """
    c, f = (upper+lower)/2., (upper-lower)/2.
    theta = np.pi*(np.arange(samples)+.5)/samples
    inverse_square = (c+f*np.cos(theta))**(-2)
    return np.array([(1. if k == 0 else 2.)*
        np.mean(np.cos(k*theta)*inverse_square) for k in range(count)])


def coefficients_closed_form(lower, upper, count):
    c, f = (upper+lower)/2., (upper-lower)/2.
    gap = math.sqrt(lower*upper)
    rate = f/(c+gap)
    return np.array([(1. if k == 0 else 2.)*(-rate)**k*(c+k*gap)/gap**3
                     for k in range(count)])


def polynomial_oracle(matrix, rhs, lower, upper, count):
    """x_(a+count)=A sum_{j<count}delta_j T_j((A-cI)/f)b, a=1."""
    eigenvalues, vectors = np.linalg.eigh(matrix)
    # The one exact zero eigenvalue may appear as a signed roundoff number.
    eigenvalues[np.abs(eigenvalues) < 1e-13] = 0.
    c, f = (upper+lower)/2., (upper-lower)/2.
    expansion = np.polynomial.chebyshev.chebval(
        (eigenvalues-c)/f, coefficients_by_quadrature(lower, upper, count))
    return vectors @ ((eigenvalues*expansion)*(vectors.T@rhs))


def fingerprint(problem):
    result = hashlib.sha256()
    for g in problem["b"].cores:
        result.update(g.numpy().tobytes())
    for g in problem["operator_cores"]:
        result.update(g.numpy().tobytes())
    return result.hexdigest()


class NoPrivilegedData(dict):
    def __getitem__(self, key):
        if key in ("reference", "q"):
            raise AssertionError("DCA accessed reference or known null vector")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in ("reference", "q"):
            raise AssertionError("DCA accessed reference or known null vector")
        return super().get(key, default)


def main():
    report = {}
    # A modest spectral interval avoids loss of quadrature accuracy in this
    # coefficient check; separate large-condition scalar checks are elsewhere.
    lower, upper, count = .035, 1.7, 12
    closed = coefficients_closed_form(lower, upper, count)
    integral = coefficients_by_quadrature(lower, upper, count)
    coefficient_error = float(np.max(np.abs(closed-integral)/np.maximum(np.abs(closed), 1.)))
    assert coefficient_error < 5e-12, coefficient_error
    report["coefficient_vs_Gauss_Chebyshev_integral_max_relative_error"] = coefficient_error

    n, dimension = 4, 3
    p = build_problem(n, dimension)
    p["action"] = lambda x: structured_action(p, x)
    matrix = independent_matrix(n, dimension, 1.).numpy()
    rhs, q = dense(p["b"]).numpy(), dense(p["q"]).numpy()
    metadata = p["metadata"]
    lower = metadata["smallest_positive_eigenvalue"]
    upper = metadata["operator_spectral_norm"]
    view = NoPrivilegedData({k:v for k,v in p.items() if k not in ("q","reference")})
    original = fingerprint(p)
    errors = {}
    cfg = dict(round_eps=1e-14, rank_cap=1000, basis_cap=1000,
               max_seconds=30., check_every=1000, stop_tol=1e-30,
               workspace_mib=128, index=1)
    for updates in (1, 2, 3, 5, 9):
        x, history, summary = solve(view, dict(cfg, maxit=updates))
        assert x is not None, summary
        observed = dense(x).numpy()
        expected = polynomial_oracle(matrix, rhs, lower, upper, updates)
        error = float(np.linalg.norm(observed-expected)/np.linalg.norm(expected))
        assert error < 3e-10, (updates, error, summary)
        assert abs(float(q@observed)) < 2e-11*max(1., np.linalg.norm(observed))
        errors[str(updates)] = error
    report["TT_vs_explicit_spectral_polynomial_relative_errors"] = errors
    assert fingerprint(p) == original
    report["input_b_and_operator_unchanged"] = True
    report["reference_and_known_null_vector_not_accessed"] = True

    # Explicit residual polynomial is 1-lambda**2*v(lambda), so index-one
    # conditions p(0)=1 and p'(0)=0 hold algebraically for every partial sum.
    delta = coefficients_by_quadrature(lower, upper, 7)
    chebyshev = np.polynomial.Chebyshev(delta, domain=[lower, upper])
    vpoly = chebyshev.convert(kind=np.polynomial.Polynomial)
    residual = np.polynomial.Polynomial([1.])-np.polynomial.Polynomial([0.,0.,1.])*vpoly
    assert residual(0.) == 1. and residual.deriv()(0.) == 0.
    report["zero_eigenvalue_conditions"] = dict(p0=float(residual(0.)), pprime0=float(residual.deriv()(0.)))

    converged_cfg = dict(cfg, maxit=300, stop_tol=1e-10, check_every=5)
    xc, hc, sc = solve(view, converged_cfg)
    assert xc is not None, sc
    xd = dense(xc).numpy()
    expected = np.linalg.pinv(matrix, rcond=1e-13)@rhs
    drazin_error = float(np.linalg.norm(xd-expected)/np.linalg.norm(expected))
    transformed = float(np.linalg.norm(matrix@(rhs-matrix@xd))/np.linalg.norm(matrix@rhs))
    assert drazin_error < 1e-8 and transformed < 1e-9, (drazin_error, transformed, sc)
    report["small_original_inconsistent_system_Drazin_relative_error"] = drazin_error
    report["small_original_transformed_relative_residual"] = transformed
    report["native_status"] = sc.get("status")

    # The transformed zero-RHS case is detected by A*b, without looking up q.
    pure_null = NoPrivilegedData({**view, "b":p["q"]})
    xz, hz, sz = solve(pure_null, dict(cfg, maxit=4))
    assert xz is not None and core.norm_tt(xz) < 1e-12, sz
    report["pure_null_rhs_returns_zero_Drazin_solution"] = True

    # Check scheduling and charged work counters: N updates use N A-actions
    # including u=Ab, plus two A-actions per actual residual check.
    xs, hs, ss = solve(view, dict(cfg, maxit=8, check_every=3))
    assert [row["iteration"] for row in hs] == [3, 6, 8], hs
    assert ss["iterations"] == 8 and ss["round_calls"] == 16
    assert ss["native_checks"] == 3 and ss["A_vector_applications"] == 14, ss
    xsd = dense(xs).numpy()
    checked = float(np.linalg.norm(matrix@(rhs-matrix@xsd))/np.linalg.norm(matrix@rhs))
    assert abs(checked-hs[-1]["actual_transformed_relative_residual"]) < 3e-12
    report["native_check_schedule_and_work_counters_correct"] = True

    update_checks = [0]
    def fail_third_update(phase, amount):
        assert amount >= 0
        if phase == "dca_solution_update_round":
            update_checks[0] += 1
            if update_checks[0] == 3:
                raise MemoryError("independent injected failure before third commit")
    xi, hi, si = solve(view, dict(cfg, maxit=5), guard=fail_third_update)
    expected_i = polynomial_oracle(matrix, rhs, lower, upper, 2)
    interrupted_error = float(np.linalg.norm(dense(xi).numpy()-expected_i)/np.linalg.norm(expected_i))
    assert xi is not None and si["iterations"] == 2 and si["status"] == "resource_limit", si
    assert interrupted_error < 3e-10
    report["injected_failure_retains_last_complete_iterate_relative_error"] = interrupted_error

    # A hard rank cap is respected and is not confused with certified eps.
    xt, ht, st = solve(view, dict(cfg, maxit=9, rank_cap=1, basis_cap=1))
    assert xt is not None and max(xt.ranks) == 1 and st["peak_rank"] == 1, st
    limited_error = float(np.linalg.norm(dense(xt).numpy()-polynomial_oracle(
        matrix, rhs, lower, upper, 9))/np.linalg.norm(polynomial_oracle(matrix, rhs, lower, upper, 9)))
    assert limited_error > 1e-5
    report["rank_one_cap_respected"] = True
    report["rank_one_truncation_can_change_paper_iterate_relative_error"] = limited_error
    report["passed"] = True
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
