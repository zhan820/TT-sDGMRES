"""Independent small dense checks only; no production-size dense allocation."""
from __future__ import annotations

import json
import math

try:
    from .shared import core, torch, np, add_tt
    from .problem import build_problem, spd_system, evaluate, apply_mpo
except ImportError:
    from shared import core, torch, np, add_tt
    from problem import build_problem, spd_system, evaluate, apply_mpo


def dense(x):
    value = x.cores[0][0]
    for g in x.cores[1:]:
        value = torch.tensordot(value, g, dims=([-1], [0]))
    return value[..., 0].reshape(-1)


def independent_matrix(n, d, diffusion):
    """Build a small matrix directly from graph edges, independent of the MPO."""
    local = torch.zeros((n, n), dtype=torch.float64)
    for edge in range(n-1):
        v = torch.zeros(n, dtype=torch.float64)
        v[edge], v[edge+1] = 1., -1.
        local += torch.outer(v, v)
    eye = torch.eye(n, dtype=torch.float64)
    a = torch.zeros((n**d, n**d), dtype=torch.float64)
    for mu in range(d):
        term = torch.ones((1, 1), dtype=torch.float64)
        for k in range(d):
            term = torch.kron(term, local if k == mu else eye)
        a += term
    return a*(diffusion/(4*d))


def main():
    n, d = 4, 3
    p = build_problem(n, d)
    a = independent_matrix(n, d, 1.)
    b, q, ref = dense(p["b"]), dense(p["q"]), dense(p["reference"])
    norm = torch.linalg.vector_norm
    eig, eigvectors = torch.linalg.eigh(a)
    keep = eig > 1e-13
    drazin = eigvectors[:, keep] @ ((eigvectors[:, keep].T @ b)/eig[keep])
    # Removing this key ensures the solver reformulation cannot consult it.
    solver_view = {k: v for k, v in p.items() if k != "reference"}
    g_mpo, f_tt, constraint = spd_system(solver_view)
    f, g = b-q*torch.dot(q, b), a+torch.outer(q, q)
    generator = torch.Generator().manual_seed(497)
    test = core.gaussian_tt((n,)*d, (1, 2, 2, 1), generator)
    matrix_error = float(norm(dense(p["action"](test))-a @ dense(test)))
    spd_error = float(norm(dense(apply_mpo(g_mpo, test))-g @ dense(test)))
    reference_error = float(norm(drazin-ref)/norm(drazin))
    rhs_error = float(norm(dense(f_tt)-f))
    assert matrix_error < 2e-13
    assert spd_error < 2e-13
    assert reference_error < 2e-12
    assert rhs_error < 2e-13
    assert float(norm(a @ q)) < 1e-14
    assert abs(float(torch.dot(q, ref))) < 2e-14
    assert abs(float(torch.dot(q, b))-.1) < 2e-14
    assert float(torch.linalg.eigvalsh(g).min()) > 0
    assert abs(float(eig[-1])-p["metadata"]["operator_spectral_norm"]) < 2e-14
    assert abs(float(eig[1])-p["metadata"]["smallest_positive_eigenvalue"]) < 2e-14

    polluted = add_tt(p["reference"], core.scale_left(p["q"], .3))
    perturbed = add_tt(polluted, core.scale_left(test, .2))
    candidates = [core.zero_tt((n,)*d), p["reference"], polluted, perturbed]
    metric_error = 0.
    for x in candidates:
        xd = dense(x)
        r, ab = b-a @ xd, a @ b
        xn = float(norm(xd))
        expected = dict(
            transformed_relative_residual=float(norm(a @ r)/norm(ab)),
            constrained_relative_residual=float(norm(g @ xd-f)/norm(f)),
            actual_relative_drazin_error=float(norm(xd-ref)/norm(ref)),
            relative_nullspace_component=abs(float(torch.dot(q, xd)))/xn if xn else 0.,
            original_relative_residual=float(norm(r)/norm(b)),
            original_residual_floor=abs(float(torch.dot(q, b)))/float(norm(b)),
            spectral_backward_error=float(norm(a @ r))/(float(eig[-1])**2*xn+float(norm(ab))))
        observed = evaluate(x, p)
        for key, value in expected.items():
            metric_error = max(metric_error, abs(observed[key]-value))
            assert abs(observed[key]-value) < 3e-12, (key, observed[key], value)
        assert observed["original_relative_residual"]+1e-13 >= observed["original_residual_floor"]

    exact = evaluate(p["reference"], p)
    constant_error = evaluate(polluted, p)
    assert exact["constrained_relative_residual"] < 3e-13
    assert abs(exact["original_relative_residual"]-exact["original_residual_floor"]) < 3e-13
    assert constant_error["transformed_relative_residual"] < 3e-13
    assert constant_error["constrained_relative_residual"] > .1
    assert abs(constant_error["actual_relative_drazin_error"]-.3) < 2e-13

    # Validate the exact former problem definition, not just the new formula.
    from experiments.five_case_comparison_20261023.cases.neumann import build as old_build
    old = old_build(n=n, d=d)
    old_reference_error = float(norm(dense(old["reference"])-ref))
    old_rhs_error = float(norm(dense(old["b"])-b))
    assert old_reference_error < 2e-12
    assert old_rhs_error < 2e-12

    rounded = core.round_tt(perturbed, 1e-6, cap=1000)
    rounding_error = float(norm(dense(rounded)-dense(perturbed))/norm(dense(perturbed)))
    assert rounding_error <= 1.0001e-6
    report = dict(passed=True, dense_validation_only=dict(n=n, d=d, N=n**d),
                  action_dense_error=matrix_error, spd_action_dense_error=spd_error,
                  drazin_reference_relative_error=reference_error, spd_rhs_error=rhs_error,
                  maximum_metric_absolute_error=metric_error,
                  old_reference_difference=old_reference_error, old_rhs_difference=old_rhs_error,
                  source_round_relative_error=rounding_error,
                  source_round_ranks=list(rounded.ranks),
                  original_residual_floor=exact["original_residual_floor"],
                  null_pollution_rhoD=constant_error["transformed_relative_residual"],
                  null_pollution_rhoG=constant_error["constrained_relative_residual"],
                  spd_reference_used=constraint["reference_used"],
                  explicit_global_objects="only these n=4,d=3 validation arrays")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
