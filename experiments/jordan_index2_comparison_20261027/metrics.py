"""Actual transformed residual metrics for arbitrary known Drazin index.

No reference vector is read. TT sums/actions and QR norms are untruncated.
The generalized-nullspace diagnostic is reported separately and never used
by a Krylov iteration or by the backward-error acceptance predicate.
"""
from __future__ import annotations

import math
from scipy.linalg.blas import dnrm2
import numpy as np
from experiments.neumann_dense_pair_20261026.dense_problem import tt_to_dense
from .problem import DenseAction


def _tt():
    global core, torch, add_tt
    if "core" not in globals():
        from experiments.neumann_papertruncation_20261024.shared import core as _core, torch as _torch, add_tt as _add
        core, torch, add_tt = _core, _torch, _add


def _ratio(numerator, denominator):
    numerator, denominator = float(numerator), float(denominator)
    return numerator/denominator if denominator > 0 else (0. if numerator == 0 else math.inf)


def transformed_rhs_norm(problem):
    _tt()
    value = problem["b"]
    for _ in range(int(problem["index"])):
        value = problem["action"](value)
    return float(core.norm_tt(value))


def generalized_null_coefficients_tt(x, index):
    """Orthogonal projection coefficients onto e_j (x) constant_spatial."""
    _tt()
    env = x.cores[0].new_ones(1)
    for g in reversed(x.cores[1:]):
        env = torch.einsum("rns,s->r", g, env)/math.sqrt(g.shape[1])
    coefficients = torch.einsum("anr,r->n", x.cores[0], env)
    return coefficients[:int(index)].detach().numpy()


def build_dense_view(problem):
    b = tt_to_dense(problem["b"])
    action = DenseAction(problem["shape"], problem["metadata"]["parameters"])
    a = int(problem["index"])
    value = b
    for _ in range(a):
        value = action(value)
    return dict(b=b, action=action, index=a, shape=tuple(problem["shape"]),
                abnorm=float(dnrm2(value)),
                operator_norm=float(problem["metadata"]["operator_spectral_norm"]))


def evaluate_dense(x, data):
    b, action, a = data["b"], data["action"], int(data["index"])
    if not isinstance(x, np.ndarray) or x.ndim != 1 or x.dtype != np.float64 or x.shape != b.shape:
        raise TypeError("Expected a matching full float64 vector")
    value = b-action(x)
    for _ in range(a):
        value = action(value)
    rnorm = float(dnrm2(value))
    xnorm = float(dnrm2(x))
    beta, norm_a = float(data["abnorm"]), float(data["operator_norm"])
    n = int(data.get("shape", getattr(action, "shape", ()))[0])
    coeffs = x.reshape(n, -1)[:a].sum(axis=1)/math.sqrt(x.size//n)
    nullnorm = float(dnrm2(coeffs))
    return dict(spectral_backward_error=_ratio(rnorm, norm_a**(a+1)*xnorm+beta),
                transformed_relative_residual=_ratio(rnorm, beta),
                transformed_residual_norm=rnorm, solution_norm=xnorm,
                generalized_nullspace_component=nullnorm,
                relative_generalized_nullspace_component=_ratio(nullnorm, xnorm))


def evaluate_tt(x, problem):
    _tt()
    b, action, a = problem["b"], problem["action"], int(problem["index"])
    if x.shape != b.shape:
        raise ValueError("Candidate and RHS shapes differ")
    beta = float(problem["_abnorm"])
    value = add_tt(b, core.scale_left(action(x), -1.))
    for _ in range(a):
        value = action(value)
    rnorm = float(core.norm_tt(value))
    xnorm = float(core.norm_tt(x))
    norm_a = float(problem["metadata"]["operator_spectral_norm"])
    nullnorm = float(dnrm2(generalized_null_coefficients_tt(x, a)))
    return dict(spectral_backward_error=_ratio(rnorm, norm_a**(a+1)*xnorm+beta),
                transformed_relative_residual=_ratio(rnorm, beta),
                transformed_residual_norm=rnorm, solution_norm=xnorm,
                generalized_nullspace_component=nullnorm,
                relative_generalized_nullspace_component=_ratio(nullnorm, xnorm))
