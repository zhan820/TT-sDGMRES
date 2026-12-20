"""Actual backward-error-only metrics for the Neumann comparison.

Neither construction nor evaluation reads a reference solution or nullspace
vector.  Problem manufacturing is external.  Every norm is computed from an
explicit residual vector or an untruncated TT residual, never a difference of
squared norms.  No TT-round participates in evaluation.
"""
from __future__ import annotations

import math
from experiments.neumann_papertruncation_20261024.shared import core, add_tt, np
from scipy.linalg.blas import dnrm2
from experiments.neumann_dense_pair_20261026.dense_problem import NeumannAction, tt_to_dense


def _ratio(numerator, denominator):
    numerator, denominator = float(numerator), float(denominator)
    if denominator > 0:
        return numerator/denominator
    return 0. if numerator == 0 else math.inf


def build_dense_view(problem):
    """Expand only b; prepare the independent full-vector norm of Ab.

    This is setup work and should run before either timed solver.  It does
    not expand or retain the manufactured reference, and needs no q.
    """
    b = tt_to_dense(problem["b"])
    metadata = problem["metadata"]
    action = NeumannAction(problem["shape"], metadata["parameters"]["diffusion"])
    abnorm = float(dnrm2(action(b)))
    return dict(b=b, action=action, index=int(problem.get("index", 1)),
                abnorm=abnorm, operator_norm=float(metadata["operator_spectral_norm"]))


def evaluate_dense(x, data):
    """Evaluate eta_D and the original A-transformed residual, using full vectors."""
    b, action = data["b"], data["action"]
    if not isinstance(x, np.ndarray) or x.ndim != 1 or x.dtype != np.float64 or x.shape != b.shape:
        raise TypeError("Expected a matching full float64 vector")
    residual = b-action(x)
    transformed = action(residual)
    transformed_norm = float(dnrm2(transformed))
    xnorm = float(dnrm2(x))
    abnorm = float(data["abnorm"])
    norm_A = float(data["operator_norm"])
    return dict(spectral_backward_error=_ratio(transformed_norm, norm_A**2*xnorm+abnorm),
                transformed_relative_residual=_ratio(transformed_norm, abnorm),
                transformed_residual_norm=transformed_norm, solution_norm=xnorm)


def evaluate_tt(x, problem):
    """Evaluate the same four quantities using exact TT sums and QR norms.

    ``problem['_abnorm']`` must have been prepared before timing as
    norm_tt(action(b)).  Requiring it avoids hidden repeated A*b work in
    every checkpoint.  This function makes exactly two action calls.
    """
    b, action = problem["b"], problem["action"]
    if x.shape != b.shape:
        raise ValueError("Candidate and original RHS TT shapes differ")
    abnorm = float(problem["_abnorm"])
    residual = add_tt(b, core.scale_left(action(x), -1.))
    transformed_norm = core.norm_tt(action(residual))
    xnorm = core.norm_tt(x)
    norm_A = float(problem["metadata"]["operator_spectral_norm"])
    return dict(spectral_backward_error=_ratio(transformed_norm, norm_A**2*xnorm+abnorm),
                transformed_relative_residual=_ratio(transformed_norm, abnorm),
                transformed_residual_norm=float(transformed_norm), solution_norm=float(xnorm))
