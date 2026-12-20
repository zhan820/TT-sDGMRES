"""Full-vector view of exactly the same Neumann benchmark; no global matrix.

Tensor entries use C ordering, matching successive TT contractions.  The
manufactured solution is exported only for input/observer validation, not
passed into the ordinary DGMRES algorithm.
"""
from __future__ import annotations

import math
import numpy as np


def tt_to_dense(x):
    value = x.cores[0].detach().numpy()[0]
    for g in x.cores[1:]:
        value = np.tensordot(value, g.detach().numpy(), axes=([-1], [0]))
    return np.ascontiguousarray(value[..., 0].reshape(-1), dtype=np.float64)


class NeumannAction:
    """Unscaled path-Laplacian sum divided by 4d, including endpoint rows."""
    def __init__(self, shape, diffusion=1.0):
        self.shape = tuple(map(int, shape))
        self.size = math.prod(self.shape)
        self.scale = float(diffusion)/(4*len(self.shape))

    def __call__(self, vector):
        vector = np.asarray(vector, dtype=np.float64)
        if vector.shape != (self.size,):
            raise ValueError("Expected a full vector of length prod(shape)")
        tensor = vector.reshape(self.shape)
        result = np.zeros_like(tensor)
        for axis in range(len(self.shape)):
            lower = [slice(None)]*len(self.shape)
            upper = lower.copy()
            lower[axis], upper[axis] = slice(None, -1), slice(1, None)
            lower, upper = tuple(lower), tuple(upper)
            difference = tensor[lower]-tensor[upper]
            result[lower] += difference
            result[upper] -= difference
        result *= self.scale
        return result.reshape(-1)


def evaluate_dense(x, data):
    """Direct full-vector norms of the same actual errors as the TT observer."""
    b, action = data["b"], data["action"]
    residual = b-action(x)
    transformed = action(residual)
    transformed_norm = float(np.linalg.norm(transformed))
    del transformed
    xnorm = float(np.linalg.norm(x))
    reference = data["reference"]
    error = float(np.linalg.norm(x-reference))
    q_scale = 1/math.sqrt(x.size)
    xq = float(np.sum(x)*q_scale)
    constrained = residual-(data["bq"]+xq)*q_scale
    constrained_norm = float(np.linalg.norm(constrained))
    original_norm = float(np.linalg.norm(residual))
    return dict(
        spectral_backward_error=transformed_norm/(data["operator_norm"]**2*xnorm+data["abnorm"]),
        actual_relative_drazin_error=error/data["reference_norm"],
        transformed_relative_residual=transformed_norm/data["abnorm"],
        constrained_relative_residual=constrained_norm/data["fnorm"],
        relative_nullspace_component=abs(xq)/xnorm if xnorm else 0.,
        original_relative_residual=original_norm/data["bnorm"],
        original_residual_floor=abs(data["bq"])/data["bnorm"],
        solution_norm=xnorm, nullspace_component=abs(xq),
        transformed_residual_norm=transformed_norm,
        original_residual_norm=original_norm,
        constrained_residual_norm=constrained_norm)


def build_dense_view(problem):
    b = tt_to_dense(problem["b"])
    reference = tt_to_dense(problem["reference"])
    action = NeumannAction(problem["shape"], problem["metadata"]["parameters"]["diffusion"])
    abnorm = float(np.linalg.norm(action(b)))
    bq = float(b.sum()/math.sqrt(b.size))
    return dict(b=b, reference=reference, action=action, index=1,
        abnorm=abnorm, bnorm=float(np.linalg.norm(b)), bq=bq,
        fnorm=float(np.linalg.norm(b-bq/math.sqrt(b.size))),
        reference_norm=float(np.linalg.norm(reference)),
        operator_norm=problem["metadata"]["operator_spectral_norm"])
