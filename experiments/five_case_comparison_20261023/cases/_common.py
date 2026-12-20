"""Core-only construction utilities; no global dense matrices or tensors."""
from __future__ import annotations

import math
from ..backend import core, torch, np, apply_mpo, sum_tt, normalize, canonicalize


def parameters(defaults, overrides):
    unknown = set(overrides) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown case parameters: {sorted(unknown)}")
    result = dict(defaults)
    result.update(overrides)
    for key in ("n", "d", "seed", "reference_terms"):
        if int(result[key]) != result[key]:
            raise ValueError(f"{key} must be an integer")
        result[key] = int(result[key])
    if result["n"] < 3 or result["d"] < 2:
        raise ValueError("Use n >= 3 and d >= 2.")
    if result["reference_terms"] < 1:
        raise ValueError("reference_terms must be positive")
    if not math.isfinite(float(result["null_component"])):
        raise ValueError("null_component must be finite")
    return result


def rank_one(factors):
    return core.TTN([torch.as_tensor(v, dtype=torch.float64).reshape(1, -1, 1)
                     for v in factors])


def constant(shape):
    return rank_one([np.ones(n) / math.sqrt(n) for n in shape])


def neumann_laplacian(n):
    """Unscaled path-graph Laplacian; L @ ones = 0 exactly."""
    matrix = torch.diag(torch.tensor([1.] + [2.] * (n - 2) + [1.], dtype=torch.float64))
    for j in range(n - 1):
        matrix[j, j + 1] = matrix[j + 1, j] = -1.
    return matrix


def cyclic_shift(n):
    matrix = torch.zeros((n, n), dtype=torch.float64)
    matrix[torch.arange(n), (torch.arange(n) + 1) % n] = 1.
    return matrix


def nearest_neighbor_mpo(local_terms, neighbor_terms=None):
    """sum_i H_i + sum_i sum_c L_ic (x) R_ic with MPO rank <= 2+C.

    neighbor_terms[i] contains the (L, R) pairs on bond (i, i+1).
    The finite-state construction accumulates the sum directly, rather than
    block-summing a long list of full Kronecker-product MPOs.
    """
    d = len(local_terms)
    neighbor_terms = neighbor_terms if neighbor_terms is not None else [[] for _ in range(d - 1)]
    if len(neighbor_terms) != d - 1:
        raise ValueError("One list of interactions is required per adjacent bond")
    channels = max((len(terms) for terms in neighbor_terms), default=0)
    bond_rank = channels + 2
    last = bond_rank - 1
    result = []
    for mu, local in enumerate(local_terms):
        n = local.shape[0]
        eye = torch.eye(n, dtype=torch.float64)
        block = torch.zeros((bond_rank, n, n, bond_rank), dtype=torch.float64)
        block[0, :, :, 0] = eye
        block[last, :, :, last] = eye
        block[0, :, :, last] = local
        if mu < d - 1:
            for channel, (left, _) in enumerate(neighbor_terms[mu], start=1):
                block[0, :, :, channel] = left
        if mu > 0:
            for channel, (_, right) in enumerate(neighbor_terms[mu - 1], start=1):
                block[channel, :, :, last] = right
        if mu == 0:
            block = block[0:1]
        if mu == d - 1:
            block = block[:, :, :, last:last + 1]
        result.append(block.contiguous())
    return tuple(result)


def manufactured_reference(shape, seed, terms=3, spatial_start=0):
    """Known range-space vector with broad local frequencies, TT rank <= terms.

    Each product has one spatial factor orthogonal to the constant vector.
    For the Jordan problem this excludes its entire generalized zero space.
    """
    rng = np.random.default_rng(seed)
    vectors, weights = [], []
    for j in range(terms):
        zero_mode = spatial_start + j % (len(shape) - spatial_start)
        factors = []
        for mu, n in enumerate(shape):
            grid = np.arange(n) + 0.5
            frequencies = np.arange(n)
            modes = np.cos(np.pi * grid[:, None] * frequencies[None, :] / n)
            modes[:, 0] /= math.sqrt(n)
            modes[:, 1:] *= math.sqrt(2. / n)
            coefficients = rng.normal(size=n) / np.sqrt(1. + frequencies)
            if mu == zero_mode:
                coefficients[0] = 0.
            factor = modes @ coefficients
            if mu == zero_mode:
                factor -= factor.mean()
            factors.append(factor / np.linalg.norm(factor))
        vectors.append(rank_one(factors))
        weights.append(float(rng.normal()))
    return normalize(canonicalize(sum_tt(vectors, weights)))


def finish(name, params, operator_cores, index, description, details=None,
           spatial_start=0, null_basis=None):
    shape = (params["n"],) * params["d"]
    reference = manufactured_reference(shape, params["seed"], params["reference_terms"], spatial_start)
    if null_basis is None:
        null_basis = [constant(shape)]
    contamination = null_basis[-1]
    def action(x):
        return apply_mpo(operator_cores, x)
    b = canonicalize(sum_tt([action(reference), contamination], [1., float(params["null_component"])]))
    metadata = {
        "family": name, "shape": list(shape), "N": math.prod(shape),
        "n": params["n"], "d": params["d"], "index": index,
        "problem_seed": params["seed"], "parameters": dict(params),
        "operator": description, "operator_ranks": [int(g.shape[-1]) for g in operator_cores[:-1]],
        "reference_max_rank": max(reference.ranks),
        "rhs": "b = A*x_star + null_component*q; A^index*q = 0",
        "reference": "x_star = A^D*b is manufactured, and is never used by the solver",
        "null_basis_kind": "orthonormal generalized nullspace basis" if index > 1 else "orthonormal nullspace basis",
        "dense_global_objects": False,
    }
    if details:
        metadata.update(details)
    return dict(shape=shape, b=b, reference=reference, action=action,
                operator_cores=operator_cores, index=index, null_basis=null_basis,
                constant=contamination, metadata=metadata)
