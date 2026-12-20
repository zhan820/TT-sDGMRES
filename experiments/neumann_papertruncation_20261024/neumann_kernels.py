"""Exact local Neumann structure for both solvers, without changing their steps.

I is copied, L uses adjacent differences, and qq^T acts by a physical mean.
The global operators, RHS, randomness, TT ranks, and rounding policy are not
changed. No physical n-by-n intermediate is formed inside these kernels.
"""
from __future__ import annotations

from contextlib import contextmanager

try:
    from .shared import core, torch, amen_source
except ImportError:
    from shared import core, torch, amen_source


def _parameters(problem):
    metadata = problem["metadata"]
    if metadata.get("family") != "neumann" or problem["index"] != 1:
        raise ValueError("Structured kernels require the existing index-one Neumann problem")
    shape = tuple(problem["shape"])
    if len(shape) < 2 or len(set(shape)) != 1:
        raise ValueError("Structured kernels require equal physical mode sizes")
    return shape, float(metadata["parameters"]["diffusion"])/(4*len(shape))


def _channels(k, d, projected):
    if k == 0:
        channels = [(0, 0, "I"), (0, 1, "L")]
        if projected:
            channels.append((0, 2, "P"))
    elif k == d-1:
        channels = [(0, 0, "L"), (1, 0, "I")]
        if projected:
            channels.append((2, 0, "P"))
    else:
        channels = [(0, 0, "I"), (0, 1, "L"), (1, 1, "I")]
        if projected:
            channels.append((2, 2, "P"))
    return channels


def _physical_cache(y, channels, scale):
    """Apply each distinct local physical operator once to y[r,n,R]."""
    values = {}
    for _, _, kind in channels:
        if kind in values:
            continue
        if kind == "I":
            values[kind] = y
        elif kind == "L":
            difference = y[:, :-1, :]-y[:, 1:, :]
            image = torch.zeros_like(y)
            image[:, :-1, :] += difference
            image[:, 1:, :] -= difference
            values[kind] = image*scale
        elif kind == "P":
            values[kind] = y.mean(dim=1, keepdim=True).expand_as(y)
        else:
            raise ValueError(f"Unknown Neumann physical block {kind}")
    return values


def structured_action(problem, x):
    """Return A*x with exactly the original MPO-product bond ordering.

    This applies A once; it neither constructs nor reuses an operator power.
    The nonzero channels fill (A-left,x-left,n,A-right,x-right) before the
    product bonds are flattened, matching problem.apply_mpo.
    """
    shape, scale = _parameters(problem)
    if x.shape != shape:
        raise ValueError("Candidate shape differs from the Neumann problem")
    result = []
    for k, (a, g) in enumerate(zip(problem["operator_cores"], x.cores)):
        channels = _channels(k, len(shape), projected=False)
        values = _physical_cache(g, channels, scale)
        image = g.new_zeros((a.shape[0], g.shape[0], shape[k], a.shape[3], g.shape[2]))
        for left, right, kind in channels:
            image[left, :, :, right, :] = values[kind]
        result.append(image.reshape(a.shape[0]*g.shape[0], shape[k], a.shape[3]*g.shape[2]))
    return core.TTN(result)


@contextmanager
def structured_amen(problem, operator_G):
    """Temporarily replace AMEn contractions on this exact G core sequence.

    G must be the result of problem.spd_system(), with its unmodified block
    layout. Unknown core objects fall back to the original generic functions.
    All three functions are restored even after an exception. This modifies
    module-level callables temporarily, so concurrent AMEn calls must not run
    inside this context. Ordinary TT truncation and local_matrix are untouched.
    """
    shape, scale = _parameters(problem)
    if len(operator_G) != len(shape):
        raise ValueError("G order differs from the Neumann problem")
    lookup = {}
    for k, a in enumerate(operator_G):
        expected = (1 if k == 0 else 3, shape[k], shape[k], 1 if k == len(shape)-1 else 3)
        if tuple(a.shape) != expected:
            raise ValueError("G does not have the known Neumann-plus-projector block layout")
        lookup[id(a)] = _channels(k, len(shape), projected=True)
    original = (amen_source.local_product, amen_source.phi_left_a, amen_source.phi_right_a)

    def local_product(left, a, right, x):
        channels = lookup.get(id(a))
        if channels is None:
            return original[0](left, a, right, x)
        values = _physical_cache(x, channels, scale)
        result = x.new_zeros((left.shape[0], x.shape[1], right.shape[0]))
        for s, S, kind in channels:
            partial = torch.einsum("lr,rnR->lnR", left[:, s, :], values[kind])
            result += torch.einsum("lnR,LR->lnL", partial, right[:, S, :])
        return result

    def phi_left_a(phi, x, a, y):
        channels = lookup.get(id(a))
        if channels is None:
            return original[1](phi, x, a, y)
        values = _physical_cache(y, channels, scale)
        result = y.new_zeros((x.shape[2], a.shape[3], y.shape[2]))
        for s, S, kind in channels:
            partial = torch.einsum("lr,rnR->lnR", phi[:, s, :], values[kind])
            result[:, S, :] += torch.einsum("lnL,lnR->LR", x, partial)
        return result

    def phi_right_a(phi, x, a, y):
        channels = lookup.get(id(a))
        if channels is None:
            return original[2](phi, x, a, y)
        values = _physical_cache(y, channels, scale)
        result = y.new_zeros((x.shape[0], a.shape[0], y.shape[0]))
        for s, S, kind in channels:
            partial = torch.einsum("LR,rnR->rnL", phi[:, S, :], values[kind])
            result[:, s, :] += torch.einsum("lnL,rnL->lr", x, partial)
        return result

    try:
        amen_source.local_product = local_product
        amen_source.phi_left_a = phi_left_a
        amen_source.phi_right_a = phi_right_a
        yield
    finally:
        amen_source.local_product, amen_source.phi_left_a, amen_source.phi_right_a = original
