"""Modewise tensor Krylov projection for the interacting and overflow chains.

Kressner and Tobler, Algorithm 2 and section 6, with two changes for the
singular coupled generators: retain the constant and terminal-state vectors
in each mode, and regularize only the inverse basis steps.  Every projected
operator core uses the original, nonsymmetric MPO, including its couplings.
"""
import math

import torch

from engine import core
from product_space import _map, lift
from chain_models import apply_mpo


def _bases(local, width, extended):
    """Build all mode bases in parallel, with two orthogonalization passes."""
    d, n, _ = local.shape
    q = local.new_full((d, n, 1), 1.0 / math.sqrt(n))
    endpoint = local.new_zeros((d, n, 1))
    endpoint[:, -1] = 1.

    def append(v):
        nonlocal q
        for _ in range(2):
            v = v - q @ (q.transpose(1, 2) @ v)
        v = v / torch.linalg.vector_norm(v, dim=1, keepdim=True)
        q = torch.cat((q, v), dim=2)
        return v

    positive = negative = append(endpoint)
    if extended:
        # local = -L_i and local @ 1 = 0. The correction is 11^T/n.
        regular = local + q[:, :, :1] @ q[:, :, :1].transpose(1, 2)
    for j in range(2, width):
        if extended and j % 2 == 0:
            negative = append(torch.linalg.solve(regular, negative))
        else:
            positive = append(local @ positive)
    err = float(torch.linalg.matrix_norm(
        q.transpose(1, 2) @ q - torch.eye(width, device=q.device, dtype=q.dtype)
    ).max())
    if not math.isfinite(err) or err > 1.e-11:
        raise ArithmeticError(f"Mode Krylov basis breakdown, orthogonality error {err}")
    return tuple(q.unbind(0)), err


def build_projection(p, strategy):
    """Return mode bases, the Galerkin problem and storage/accuracy diagnostics.

    pM uses 1 and M-1 ordinary Krylov directions starting at e_n.  xM,
    M = 2k + 1, uses 1, e_n, k-1 positive powers and k inverse powers.
    Only the original-space residual after lift(U, x) tests the original
    problem.  The reduced action alone cannot perform that test.
    """
    a, b = p['A_operator'], p['b']
    if a.name not in ('markov', 'overflow') or p['index'] != 1:
        raise ValueError("Expected a chain problem from chain_runner.build")
    if strategy[:1] not in ('p', 'x') or not strategy[1:].isdigit():
        raise ValueError(f"Unknown projection strategy {strategy}")
    width = int(strategy[1:])
    extended = strategy[0] == 'x'
    if not 3 <= width <= a.n or (extended and width % 2 == 0):
        raise ValueError(f"Invalid width {width} for {strategy} on {a.dims}")

    local = -(torch.diag_embed(a.diag) + torch.diag_embed(a.up[:, :-1], offset=1)
              + torch.diag_embed(a.down[:, 1:], offset=-1))
    U, orth_error = _bases(local, width, extended)
    dims = tuple(u.shape[1] for u in U)
    reduced_b = _map([u.T for u in U], b)
    diff = core.ttn_axpy(b, lift(U, reduced_b), -1., eps=None)
    rhs_error = core.ttn_norm(diff) / core.ttn_norm(b)
    if not math.isfinite(rhs_error) or rhs_error > 1.e-11:
        raise ArithmeticError(f"RHS not represented in product space, error {rhs_error}")

    mpo = tuple(torch.einsum('ip,aijb,jq->apqb', u, w, u).contiguous()
                for u, w in zip(U, p['operator_cores']))
    info = dict(strategy=strategy, width=width, reduced_N=math.prod(dims),
                reduced_dims=list(dims), projection_bytes=sum(
                    u.numel() * u.element_size() for u in U),
                orth_error=orth_error, rhs_error=rhs_error)
    metadata = dict(family='projected_' + a.name, N=math.prod(dims), shape=dims,
                    ranks=[w.shape[-1] for w in mpo[:-1]], projection=strategy)
    reduced = dict(shape=dims, b=reduced_b, index=p['index'], operator_cores=mpo,
                   action=lambda x: apply_mpo(mpo, x), metadata=metadata)
    return U, reduced, info
