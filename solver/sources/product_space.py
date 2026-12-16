"""Tensor-product block Krylov projection for the archived Neumann example.

Kressner--Tobler, Algorithm 2, adapted to TT right-hand sides and an
index-one operator.  A block contains the numerical range of a mode
unfolding.  Its constant direction is retained explicitly.  Level one
uses only the initial block.  Each additional level adds one block
Arnoldi step.  The full tensor-product basis is never formed.
"""
import math
import torch
import tt_core as core


def _map(matrices, x):
    if len(matrices) != x.d:
        raise ValueError("Expected one matrix per mode")
    return core.TTN([torch.einsum("ij,ajb->aib", m, g)
                     for m, g in zip(matrices, x.cores)])


def lift(U, x):
    """Return the original-space TT represented by projected coordinates x."""
    return _map(U, x)


def _centers(x):
    # Both exterior factors at a mixed-canonical center are isometries.
    # The small center unfolding therefore has the same left singular
    # subspaces as the full mode unfolding, even for redundant TT bonds.
    chain = core._ttn_left_qr([g.clone() for g in x.cores])
    centers = [None] * x.d
    for j in reversed(range(x.d)):
        a, n, b = chain[j].shape
        centers[j] = chain[j].permute(1, 0, 2).reshape(n, a*b)
        if j:
            _, r = torch.linalg.qr(chain[j].reshape(a, -1).T, mode="reduced")
            chain[j-1] = chain[j-1] @ r.T
    return centers


def _basis(matrix, start, levels):
    n = matrix.shape[0]
    q = matrix.new_full((n, 1), 1 / math.sqrt(n))
    block = start
    widths = []
    for _ in range(levels):
        if q.shape[1] == n:
            break
        threshold = 1.e-12 * torch.linalg.vector_norm(block)
        for _ in range(2):
            block = block - q @ (q.T @ block)
        u, s, _ = torch.linalg.svd(block, full_matrices=False)
        rank = min(n-q.shape[1], int((s > threshold).sum()))
        if not rank:
            break
        # Reorthogonalize the accepted directions against the previous
        # blocks, including the exactly known Neumann null direction.
        new = u[:, :rank]
        new, _ = torch.linalg.qr(new - q @ (q.T @ new), mode="reduced")
        q = torch.cat((q, new), dim=1)
        widths.append(rank)
        block = matrix @ new
    return q, widths


def _operator(factors):
    # The same two paths in the MPO and in the TT action accumulate the
    # Kronecker sum, now with a different projected matrix in each mode.
    mpo = []
    for j, h in enumerate(factors):
        ident = torch.eye(h.shape[0], dtype=h.dtype, device=h.device)
        if j == 0:
            w = torch.stack((h, ident), dim=-1).unsqueeze(0)
        elif j == len(factors)-1:
            w = torch.stack((ident, h), dim=0).unsqueeze(-1)
        else:
            w = h.new_zeros((2, *h.shape, 2))
            w[0, :, :, 0] = w[1, :, :, 1] = ident
            w[1, :, :, 0] = h
        mpo.append(w)

    def action(x):
        if x.shape != tuple(h.shape[0] for h in factors):
            raise ValueError("Unexpected projected TT shape")
        cores = []
        for j, (g, h) in enumerate(zip(x.cores, factors)):
            y = torch.einsum("ij,ajb->aib", h, g)
            if j == 0:
                result = torch.cat((y, g), dim=2)
            elif j == x.d-1:
                result = torch.cat((g, y), dim=0)
            else:
                top = torch.cat((g, torch.zeros_like(g)), dim=2)
                bottom = torch.cat((y, g), dim=2)
                result = torch.cat((top, bottom), dim=0)
            cores.append(result)
        return core.TTN(cores)

    return tuple(mpo), action


def product_space(p, levels=1):
    """Build U and the Galerkin problem using only b and the Neumann MPO."""
    b, mpo = p["b"], p["operator_cores"]
    if (not isinstance(levels, int) or levels < 1 or p["index"] != 1
            or b.d < 2 or len(mpo) != b.d or b.dtype != torch.float64):
        raise ValueError("Expected an index-one float64 Neumann problem")
    # Extract the physical factors from the archived rank-two sum.
    matrices = [w[0 if j == 0 else 1, :, :, 0] for j, w in enumerate(mpo)]
    starts = _centers(b)
    U, widths = zip(*[_basis(h, v, levels) for h, v in zip(matrices, starts)])
    U = list(U)
    dims = tuple(u.shape[1] for u in U)
    factors, constant, spectra = [], [], []
    for a, u, n in zip(matrices, U, dims):
        if n < 2:
            raise ValueError("A mode has only a constant starting direction")
        # First column is exactly the normalized constant in each mode.
        # Set its analytical zero row and column explicitly.
        h = a.new_zeros((n, n))
        part = u[:, 1:].T @ a @ u[:, 1:]
        h[1:, 1:] = 0.5 * (part + part.T)
        spectra.append(torch.linalg.eigvalsh(h[1:, 1:]))
        z = a.new_zeros((1, n, 1))
        z[0, 0, 0] = 1.
        constant.append(z)
        factors.append(h)
    gap = float(torch.stack([w[0] for w in spectra]).min())
    spectral_max = float(torch.stack([w[-1] for w in spectra]).sum())
    if not gap > 0:
        raise ArithmeticError("Projected operator has an unexpected kernel")
    z = core.TTN(constant)
    projected = _map([u.T for u in U], b)
    operators, action = _operator(factors)
    info = dict(levels=levels, original_dims=list(b.shape),
                reduced_dims=list(dims), block_widths=list(widths),
                start_ranks=[v[0] for v in widths], reduced_N=math.prod(dims),
                svd_rtol=1.e-12, constant_first=True)
    meta = dict(family="projected_neumann", d=b.d, N=math.prod(dims),
                index=1, shape=list(dims), dense_global_objects=False)
    reduced = dict(b=projected, shape=dims, action=action,
                   operator_cores=operators, index=1, constant=z,
                   null_basis=[z], metadata=meta, gap=gap,
                   operator_norm=spectral_max)
    return U, reduced, info
