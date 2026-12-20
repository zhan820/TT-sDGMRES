"""Unrestarted TT-sDGMRES with directly sketched operator images."""

import math
from numbers import Integral

import torch

from ._round import Rounder
from ._select import Selector
from ._sketch import make_sketch
from ._tt import matvec, norm, power_action, prepare, subtract, vector_norm, zero_like


def _integer(name, value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


@torch.no_grad()
def tt_sdgmres(A, b, tol=1e-8, *, index=1, maxiter=300, sketch="btts",
               rows=480, block_rank=None, rank_cap=200, round_tol=None,
               check_every=10, candidate_size=16, select=4, seed=0):
    """Approximate the Drazin-inverse solution with zero initial guess.

    A and b are sequences of real MPO cores (left, out, in, right) and
    TT cores (left, mode, right), respectively. Use NumPy or PyTorch on
    one device. A small dense (matrix, vector) pair uses one mode.

    Set index to the known Drazin index of A (default 1, nonsingular 0).
    Each iteration solves a least-squares problem with columns S A^(index+1) v.
    Convergence requires the sketched and true relative transformed residuals
    to be <= tol. This tests the transformed equation, not nullspace error.

    Returns (x, info). For TT input x is a tuple of vector cores. For dense
    input x is a flat array. Output follows b's backend in float64.
    info["residual"] is the true relative transformed residual of the
    returned x. Inspect info["converged"] and info["status"] before use.
    """
    index = _integer("index", index, 0)
    maxiter = _integer("maxiter", maxiter)
    rows = _integer("rows", rows)
    rank_cap = _integer("rank_cap", rank_cap)
    check_every = _integer("check_every", check_every)
    candidate_size = _integer("candidate_size", candidate_size, 0)
    select = _integer("select", select)
    seed = _integer("seed", seed, 0)
    if seed > 2**64 - 1 - 1000003:
        raise ValueError("seed is too large for the independent random streams.")
    if candidate_size == 1:
        raise ValueError("Use candidate_size=0 (all directions) or at least 2.")
    if sketch not in ("btts", "krp"):
        raise ValueError("sketch must be 'btts' or 'krp'.")
    tol = float(tol)
    round_tol = min(1e-8, tol) if round_tol is None else float(round_tol)
    if not 0 < tol < 1 or not 0 < round_tol < 1:
        raise ValueError("tol and round_tol must lie strictly between 0 and 1.")

    A, b, restore = prepare(A, b)
    shape = tuple(c.shape[1] for c in b)
    device = b[0].device
    if block_rank is None:
        # A full orthogonal block cannot have more rows than the ambient space.
        block_rank = max(r for r in range(1, min(8, math.prod(shape)) + 1)
                         if rows % r == 0)
    block_rank = _integer("block_rank", block_rank)
    if sketch == "btts" and (block_rank > math.prod(shape) or rows % block_rank):
        raise ValueError("BTTS block_rank must divide rows and not exceed the dimension.")

    local = Rounder(rank_cap, seed)
    final = Rounder(rank_cap, seed + 1000003)
    g = power_action(A, b, index)
    denominator = norm(g)
    initial = 1.0 if denominator else 0.0
    history = [dict(step=0, residual=initial, sketch_residual=initial)]
    info = dict(index=index, sketch=sketch, rows=rows, seed=seed,
                block_rank=block_rank if sketch == "btts" else 1,
                history=history, selected=[], basis_rounding=local.stats,
                solution_rounding=final.stats)

    def finish(x, status):
        info.update(status=status, converged=status == "converged",
                    iterations=history[-1]["step"], residual=history[-1]["residual"],
                    sketch_residual=history[-1]["sketch_residual"])
        return restore(x), info

    if denominator == 0:
        # A^index b = 0 implies that the Drazin-inverse solution is zero.
        return finish(zero_like(b), "converged")

    S = make_sketch(shape, sketch, rows, block_rank, seed + 31, device)
    auxiliary = make_sketch(shape, sketch, rows, block_rank, seed + 59, device)
    orth = Selector(auxiliary, candidate_size, select, seed + 1100)
    info["selected"] = orth.selected
    basis = [orth.initialize(g)]
    sg = S(g).cpu()
    sgn = vector_norm(sg)
    if not sgn:
        raise FloatingPointError("The main sketch annihilates the transformed RHS.")

    def check(k, y, estimated):
        # Measure the stored, rounded x without truncating any residual.
        x = final.sum_round(basis, y.tolist(), round_tol)
        r = subtract(b, matvec(A, x))
        actual = norm(power_action(A, r, index)) / denominator
        if not math.isfinite(actual):
            raise FloatingPointError("Nonfinite transformed residual.")
        history.append(dict(step=k, residual=actual, sketch_residual=estimated))
        return x, max(estimated, actual) <= tol

    columns = []
    for k in range(1, maxiter + 1):
        v = basis[-1]
        if len(shape) == 1:
            column = S(power_action(A, v, index + 1))
        else:
            column = S.apply_chain((A,) * (index + 1), v)
        columns.append(column.cpu())
        W = torch.stack(columns, dim=1)
        if not bool(torch.isfinite(columns[-1]).all()):
            raise FloatingPointError("Nonfinite operator sketch.")
        # GELSD on the small CPU matrix also handles rank deficiency.
        y = torch.linalg.lstsq(W, sg, rcond=torch.finfo(W.dtype).eps, driver="gelsd").solution
        estimated = vector_norm(sg - W @ y) / sgn
        if not math.isfinite(estimated):
            raise FloatingPointError("Nonfinite sketched residual.")

        checked = k % check_every == 0 or estimated <= tol or k == maxiter
        if checked:
            x, done = check(k, y, estimated)
            if done or k == maxiter:
                return finish(x, "converged" if done else "iteration_limit")

        nxt = orth.extend(matvec(A, v), basis, local, round_tol)
        if nxt is None:
            # A failed extension still leaves the current LS candidate valid.
            if not checked:
                x, done = check(k, y, estimated)
            return finish(x, "converged" if done else "basis_breakdown")
        basis.append(nxt)
