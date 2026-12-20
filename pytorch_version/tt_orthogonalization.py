"""Sequential TT modified Gram--Schmidt with bounded delayed rounding.

``round_every=1`` is the reference policy: compute one inner product against
the current residual, subtract that basis component, and round immediately.
Larger groups keep the same sequential MGS ordering, but postpone truncation
for at most ``round_every`` updates. This changes the truncation perturbations;
it is an explicitly different rounding policy, not a bitwise equivalent MGS.

Intermediate TT sums stay bounded by both group length and a per-bond rank
guard. No full tensor is reconstructed, no dense basis is cached, and no
claim is made that inexact MGS produces exactly orthogonal residuals. Solver
convergence must still be certified with its independent true residual check.
"""

from __future__ import annotations

import math
import operator
from collections.abc import MutableMapping

try:
    from . import tt_core as _core
    from .tt_core import TTN, ttn_add, ttn_inner, ttn_round
except ImportError:
    import tt_core as _core
    from tt_core import TTN, ttn_add, ttn_inner, ttn_round


__all__ = ["ttn_mgs"]


def _options(eps, round_every, rank_growth_limit):
    eps = float(eps)
    if not math.isfinite(eps) or not 0.0 <= eps < 1.0:
        raise ValueError("MGS rounding tolerance must satisfy 0 <= eps < 1.")
    if isinstance(round_every, bool):
        raise ValueError("round_every must be a positive integer.")
    try:
        round_every = operator.index(round_every)
    except TypeError as error:
        raise ValueError("round_every must be a positive integer.") from error
    if round_every < 1:
        raise ValueError("round_every must be a positive integer.")
    if isinstance(rank_growth_limit, bool):
        raise ValueError("rank_growth_limit must be finite and at least 2.")
    rank_growth_limit = float(rank_growth_limit)
    if not math.isfinite(rank_growth_limit) or rank_growth_limit < 2.0:
        raise ValueError("rank_growth_limit must be finite and at least 2.")
    return eps, round_every, rank_growth_limit


def ttn_mgs(w: TTN, basis, eps, *, round_every=2, rank_growth_limit=3.0,
            stats=None, fast=False, return_norm=False, compression='standard', monitor=None):
    """Return ``(h, residual)`` for one sequential TT MGS sweep.

    Each ``h[i]`` is a Python float computed from the *updated* residual at
    that step. It is never computed from an unchanged original ``w``. Within
    a group the updates use exact block-core TT addition; the truncation
    tolerance ``eps`` is applied at checkpoints, including the final update.

    Before adding the next basis tensor, the proposed rank of bond ``k`` is
    compared with ``rank_growth_limit * max(group_start_rank[k], v.rank[k])``.
    If that bound would be exceeded, pending updates are rounded *before*
    computing the next inner product. The new group starts at the rounded
    residual. A factor of at least two permits one exact two-tensor addition.
    This bounds temporary rank growth relative to the group operands, not the
    ranks of the whole solve; no hard global rank cap is imposed.

    Inputs are never modified. An empty basis returns an independent copy of
    ``w`` and no coefficients. Otherwise the returned residual has undergone
    the final checkpoint even when the group is shorter than ``round_every``.

    Optional ``stats`` is a mutable mapping. Counts (``updates``, ``rounds``,
    ``guard_rounds``, ``scheduled_rounds``, ``final_rounds``) accumulate across
    calls. ``peak_rank`` and ``max_pending`` retain their maximum across calls.
    All rank and count instrumentation uses only core shapes.
    """
    if not isinstance(fast, bool) or not isinstance(return_norm, bool):
        raise ValueError('fast and return_norm must be bools.')
    if compression not in ('standard', 'structured'):
        raise ValueError('compression must be standard or structured.')
    eps, round_every, rank_growth_limit = _options(
        eps, round_every, rank_growth_limit)
    vectors = list(basis)
    for vector in vectors:
        if vector.shape != w.shape:
            raise ValueError("MGS basis and residual must have the same shape.")
        if vector.device != w.device or vector.dtype != w.dtype:
            raise ValueError("MGS basis and residual must share device and dtype.")
    if stats is not None and not isinstance(stats, MutableMapping):
        raise TypeError("stats must be a mutable mapping or None.")

    def count(name):
        if stats is not None:
            stats[name] = int(stats.get(name, 0)) + 1

    def peak(name, value):
        if stats is not None:
            stats[name] = max(int(stats.get(name, 0)), int(value))

    # No initial clone is needed: core addition and rounding allocate their own
    # storage, and inner products only read input tensors.
    residual = w
    group_start_ranks = residual.ranks
    pending = 0
    coefficients = []
    residual_norm = None
    group_start_tensor = residual if compression == 'structured' else None
    group_vectors, group_coefficients = [], []
    peak("peak_rank", max(residual.ranks, default=1))

    def checkpoint(reason):
        nonlocal residual, group_start_ranks, pending, residual_norm, group_start_tensor
        if compression == 'structured':
            try:
                from .tt_structured import ttn_structured_sum_round_with_norm
            except ImportError:
                from tt_structured import ttn_structured_sum_round_with_norm
            residual, residual_norm = ttn_structured_sum_round_with_norm(
                [group_start_tensor] + group_vectors,
                [1.0] + group_coefficients, eps,
                strategy='structured', stats=stats)
            group_start_tensor = residual
            group_vectors.clear()
            group_coefficients.clear()
        elif fast:
            # Every nonempty group has just allocated a private exact sum.
            residual, residual_norm = _core._ttn_round_owned(
                list(residual.cores), residual.shape, eps, device=residual.device)
        else:
            residual = ttn_round(residual, eps)
            residual_norm = None
        group_start_ranks = residual.ranks
        pending = 0
        count("rounds")
        count(reason + "_rounds")
        peak("peak_rank", max(residual.ranks, default=1))

    for vector in vectors:
        # Check before calculating h: a rounding checkpoint changes the
        # residual, so a coefficient obtained before it would be stale.
        exceeds_guard = pending > 0 and any(
            current + incoming > rank_growth_limit * max(anchor, incoming)
            for current, incoming, anchor in zip(
                residual.ranks, vector.ranks, group_start_ranks)
        )
        if exceeds_guard:
            checkpoint("guard")

        coefficient = float(ttn_inner(vector, residual))
        if not math.isfinite(coefficient):
            raise FloatingPointError("MGS projection coefficient is nonfinite.")
        coefficients.append(coefficient)
        # Preserve the reference operation order even for zero coefficients:
        # exact scalar multiplication, block addition, then checkpoint round.
        if monitor is not None:
            monitor([residual, vector], None, 'MGS local addition/round')
        residual = (_core.ttn_add_scaled(residual, vector, -coefficient) if fast
                    else ttn_add(residual, vector.scaled(-coefficient)))
        if compression == 'structured':
            group_vectors.append(vector)
            group_coefficients.append(-coefficient)
        pending += 1
        count("updates")
        peak("peak_rank", max(residual.ranks, default=1))
        peak("max_pending", pending)
        if pending == round_every:
            checkpoint("scheduled")

    if pending:
        checkpoint("final")
    if not vectors:
        residual = w.copy()
    if return_norm:
        if residual_norm is None:
            residual_norm = (_core._stable_norm(residual.cores[0])
                             if vectors else _core.ttn_norm(residual))
        return coefficients, residual, residual_norm
    return coefficients, residual
