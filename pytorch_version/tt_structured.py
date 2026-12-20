"""Conservative, opt-in structured TT sum followed by one relative round.

This is a local factorization optimization, not a new MGS projection policy.
The caller supplies the terms accumulated since its last rounding checkpoint.
No intermediate truncation is performed, and the final right-to-left SVD uses
the usual ``eps * ||sum|| / sqrt(d-1)`` tail budget.

One term first undergoes a complete left QR sweep. Its orthogonal columns can
then be reused in the block sum: two projection passes precede a narrower QR
of the remaining columns. A failed complement-orthogonality check, insufficient
complement dimension, or numerical rank deficiency switches to ordinary QR.
Severe overall cancellation or a failed factorization retries the untouched
inputs with the standard deterministic sum/round implementation.

The exact-arithmetic truncation bound is the ordinary TT-round bound; these
floating-point checks are safeguards, not a certified rounding-error bound.
The structured path may produce different singular bases/ranks near a cutoff.
It is opt-in until workload-specific timings justify its use. No global dense
tensor, Gram subtraction norm, Cholesky QR, or dimension-only skipped sweep is
used. Outputs are right-canonical (norm center 0), independent float64 TTs.
"""

from __future__ import annotations

import math
from collections.abc import MutableMapping

try:
    from . import tt_core as _core
except ImportError:
    import tt_core as _core

import torch

__all__ = ["ttn_structured_sum_round", "ttn_structured_sum_round_with_norm"]


class _UnsafeStructuredArithmetic(ArithmeticError):
    """Retry from original inputs, without hiding a failed reference retry."""


def _count(stats, key, increment=1):
    if stats is not None:
        key = key if key.startswith("structured_") else "structured_" + key
        stats[key] = int(stats.get(key, 0)) + increment


def _maximum(stats, key, value):
    if stats is not None:
        key = key if key.startswith("structured_") else "structured_" + key
        stats[key] = max(int(stats.get(key, 0)), int(value))


def _finite(tensor):
    if not bool(torch.isfinite(tensor).all().item()):
        raise _UnsafeStructuredArithmetic("Nonfinite structured workspace.")


def _reference(vectors, coefficients, eps):
    result = vectors[0].scaled(coefficients[0])
    for vector, coefficient in zip(vectors[1:], coefficients[1:]):
        result = _core.ttn_add_scaled(result, vector, coefficient)
    return _core.ttn_round_with_norm(result, eps)


def _full_qr(matrix, stats):
    _finite(matrix)
    _count(stats, "ordinary_local_qrs")
    _maximum(stats, "max_ordinary_qr_columns", matrix.shape[1])
    Q, R = torch.linalg.qr(matrix, mode="reduced")
    _finite(Q)
    _finite(R)
    return Q, R


def _block_qr(anchor, other, stats):
    """Reuse known orthonormal anchor columns, or signal a local full QR.

    Returned ``None`` means that subsequent modes must stop assuming the
    anchor transfer is an identity block. No nonzero singular values are
    discarded here. In particular, a rank-deficient complement is not treated
    as a numerical-rank truncation with an unaccounted tolerance.
    """
    rows, anchor_rank = anchor.shape
    other_rank = other.shape[1]
    _finite(anchor)
    _finite(other)
    _maximum(stats, "max_reference_qr_columns", anchor_rank + other_rank)
    if rows < anchor_rank or (rows > anchor_rank and other_rank > rows - anchor_rank):
        return None

    projection = anchor.T @ other
    residual = other - anchor @ projection
    # Reorthogonalize the complement before QR; do not assume perfect input
    # orthogonality merely because the cores came from a previous round.
    correction = anchor.T @ residual
    projection = projection + correction
    residual = residual - anchor @ correction
    _finite(projection)
    _finite(residual)
    tolerance = min(1e-10, 64.0 * torch.finfo(anchor.dtype).eps
                    * max(rows, anchor_rank, other_rank, 1))
    if rows == anchor_rank:
        # A complete orthogonal anchor spans this local space. The check is
        # on the actual projection residual, not only on matrix dimensions.
        residual_norm = _core._stable_norm(residual)
        other_norm = _core._stable_norm(other)
        if residual_norm > tolerance * other_norm:
            return None
        R = torch.cat((torch.eye(anchor_rank, device=anchor.device,
                                 dtype=anchor.dtype), projection), dim=1)
        _count(stats, "fully_spanned_modes")
        _count(stats, "reused_columns", anchor_rank)
        return anchor.clone(), R

    if _core._stable_norm(residual) <= math.sqrt(torch.finfo(anchor.dtype).eps) * _core._stable_norm(other):
        # Even when two-pass projection happens to produce an orthogonal
        # completion, a complement consisting mostly of subtraction noise
        # is not a worthwhile place to reuse the anchor representation.
        return None
    _count(stats, "complement_qrs")
    _maximum(stats, "max_complement_qr_columns", other_rank)
    Qc, Rc = torch.linalg.qr(residual, mode="reduced")
    _finite(Qc)
    _finite(Rc)
    diagonal = torch.diagonal(Rc).abs()
    if float(diagonal.amin().item()) <= math.sqrt(torch.finfo(anchor.dtype).eps) * float(Rc.abs().amax().item()):
        return None
    # A deficient projected block can give arbitrary Householder completion
    # columns overlapping the anchor. Such columns cannot be concatenated as
    # an orthogonal basis; recover with ordinary QR instead of dropping them.
    cross = anchor.T @ Qc
    if _core._stable_norm(cross) > tolerance:
        return None
    Q = torch.cat((anchor, Qc), dim=1)
    R = anchor.new_zeros((Q.shape[1], anchor_rank + other_rank))
    R[:anchor_rank, :anchor_rank] = torch.eye(
        anchor_rank, device=anchor.device, dtype=anchor.dtype)
    R[:anchor_rank, anchor_rank:] = projection
    R[anchor_rank:, anchor_rank:] = Rc
    _count(stats, "reused_columns", anchor_rank)
    return Q, R


def _right_truncate(cores, shape, eps):
    """Standard right SVD of already left-orthogonal, owned finite cores."""
    result, norm = _core._ttn_truncate_left_canonical_owned(
        cores, shape, eps, device=cores[0].device)
    for core in result.cores:
        _finite(core)
    if not math.isfinite(norm):
        raise _UnsafeStructuredArithmetic("Nonfinite structured output norm.")
    return result, norm


def _structured(vectors, coefficients, eps, stats):
    # A complete sweep is necessary: input right-orthogonality has its norm
    # center at core zero and is not left-orthogonality. Reusing it directly
    # here would invalidate the truncation error budget.
    anchor = _core._ttn_left_qr([g.clone() for g in vectors[0].cores])
    for core in anchor:
        _finite(core)
    terms = [anchor] + [vector.cores for vector in vectors[1:]]
    cores = []
    transfers = None
    structured = True
    left_rank = 1
    for mode in range(vectors[0].d - 1):
        blocks = []
        for index, term in enumerate(terms):
            block = term[mode] if transfers is None else torch.tensordot(
                transfers[index], term[mode], dims=([1], [0]))
            _finite(block)
            blocks.append(block.reshape(left_rank * block.shape[1], block.shape[2]))
        first, other = blocks[0], torch.cat(blocks[1:], dim=1)
        result = _block_qr(first, other, stats) if structured else None
        if result is None:
            if structured:
                _count(stats, "local_fallbacks")
            structured = False
            Q, R = _full_qr(torch.cat(blocks, dim=1), stats)
        else:
            Q, R = result
        cores.append(Q.reshape(left_rank, vectors[0].shape[mode], Q.shape[1]))
        widths = [block.shape[1] for block in blocks]
        transfers = list(R.split(widths, dim=1))
        left_rank = Q.shape[1]

    # Because the common prefix is left-orthogonal, each final contribution
    # has its whole tensor norm in this local center. This both avoids a
    # cancellation-prone Gram norm and makes the cancellation test cheap.
    contributions = []
    contribution_norms = []
    for term, coefficient, transfer in zip(terms, coefficients, transfers):
        contribution = torch.tensordot(transfer, term[-1], dims=([1], [0]))
        contribution = contribution * coefficient
        _finite(contribution)
        contributions.append(contribution)
        contribution_norms.append(_core._stable_norm(contribution))
    center = contributions[0]
    for contribution in contributions[1:]:
        center = center + contribution
    _finite(center)
    total_norm = _core._stable_norm(center)
    scale = math.fsum(contribution_norms)
    if not math.isfinite(total_norm) or not math.isfinite(scale):
        raise _UnsafeStructuredArithmetic("Nonfinite structured center norm.")
    # This is intentionally conservative. It detects loss of significant
    # digits relative to the terms, not closeness to the solver tolerance.
    if total_norm <= math.sqrt(torch.finfo(center.dtype).eps) * scale:
        _count(stats, "cancellation_fallbacks")
        raise _UnsafeStructuredArithmetic("Severe cancellation in TT sum.")
    cores.append(center)
    return _right_truncate(cores, vectors[0].shape, eps)


def ttn_structured_sum_round_with_norm(vectors, coefficients, eps=1e-12, *,
                                     strategy="reference", stats=None):
    """Return ``(rounded_sum, norm)``; ``structured`` is explicitly opt-in.

    Norm comes from the right-canonical output's center, not its input. The
    ``reference`` default uses exact block addition and the original full
    QR/SVD round. An optional mutable ``stats`` receives counts and maximum
    local QR widths only, never unbounded tensor snapshots. Invalid input is
    rejected before fallback; an error in the fallback itself propagates.
    """
    vectors, coefficients = list(vectors), list(coefficients)
    eps = _core._validate_eps(eps)
    if strategy not in ("reference", "structured"):
        raise ValueError("strategy must be 'reference' or 'structured'.")
    if not vectors or len(vectors) != len(coefficients):
        raise ValueError("A nonempty, matching list of TT terms and coefficients is required.")
    if stats is not None and not isinstance(stats, MutableMapping):
        raise TypeError("stats must be a mutable mapping or None.")
    coefficients = [float(c) for c in coefficients]
    if any(not math.isfinite(c) for c in coefficients):
        raise FloatingPointError("TT sum coefficients must be finite.")
    for vector in vectors:
        _core._validate_cores(vector.cores)
        _core._check_pair(vectors[0], vector, "structured sum")
        if any(not bool(torch.isfinite(g).all().item()) for g in vector.cores):
            raise FloatingPointError("TT sum cores must be finite, including zero-weight terms.")
    if strategy == "reference" or len(vectors) == 1 or vectors[0].d == 1:
        _count(stats, "reference_calls")
        return _reference(vectors, coefficients, eps)
    _count(stats, "structured_attempts")
    try:
        result = _structured(vectors, coefficients, eps, stats)
    except (_UnsafeStructuredArithmetic, torch.linalg.LinAlgError, OverflowError):
        _count(stats, "global_fallbacks")
    else:
        _count(stats, "structured_successes")
        return result
    # Outside the try: a failure in the reference retry must propagate, not
    # get caught and retried a second time or converted into a false success.
    return _reference(vectors, coefficients, eps)


def ttn_structured_sum_round(vectors, coefficients, eps=1e-12, *,
                            strategy="reference", stats=None):
    """TT-only wrapper for :func:`ttn_structured_sum_round_with_norm`."""
    result, _ = ttn_structured_sum_round_with_norm(
        vectors, coefficients, eps, strategy=strategy, stats=stats)
    return result
