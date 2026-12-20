"""Opt-in candidate TT summation with a shared absolute truncation budget.

The existing full-QR combination in :mod:`tt_core` remains the baseline.  This
module changes where nonzero truncations occur, and therefore can change a
Krylov iteration's trajectory.  It does not certify solver convergence.

Certificates concern the sum of SVD truncation bounds in the exact-arithmetic
rounding model.  Floating-point addition, QR, SVD, and norm errors are *not*
rigorously enclosed.  Small numerical margins prevent spending a budget right
at a floating-point comparison boundary; they are not an arithmetic-error
proof.  No dense physical tensor is formed, no input is modified, and no
fixed-rank cap or dimension-only QR shortcut is used.
"""

from __future__ import annotations

import math
import operator

import torch

try:
    from . import tt_core as _core
except ImportError:
    import tt_core as _core


TT_CANDIDATE_VERSION = 2

__all__ = ["TT_CANDIDATE_VERSION", "ttn_combine_budgeted"]

_ESTIMATE_MARGIN = 0.90
_TAIL_MARGIN = 0.99
_BOUND_INFLATION = 1.0 + 64.0 * torch.finfo(torch.float64).eps


def _rank(x):
    return max(x.ranks, default=1)


def _upward(value):
    """Inflate a positive computed bound, without giving exact zero a floor."""
    return math.nextafter(value * _BOUND_INFLATION, math.inf) if value else 0.0


def _round_absolute(x, absolute_budget):
    return _round_absolute_impl(x, absolute_budget, copy=True)


def _round_absolute_owned(x, absolute_budget):
    """Consume a newly allocated private sum; never pass borrowed input cores."""
    return _round_absolute_impl(x, absolute_budget, copy=False)


def _round_absolute_impl(x, absolute_budget, *, copy):
    """Full left QR/right SVD; return ``(TT, tail_bound, output_norm)``.

    Discarded tails from this *single* orthogonal sweep combine in quadrature.
    Across distinct round calls their bounds must instead be added.  The
    output norm is obtained from its orthogonality-center core, without an
    extra sweep.  ``absolute_budget=0`` discards exact zero singular values
    only, matching ``ttn_round``'s zero-tolerance rank convention.
    """
    absolute_budget = float(absolute_budget)
    if not math.isfinite(absolute_budget) or absolute_budget < 0.0:
        raise ValueError("The absolute TT truncation budget must be finite and nonnegative.")
    cores = _core._ttn_copy_cores64(x) if copy else list(x.cores)
    if any(not bool(torch.isfinite(core).all().item()) for core in cores):
        raise FloatingPointError("Candidate TT cores must be finite.")
    cores = _core._ttn_left_qr(cores)
    input_norm = _core._stable_norm(cores[-1])
    if not math.isfinite(input_norm):
        raise FloatingPointError("Candidate TT orthogonalization overflowed.")
    if input_norm == 0.0:
        return _core._ttn_zero(x.shape, device=x.device), 0.0, 0.0
    if x.d == 1:
        return _core.TTN(cores), 0.0, input_norm

    threshold = absolute_budget * _TAIL_MARGIN / math.sqrt(x.d - 1)
    discarded_bounds = []
    for k in range(x.d - 1, 0, -1):
        left_rank, mode_size, right_rank = cores[k].shape
        matrix = cores[k].reshape(left_rank, mode_size * right_rank)
        U, singular_values, Vh = torch.linalg.svd(matrix, full_matrices=False)
        if not bool(torch.isfinite(singular_values).all().item()):
            raise FloatingPointError("Candidate TT SVD returned nonfinite singular values.")
        new_rank = _core._ttn_tail_rank(singular_values, threshold)
        tail = singular_values[new_rank:]
        tail_bound = _core._stable_norm(tail) if tail.numel() else 0.0
        if not math.isfinite(tail_bound):
            raise FloatingPointError("Candidate TT discarded-tail bound is nonfinite.")
        discarded_bounds.append(tail_bound)
        cores[k] = Vh[:new_rank, :].reshape(new_rank, mode_size, right_rank).clone()
        transfer = U[:, :new_rank] * singular_values[:new_rank][None, :]
        cores[k - 1] = torch.tensordot(cores[k - 1], transfer, dims=([2], [0]))

    bound = _upward(math.hypot(*discarded_bounds))
    output_norm = _core._stable_norm(cores[0])
    if not math.isfinite(bound) or not math.isfinite(output_norm):
        raise FloatingPointError("Candidate TT rounding produced a nonfinite norm or bound.")
    if any(not bool(torch.isfinite(core).all().item()) for core in cores):
        raise FloatingPointError("Candidate TT rounding produced nonfinite cores.")
    return _core.TTN(cores), bound, output_norm


def _validate_options(budget_fraction, max_attempts):
    if isinstance(budget_fraction, bool):
        raise ValueError("budget_fraction must be a real number strictly between 0 and 1.")
    try:
        budget_fraction = float(budget_fraction)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("budget_fraction must be a real number strictly between 0 and 1.") from exc
    if not math.isfinite(budget_fraction) or not 0.0 < budget_fraction < 1.0:
        raise ValueError("budget_fraction must be a real number strictly between 0 and 1.")
    if (isinstance(max_attempts, bool)
            or str(getattr(max_attempts, "dtype", "")) in ("bool", "torch.bool")):
        raise ValueError("max_attempts must be a positive integer.")
    try:
        max_attempts = operator.index(max_attempts)
    except TypeError as exc:
        raise ValueError("max_attempts must be a positive integer.") from exc
    if max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer.")
    return budget_fraction, max_attempts


def ttn_combine_budgeted(vectors, coeffs, eps, *, budget_fraction=0.1,
                         max_attempts=3, return_info=False, fast=False,
                         norm_cache=None, compression='deterministic',
                         randomized_seed=0, randomized_rank_start=32, monitor=None):
    """Combine candidates with intermediate truncation and a final certificate.

    ``eps`` is the relative *total* candidate-combination tolerance and must
    satisfy ``0 <= eps < 1``.  ``None`` is rejected: exact combinations should
    continue using ``ttn_combine(..., eps=None, strategy='qr')``.  Zero tolerance
    uses that existing full-QR path plus ``ttn_round(..., 0)`` unchanged.

    For positive tolerance, start with a guarded estimate based on the largest
    weighted input norm (each distinct input norm is computed once per call).
    This estimate is deliberately not treated as a lower bound on the norm of
    a possibly cancelling sum.  ``budget_fraction`` of the estimated absolute
    budget is shared equally among intermediate sums.  The final round gets
    the remaining budget after *actual discarded-tail bounds* are charged.

    Let ``E`` be the sum of all round bounds and ``z`` the returned candidate.
    Accept only if ``(1 + eps) * E <= eps * ||z||``.  In exact arithmetic this
    implies ``E <= eps * ||sum(coeffs[i] * vectors[i])||`` by the reverse
    triangle inequality.  Strong cancellation triggers a smaller-budget retry
    (at most ``max_attempts`` attempts); failed certification or unsafe norm
    arithmetic falls back to the original full-QR/final-relative-round path.

    With ``return_info=True``, return ``(candidate, info)``.  A fallback has
    ``truncation_error_bound=None`` and ``truncation_certified=False`` because
    its baseline round has not been measured by this bookkeeping.  All
    certificates are truncation-only, exclude floating-point arithmetic and
    the caller's subsequent projection, and do not establish convergence.
    ``peak_rank`` records the largest observed TT core connection including
    this module's unrounded sums and, on fallback, the baseline's returned
    combination (its internal QR workspaces are not instrumented).
    ``round_count`` counts this module's absolute SVD rounds
    and, if used, the one baseline final round, including unsuccessful retries.
    """
    if not isinstance(fast, bool):
        raise ValueError("fast must be a bool.")
    if compression not in ('deterministic', 'randomized'):
        raise ValueError('compression must be deterministic or randomized.')
    if compression == 'randomized':
        if monitor is not None:
            raise ValueError('Resource-monitored candidates require deterministic compression.')
        try:
            from .tt_randomized import ttn_combine_randomized
        except ImportError:
            from tt_randomized import ttn_combine_randomized
        return ttn_combine_randomized(
            vectors, coeffs, eps, budget_fraction=budget_fraction,
            fast=fast, norm_cache=norm_cache, return_info=return_info,
            seed=randomized_seed, rank_start=randomized_rank_start)
    if eps is None:
        raise ValueError("Budgeted candidate combination needs an explicit eps; use the original API for exact sums.")
    eps = _core._validate_eps(eps)
    budget_fraction, max_attempts = _validate_options(budget_fraction, max_attempts)
    vectors, coeffs = list(vectors), list(coeffs)
    if not vectors or len(vectors) != len(coeffs):
        raise ValueError("Candidate combination needs nonempty equally sized vectors and coefficients.")
    for vector in vectors:
        _core._validate_cores(vector.cores)
        _core._check_pair(vectors[0], vector, "candidate combination")
    coeffs = [float(coefficient) for coefficient in coeffs]
    if any(not math.isfinite(coefficient) for coefficient in coeffs):
        raise FloatingPointError("Candidate combination coefficients must be finite.")
    active = [(vector, coefficient) for vector, coefficient in zip(vectors, coeffs)
              if coefficient != 0.0]
    for vector, _ in active:
        if any(not bool(torch.isfinite(core).all().item()) for core in vector.cores):
            raise FloatingPointError("Candidate TT cores must be finite.")
    info = {
        "strategy": "budgeted", "fallback": False, "attempts": 0,
        "truncation_error_bound": None, "truncation_certified": False,
        "round_count": 0, "peak_rank": max((_rank(v) for v, _ in active), default=1),
        "budget_fraction": budget_fraction, "candidate_norm": None,
        "fallback_reason": None,
    }

    def finish(result):
        return (result, info) if return_info else result

    def fallback(reason):
        if monitor is not None:
            monitor([v for v, _ in active], None, 'candidate QR fallback upper estimate')
        unrounded = _core.ttn_combine(vectors, coeffs, eps=None, strategy="qr")
        info["peak_rank"] = max(info["peak_rank"], _rank(unrounded))
        if fast:
            result, norm = _core.ttn_round_with_norm(unrounded, eps)
        else:
            result = _core.ttn_round(unrounded, eps)
            norm = _core.ttn_norm(result)
        info["round_count"] += 1
        info.update(fallback=True, truncation_error_bound=None,
                    truncation_certified=False, fallback_reason=reason,
                    candidate_norm=norm if math.isfinite(norm) else None)
        return finish(result)

    if eps == 0.0:
        return fallback("zero_tolerance")
    if not active:
        info.update(truncation_error_bound=0.0, truncation_certified=True, candidate_norm=0.0)
        return finish(_core._ttn_zero(vectors[0].shape, device=vectors[0].device))

    call_norms = {}
    weighted_norms = []
    for vector, coefficient in active:
        key = id(vector)
        if key not in call_norms:
            call_norms[key] = (norm_cache.get(vector) if fast and norm_cache is not None
                               else _core.ttn_norm(vector))
        weighted_norm = abs(coefficient) * call_norms[key]
        if not math.isfinite(weighted_norm):
            return fallback("nonfinite_term_norm")
        weighted_norms.append(weighted_norm)
    scale = max(weighted_norms)
    if scale == 0.0:
        # A zero/underflowed norm estimate is not evidence that arbitrary
        # finite, badly scaled input cores represent an exact zero sum.
        return fallback("zero_or_underflowed_scale")

    # Multiplying by eps before other factors avoids overflowing a finite
    # scale near the top of float64's representable range.
    total_budget = (eps * scale) * (_ESTIMATE_MARGIN / (1.0 + eps))
    if not math.isfinite(total_budget) or total_budget <= 0.0:
        return fallback("unsafe_absolute_budget")

    round_absolute = _round_absolute_owned if fast else _round_absolute
    last_reason = "truncation_certificate_failed"
    for attempt in range(1, max_attempts + 1):
        info["attempts"] = attempt
        intermediate_budget = (total_budget * budget_fraction) / max(1, len(active) - 1)
        accumulated_bounds = []
        result = None
        try:
            for vector, coefficient in active:
                if result is None:
                    result = vector.scaled(coefficient)
                    continue
                if monitor is not None:
                    monitor([result, vector], None, 'candidate local addition/round')
                result = (_core.ttn_add_scaled(result, vector, coefficient) if fast
                          else _core.ttn_add(result, vector.scaled(coefficient)))
                info["peak_rank"] = max(info["peak_rank"], _rank(result))
                info["round_count"] += 1
                result, error_bound, _ = round_absolute(result, intermediate_budget)
                accumulated_bounds.append(error_bound)
            used = _upward(math.fsum(accumulated_bounds))
            remaining = max(0.0, total_budget - used)
            info["round_count"] += 1
            if monitor is not None:
                monitor([result], None, 'candidate final round')
            result, final_bound, output_norm = round_absolute(result, remaining)
            accumulated_bounds.append(final_bound)
            error_bound = _upward(math.fsum(accumulated_bounds))
        except (FloatingPointError, torch.linalg.LinAlgError):
            return fallback("unsafe_rounding_arithmetic")

        # Division first avoids overflowing (1 + eps) * E.  This is the same
        # relative truncation condition, with a further small inward margin.
        allowed_bound = (eps * output_norm) / (1.0 + eps)
        if (math.isfinite(error_bound) and math.isfinite(output_norm)
                and error_bound <= allowed_bound * _TAIL_MARGIN):
            info.update(truncation_error_bound=error_bound,
                        truncation_certified=True, candidate_norm=output_norm)
            return finish(result)

        # ||exact sum|| >= ||rounded candidate|| - E in the truncation model.
        # Use that lower estimate for a retry; if cancellation makes it vanish,
        # fall back rather than claiming a relative error certificate near zero.
        lower_scale = max(0.0, output_norm - error_bound)
        proposed = (eps * lower_scale) * (_ESTIMATE_MARGIN / (1.0 + eps))
        total_budget = min(total_budget * 0.25, proposed)
        if not math.isfinite(total_budget) or total_budget <= 0.0:
            last_reason = "cancellation_or_unsafe_retry_budget"
            break

    return fallback(last_reason)
