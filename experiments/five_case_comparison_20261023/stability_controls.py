"""Small-matrix stability controls and measured operator-cache decisions.

These helpers do not modify TT vectors, operators, or the solver's random
streams. IncrementalSketchQR appends a sketch column with two-pass MGS. Its
small factor may be rectangular after numerical dependence is detected; no
artificial orthogonal column is created to make a triangular solve possible.
"""
from __future__ import annotations

import math
import operator
import time

import numpy as np
import scipy.linalg as la


def _nonnegative_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a nonnegative integer")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a nonnegative integer") from exc
    if result < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(result)


def _nonnegative_finite(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite and nonnegative")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite and nonnegative") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _readonly(array):
    result = array.view()
    result.flags.writeable = False
    return result


class IncrementalSketchQR:
    """Maintain Z ~= Q T as sketch columns arrive, using two-pass MGS.

    Parameters
    ----------
    rows : int or None
        Sketch size, optionally inferred from the first column.
    rank_tolerance : float or None
        Relative numerical-rank threshold. The default at column k is
        max(rows, k) * float64 epsilon. A new residual at or below this
        threshold times the largest input-column norm is discarded and logged.

    Notes
    -----
    For full column rank, T is square upper triangular and can be used in
    whitening. When a column is dependent, Q keeps only the independent
    directions, T has shape (qr_rank, columns), condition is infinity, and
    full_column_rank is false. T's small SVD is still evaluated after every
    append, with its time recorded separately. Thus new-column orthogonalizing
    work is O(rows * qr_rank), while rank/condition estimation costs a small
    O(columns**3) SVD. A discarded component contributes to the explicitly
    reported reconstruction defect; the representation is not declared exact.
    """

    def __init__(self, rows=None, rank_tolerance=None):
        if rows is not None:
            rows = _nonnegative_integer(rows, "rows")
            if rows == 0:
                raise ValueError("rows must be positive")
        if rank_tolerance is not None:
            rank_tolerance = _nonnegative_finite(rank_tolerance, "rank_tolerance")
            if rank_tolerance >= 1:
                raise ValueError("rank_tolerance must be smaller than one")
        self.rows = rows
        self.rank_tolerance = rank_tolerance
        self._Q = np.empty((0 if rows is None else rows, 0), dtype=np.float64)
        self._T = np.empty((0, 0), dtype=np.float64)
        self._column_scale = 0.
        self._discarded_frobenius = 0.
        self.last_info = {}
        self.stats = dict(append_calls=0, accepted_columns=0, rejected_columns=0,
                          mgs_seconds=0., svd_seconds=0., total_seconds=0.,
                          condition_evaluations=0, mgs_inner_products=0)

    @property
    def Q(self):
        return _readonly(self._Q)

    @property
    def T(self):
        return _readonly(self._T)

    @property
    def triangular(self):
        """Read-only upper triangular/trapezoidal factor corresponding to Z."""
        return self.T

    @property
    def columns(self):
        return self._T.shape[1]

    def append(self, z):
        """Append one finite real column; return factors and rank diagnostics.

        Rejected near-dependent columns are still represented by their
        projection coefficients in T, without padding Q with invented vectors.
        Invalid input leaves the previous factorization unchanged.
        """
        start = time.perf_counter()
        raw = np.asarray(z)
        if np.iscomplexobj(raw):
            raise ValueError("Sketch columns must be real")
        if raw.ndim != 1 or raw.size == 0:
            raise ValueError("A sketch column must be a nonempty one-dimensional array")
        column = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(column)):
            raise ValueError("Sketch columns must be finite")
        rows = column.size if self.rows is None else self.rows
        if column.size != rows:
            raise ValueError(f"Sketch column has length {column.size}; expected {rows}")
        old_Q = self._Q if self.rows is not None else np.empty((rows, 0), dtype=np.float64)
        old_rank, old_columns = self._T.shape
        k = old_columns + 1
        relative_cutoff = (max(rows, k) * np.finfo(float).eps
                           if self.rank_tolerance is None else self.rank_tolerance)
        begin_mgs = time.perf_counter()
        residual = column.copy()
        coefficients = np.zeros(old_rank, dtype=np.float64)
        for _ in range(2):
            correction = old_Q.T @ residual
            coefficients += correction
            residual -= old_Q @ correction
        norm = float(la.norm(column, check_finite=False))
        residual_norm = float(la.norm(residual, check_finite=False))
        if not math.isfinite(norm) or not math.isfinite(residual_norm):
            raise FloatingPointError("Nonfinite norm during incremental sketch QR")
        column_scale = max(self._column_scale, norm)
        local_cutoff = relative_cutoff * column_scale
        accepted = residual_norm > local_cutoff and old_rank < rows
        if accepted:
            new_q = residual / residual_norm
            new_Q = np.column_stack((old_Q, new_q))
            new_T = np.zeros((old_rank + 1, k), dtype=np.float64)
            new_T[:old_rank, :old_columns] = self._T
            new_T[:old_rank, -1] = coefficients
            new_T[-1, -1] = residual_norm
            discarded = 0.
        else:
            new_Q = old_Q
            new_T = np.column_stack((self._T, coefficients))
            discarded = residual_norm
        mgs_seconds = time.perf_counter() - begin_mgs
        if not np.all(np.isfinite(new_T)) or not np.all(np.isfinite(new_Q)):
            raise FloatingPointError("Nonfinite factors during incremental sketch QR")
        begin_svd = time.perf_counter()
        singular = la.svdvals(new_T, check_finite=False) if new_T.shape[0] else np.empty(0)
        sigma_max = float(singular[0]) if singular.size else 0.
        singular_cutoff = relative_cutoff * sigma_max
        numerical_rank = int(np.count_nonzero(singular > singular_cutoff))
        full_column_rank = numerical_rank == k and new_T.shape[0] == k
        condition = float(sigma_max / singular[-1]) if full_column_rank else math.inf
        svd_seconds = time.perf_counter() - begin_svd
        # Commit only after both orthogonalization and diagnostics succeed.
        self.rows = int(rows)
        self._Q, self._T = new_Q, new_T
        self._column_scale = column_scale
        self._discarded_frobenius = math.hypot(self._discarded_frobenius, discarded)
        append_seconds = time.perf_counter() - start
        self.stats["append_calls"] += 1
        self.stats["accepted_columns"] += int(accepted)
        self.stats["rejected_columns"] += int(not accepted)
        self.stats["mgs_seconds"] += mgs_seconds
        self.stats["svd_seconds"] += svd_seconds
        self.stats["total_seconds"] += append_seconds
        self.stats["condition_evaluations"] += 1
        self.stats["mgs_inner_products"] += 2 * old_rank
        self.last_info = dict(
            triangular=self.T, rank=numerical_rank, condition=condition,
            qr_rank=int(new_Q.shape[1]), columns=k, rows=int(rows),
            full_column_rank=full_column_rank, accepted_new_direction=accepted,
            relative_rank_tolerance=relative_cutoff,
            append_residual_norm=residual_norm, append_rejection_threshold=local_cutoff,
            singular_rank_threshold=singular_cutoff,
            discarded_residual_norm=discarded,
            discarded_residual_frobenius=self._discarded_frobenius,
            append_seconds=append_seconds, mgs_seconds=mgs_seconds, svd_seconds=svd_seconds)
        return dict(self.last_info)


def _measured_time(value, name):
    """Accept one measurement or a nonempty collection of actual measurements."""
    if np.isscalar(value):
        samples = [_nonnegative_finite(value, name)]
    else:
        try:
            samples = [_nonnegative_finite(item, name) for item in value]
        except TypeError as exc:
            raise ValueError(f"{name} must be a scalar or nonempty sequence") from exc
        if not samples:
            raise ValueError(f"{name} measurements cannot be empty")
    return float(np.median(samples)), samples


def choose_operator_cache(*, preparation_seconds, cached_apply_seconds,
                          chain_apply_seconds, expected_uses, cache_bytes,
                          memory_budget_bytes):
    """Use Eq. (3.16) literally, conditional on the supplied measured costs.

    Select the cache iff its memory fits AND

        preparation_seconds + L * cached_apply_seconds < L * chain_apply_seconds.

    Repeated application timings use their median. L is an expected number of
    uses, not a guarantee that the solver will run that long. Equality rejects
    caching. Probe overhead belongs in the caller's actual setup timer; it is
    not inserted into, or double-counted with preparation in, this criterion.
    The helper never measures work, allocates a cache, or changes solver state.
    """
    preparation = _nonnegative_finite(preparation_seconds, "preparation_seconds")
    cached, cache_samples = _measured_time(cached_apply_seconds, "cached_apply_seconds")
    chain, chain_samples = _measured_time(chain_apply_seconds, "chain_apply_seconds")
    uses = _nonnegative_integer(expected_uses, "expected_uses")
    storage = _nonnegative_integer(cache_bytes, "cache_bytes")
    budget = _nonnegative_integer(memory_budget_bytes, "memory_budget_bytes")
    cached_total = preparation + uses * cached
    chain_total = uses * chain
    finite_totals = math.isfinite(cached_total) and math.isfinite(chain_total)
    time_met = finite_totals and cached_total < chain_total
    memory_allowed = storage <= budget
    saving_per_use = chain - cached
    crossing = preparation / saving_per_use if saving_per_use > 0 else math.inf
    first_profitable_uses = math.floor(crossing) + 1 if math.isfinite(crossing) else None
    if first_profitable_uses is not None:
        # The ratio can round just below an integer. Make the reported first
        # profitable count agree with the same strict floating-point totals
        # used by the decision, rather than claiming benefit at equality.
        for _ in range(4):
            count = first_profitable_uses
            if preparation + count * cached < count * chain:
                if count > 0 and preparation + (count - 1) * cached < (count - 1) * chain:
                    first_profitable_uses -= 1
                    continue
                break
            first_profitable_uses += 1
        else:
            # At extreme time/scale ratios the integer crossover may not be
            # resolved in float64; do not report an unverified exact count.
            first_profitable_uses = None
    if not memory_allowed:
        reason = "memory_budget_exceeded"
    elif not finite_totals:
        reason = "nonfinite_projected_total"
    elif uses == 0:
        reason = "no_expected_uses"
    elif cached >= chain:
        reason = "cached_apply_not_faster"
    elif not time_met:
        reason = "setup_not_amortized"
    else:
        reason = "projected_time_saving"
    return dict(
        use_cache=bool(memory_allowed and time_met), reason=reason,
        memory_allowed=memory_allowed, time_criterion_met=bool(time_met),
        preparation_seconds=preparation, cached_apply_seconds=cached,
        chain_apply_seconds=chain, expected_uses=uses,
        projected_cached_seconds=cached_total, projected_chain_seconds=chain_total,
        projected_saving_seconds=chain_total - cached_total,
        first_profitable_integer_uses=first_profitable_uses,
        cache_bytes=storage, memory_budget_bytes=budget,
        cached_apply_samples=cache_samples, chain_apply_samples=chain_samples,
        sample_aggregation="median", expected_uses_is_guaranteed=False,
        criterion="Tprep + L*Tcache < L*Tchain and cache_bytes <= memory_budget_bytes",
        probe_seconds_in_criterion=False)
