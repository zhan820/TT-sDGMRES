"""TT-round choices for the five-mode chain comparison.

The bundled worker supplies original_krp.py from the archived device-specific
solver. It draws Gaussian factors on the CPU and transfers them to the target
device. The predictive implementation draws on the input device. Both use
16 validation columns and the original safety factor 0.5. A factory call
creates a new rounder, so basis generation and reconstruction have independent
random streams and independent histories.
"""
import math
import time

import torch


class QRRounder:
    """Accumulate a TT sum by exact QR sweeps, then apply one QR/SVD round.

    The backend's qr strategy folds in one term at a time. Full thin QR
    sweeps in both directions remove redundant dimensions without discarding
    any singular values. After each addition the internal dimensions are at
    most min(prod(left modes), prod(right modes)), hence at most 144 on 12^5.
    Only the last right-to-left SVD sweep uses the requested tolerance.
    """

    def __init__(self, core, cap):
        self.core = core
        self.max_rank = None if cap is None else int(cap)
        if self.max_rank is not None and self.max_rank < 1:
            raise ValueError("Rank cap must be positive")
        self.stats = dict(
            calls=0, sum_calls=0, single_calls=0, summands=0, max_summands=0,
            max_output_rank=1, seconds=0., failures=0, zero_returns=0,
            gaussian_columns=0, validation_tests=0, failed_validation_tests=0,
            predicted_splits=0, basis_expansions=0, deterministic_rounding_fallbacks=0,
            norm_policy="TT_QR", validation_policy="SVD_tail",
        )
        self.last_info = {}

    def round(self, x, eps):
        self.stats["single_calls"] += 1
        return self._apply([x], [1.], eps)

    def sum_round(self, xs, weights, eps):
        self.stats["sum_calls"] += 1
        return self._apply(list(xs), list(weights), eps)

    def _apply(self, xs, weights, eps):
        start = time.perf_counter()
        s = self.stats
        s["calls"] += 1
        try:
            if not xs or len(xs) != len(weights) or not math.isfinite(eps) or eps <= 0:
                raise ValueError("Invalid weighted TT sum or tolerance")
            if xs[0].dtype != torch.float64:
                raise ValueError("FP64 required")
            # Cancel repeated references before the QR sweeps, as in KRP.
            terms = {}
            for x, a in zip(xs, weights):
                key = id(x)
                terms[key] = (x, terms.get(key, (x, 0.))[1] + float(a))
            s["summands"] += len(terms)
            s["max_summands"] = max(s["max_summands"], len(terms))
            vectors, coeffs = zip(*terms.values())
            y = _qr_sum(self, vectors, coeffs, float(eps))
            rank = max(y.ranks, default=1)
            if self.max_rank is not None and rank > self.max_rank:
                raise RuntimeError(f"QR/SVD rank cap {self.max_rank} exceeded by rank {rank}")
            s["max_output_rank"] = max(s["max_output_rank"], rank)
            if not any(coeffs):
                s["zero_returns"] += 1
            self.last_info = dict(ranks=list(y.ranks))
            return y
        except Exception:
            s["failures"] += 1
            raise
        finally:
            s["seconds"] += time.perf_counter() - start


def make_factory(method, core, predictive):
    """Return the engine.rounder(seed, cap) implementation for one run."""
    if method == "qr_svd":
        return lambda seed, cap: QRRounder(core, cap)
    if method == "krp":
        from original_krp import KRPRounder
        cls, block = KRPRounder, 8
    elif method == "predictive":
        cls, block = predictive, 32
    else:
        raise ValueError(f"Unknown TT-round method {method!r}")

    def factory(seed, cap):
        rr = cls(core, seed, initial_block=block, increment=block,
                 validation_samples=16, max_rank=cap, safety_factor=0.5)
        rr.stats.update(initial_block=block, increment=block, probe_columns=16)
        rr.stats.setdefault("predicted_splits", 0)
        return rr

    return factory

def _qr_sum(rr, vectors, coeffs, eps):
    """Original exact QR accumulation and right SVD, with a per-bond cap."""
    import torch
    core = rr.core
    x = core.ttn_combine(vectors, coeffs, eps=None, strategy='qr')
    cores = core._ttn_left_qr(core._ttn_copy_cores64(x))
    total = core._stable_norm(cores[-1])
    if not math.isfinite(total):
        raise FloatingPointError('Nonfinite QR norm')
    if total == 0 or len(cores) < 2:
        return x if total else core._ttn_zero(x.shape, device=x.device)
    threshold = eps * total / math.sqrt(len(cores) - 1)
    forced = 0
    for i in reversed(range(1, len(cores))):
        left, n, right = cores[i].shape
        u, s, vh = torch.linalg.svd(cores[i].reshape(left, -1), full_matrices=False)
        r = core._ttn_tail_rank(s, threshold)
        if rr.max_rank is not None and r > rr.max_rank:
            forced += 1
            r = rr.max_rank
        cores[i] = vh[:r].reshape(r, n, right).clone()
        cores[i-1] = torch.tensordot(cores[i-1], u[:, :r] * s[:r], dims=([2], [0]))
    rr.stats['forced_calls'] += int(forced > 0)
    rr.stats['forced_splits'] += forced
    return core.TTN(cores)
