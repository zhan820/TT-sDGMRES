"""Explicit user rank limits for deterministic and adaptive TT rounding.

Only the user-imposed cap may override a requested rounding tolerance. The
adaptive algorithm still rejects a failed validation at its full natural
rank, nonfinite arithmetic, and stalled range expansion. It never materializes
the formal TT sum. Shared rounders elsewhere in the project are unchanged.

Both classes expose round, sum_round, stats and last_info. rank_cap_hits and
forced_rank_cap_acceptances count local bonds; their *_calls companions count
returned tensors. Deterministic discarded-SVD energy is a truncation error in
exact arithmetic (floating-point effects are additional). Adaptive errors are
independent-sample estimates, not certified error bounds.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import time


_original = sys.modules.get("five_case_oversampled_round")
if _original is None:
    _source = Path(__file__).resolve().parents[1] / "preventive_stability_20261021/oversampled_round.py"
    _spec = importlib.util.spec_from_file_location("five_case_rank_cap_original_rounder", _source)
    _original = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _original
    _spec.loader.exec_module(_original)
torch = _original.torch
RandomRoundFailure = _original.RandomRoundFailure


def _rank_limit(value):
    if value is None:
        return None
    try:
        integer = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("max_rank must be a positive integer or None") from exc
    if isinstance(value, bool) or integer != value or integer < 1:
        raise ValueError("max_rank must be a positive integer or None")
    return integer


def _cap_stats(limit):
    return dict(rank_cap=limit, rank_cap_hits=0, rank_cap_hit_calls=0,
                forced_rank_cap_acceptances=0, forced_rank_cap_acceptance_calls=0,
                tolerance_unmet_calls=0, cap_policy="accept_user_cap_and_report_error",
                natural_cap_policy="strict_validation")


def _fresh_info(limit, eps, kind):
    return dict(status="in_progress", requested_tolerance=float(eps), rank_cap=limit,
                rank_cap_hit=False, forced_rank_cap_acceptance=False,
                error_estimate_kind=kind, local_errors=[], ranks=[],
                tolerance_met=None, empirical_tolerance_met=None)


def _finite_inputs(tensors, weights):
    if not tensors or len(tensors) != len(weights):
        raise ValueError("tensors and weights must have matching nonzero length")
    template = tensors[0]
    if template.device.type != "cpu" or template.dtype != torch.float64:
        raise ValueError("Rank-capped rounders require CPU float64 tensors")
    for x, alpha in zip(tensors, weights):
        if x.shape != template.shape or x.device != template.device or x.dtype != template.dtype:
            raise ValueError("All TT summands must have matching shapes, devices and dtype")
        if not math.isfinite(float(alpha)):
            raise FloatingPointError("TT sum weights must be finite")
        if any(not bool(torch.isfinite(g).all()) for g in x.cores):
            raise FloatingPointError("TT rounding input cores must be finite")


def _record_success(rounder, output):
    info = rounder.last_info
    entries = info["local_errors"]
    hits = sum(bool(item["rank_cap_hit"]) for item in entries)
    forced = sum(bool(item["forced_rank_cap_acceptance"]) for item in entries)
    info.update(status="completed", rank_cap_hit=bool(hits),
                forced_rank_cap_acceptance=bool(forced), ranks=list(output.ranks))
    rounder.stats["rank_cap_hits"] += hits
    rounder.stats["rank_cap_hit_calls"] += int(bool(hits))
    rounder.stats["forced_rank_cap_acceptances"] += forced
    rounder.stats["forced_rank_cap_acceptance_calls"] += int(bool(forced))
    accepted = info["tolerance_met"] if info["tolerance_met"] is not None else info["empirical_tolerance_met"]
    rounder.stats["tolerance_unmet_calls"] += int(accepted is False)
    rounder.stats["max_output_rank"] = max(rounder.stats["max_output_rank"], max(output.ranks, default=1))
    return output


class CappedDeterministicRounder:
    """Ordinary left-QR/right-SVD TT-round with min(epsilon rank, user cap).

    The QR, norm, tail-rank decision and SVD operations have the same order as
    the existing tt_core.ttn_round. With max_rank=None the output is unchanged;
    singular-value tails are recorded as each existing SVD is performed.
    """
    def __init__(self, core, max_rank=None):
        self.core = core
        self.max_rank = _rank_limit(max_rank)
        self.stats = dict(method="deterministic_TT_SVD", calls=0, single_calls=0,
                          sum_calls=0, failures=0, seconds=0., max_output_rank=1,
                          **_cap_stats(self.max_rank))
        self.last_info = {}

    def round(self, x, eps):
        self.stats["single_calls"] += 1
        return self._execute([x], [1.], eps, direct=True)

    def sum_round(self, vectors, weights, eps):
        self.stats["sum_calls"] += 1
        return self._execute(list(vectors), list(weights), eps, direct=False)

    def _execute(self, tensors, weights, eps, direct):
        started = time.perf_counter()
        self.stats["calls"] += 1
        self.last_info = _fresh_info(self.max_rank, eps, "discarded_SVD_energy_exact_arithmetic")
        try:
            eps = float(eps)
            if not math.isfinite(eps) or eps < 0:
                raise ValueError("Deterministic rounding tolerance must be finite and nonnegative")
            _finite_inputs(tensors, weights)
            x = tensors[0] if direct else self.core.ttn_linear_combination(tensors, weights)
            # A newly assembled formal sum owns its cores. Consume that workspace
            # instead of retaining it while cloning another complete block sum.
            # Direct rounding still copies the caller's input, as before.
            cores = self.core._ttn_copy_cores64(x) if direct else list(x.cores)
            dimension, shape, device = x.d, x.shape, x.device
            if not direct:
                del x
            if any(not bool(torch.isfinite(g).all()) for g in cores):
                raise FloatingPointError("Nonfinite formal TT sum")
            cores = self.core._ttn_left_qr(cores)
            nrm = self.core._stable_norm(cores[-1])
            if not math.isfinite(nrm):
                raise FloatingPointError("Nonfinite TT norm after QR")
            self.last_info["input_norm"] = nrm
            if dimension == 1 or nrm == 0:
                result = self.core.TTN(cores) if dimension == 1 else self.core._ttn_zero(shape, device=device)
                self.last_info.update(absolute_error=0., relative_error=0., tolerance_met=True,
                                      local_threshold=0., zero_input=nrm == 0)
                return _record_success(self, result)
            threshold = eps * nrm / math.sqrt(dimension - 1)
            self.last_info["local_threshold"] = threshold
            errors = []
            for k in range(dimension - 1, 0, -1):
                left, mode, right = cores[k].shape
                U, singular, Vh = torch.linalg.svd(cores[k].reshape(left, mode * right), full_matrices=False)
                desired = self.core._ttn_tail_rank(singular, threshold)
                keep = desired if self.max_rank is None else min(desired, self.max_rank)
                tail = float(torch.linalg.vector_norm(singular[keep:]))
                if not math.isfinite(tail):
                    raise FloatingPointError("Nonfinite discarded singular-value tail")
                hit = self.max_rank is not None and keep == self.max_rank and self.max_rank < singular.numel()
                forced = self.max_rank is not None and desired > self.max_rank
                self.last_info["local_errors"].append(dict(
                    bond=k, natural_cap=int(singular.numel()), epsilon_rank=int(desired),
                    retained_rank=int(keep), discarded_svd_tail_norm=tail,
                    local_tolerance=threshold, local_tolerance_met=tail <= threshold,
                    rank_cap_hit=hit, forced_rank_cap_acceptance=forced))
                errors.append(tail)
                cores[k] = Vh[:keep, :].reshape(keep, mode, right).clone()
                transfer = U[:, :keep] * singular[:keep][None, :]
                cores[k - 1] = torch.tensordot(cores[k - 1], transfer, dims=([2], [0]))
                del U, singular, Vh, transfer
            error = math.hypot(*errors)
            self.last_info.update(absolute_error=error, relative_error=error / nrm,
                                  tolerance_met=error <= eps * nrm,
                                  error_note="Discarded orthogonal SVD energy; QR/SVD floating-point errors are additional")
            result = self.core.TTN(cores)
            if any(not bool(torch.isfinite(g).all()) for g in result.cores):
                raise FloatingPointError("Nonfinite rounded TT output")
            return _record_success(self, result)
        except Exception as exc:
            self.stats["failures"] += 1
            self.last_info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self.stats["seconds"] += time.perf_counter() - started


class CappedAdaptiveKRPRounder(_original.OversampledKRPRounder):
    """Keep fused KRP sampling; accept a user-cap approximation transparently.

    At cap < natural_cap, an unsuccessful fresh residual test may return the
    available rank-cap approximation. At the full natural cap the same test
    still raises RandomRoundFailure: that is a numerical anomaly, not a user
    request to discard unresolved directions.
    """
    def __init__(self, core, seed, max_rank=None, initial_block=8, increment=8,
                 validation_samples=16, safety_factor=.5, oversample_small_cap=True):
        max_rank = _rank_limit(max_rank)
        super().__init__(core, seed, max_rank=max_rank, initial_block=initial_block,
                         increment=increment, validation_samples=validation_samples,
                         safety_factor=safety_factor, oversample_small_cap=oversample_small_cap)
        self.stats.update(_cap_stats(max_rank))

    def _timed_sum(self, tensors, weights, eps):
        self.last_info = _fresh_info(self.max_rank, eps, "fresh_independent_KRP_empirical")
        try:
            result = super()._timed_sum(tensors, weights, eps)
            return _record_success(self, result)
        except Exception as exc:
            self.last_info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise

    def _zero_with_info(self, template, reason, norm_estimate=0.):
        self.last_info.update(input_norm_estimate=norm_estimate, local_threshold=0.,
                              estimated_absolute_error=0., estimated_relative_error=0.,
                              local_residual_estimates=[], empirical_tolerance_met=True,
                              certified_probability_bound=False, zero_reason=reason)
        return self._zero(template)

    def _sum_round(self, tensors, weights, eps):
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Adaptive rounding tolerance must be finite and strictly positive")
        _finite_inputs(tensors, weights)
        template = tensors[0]
        merged = {}
        for x, alpha in zip(tensors, weights):
            key = tuple((g.data_ptr(), tuple(g.shape), tuple(g.stride())) for g in x.cores)
            if key in merged:
                merged[key][1] += float(alpha)
            else:
                merged[key] = [x, float(alpha)]
        if any(not math.isfinite(entry[1]) for entry in merged.values()):
            raise FloatingPointError("Nonfinite merged TT sum coefficient")
        active = [entry for entry in merged.values() if entry[1] != 0]
        if not active:
            return self._zero_with_info(template, "exact_coefficient_cancellation")
        tensors, weights = [entry[0] for entry in active], [entry[1] for entry in active]
        count, d = len(tensors), template.d
        self.stats["summands"] += count
        self.stats["max_summands"] = max(self.stats["max_summands"], count)
        if d == 1:
            g = sum((float(a) * x.cores[0] for x, a in zip(tensors, weights)), torch.zeros_like(template.cores[0]))
            if not bool(torch.isfinite(g).all()):
                raise FloatingPointError("Nonfinite one-mode weighted sum")
            self.last_info.update(input_norm_estimate=float(torch.linalg.vector_norm(g)),
                                  local_threshold=0., local_residual_estimates=[],
                                  estimated_absolute_error=0., estimated_relative_error=0.,
                                  empirical_tolerance_met=True, certified_probability_bound=False,
                                  error_estimate_kind="exact_one_mode_no_truncation")
            return self.core.TTN([g])
        width = max(self.initial_block, self.validation_samples)
        factors = self._factors(template.shape, 1, width)
        initial_tails = self._tails(tensors, factors, 1, width)
        zs0 = [x.cores[0].reshape(template.shape[0], -1) * a for x, a in zip(tensors, weights)]
        norm_sketch = self._combine_sketch(zs0, initial_tails, 1)
        nrm_est = float(torch.linalg.vector_norm(norm_sketch)) / math.sqrt(width)
        if not math.isfinite(nrm_est):
            raise RandomRoundFailure("Nonfinite KRP norm estimate")
        if nrm_est == 0.:
            check = self._tails(tensors, self._factors(template.shape, 1, width), 1, width)
            nrm_est = float(torch.linalg.vector_norm(self._combine_sketch(zs0, check, 1))) / math.sqrt(width)
            if not math.isfinite(nrm_est):
                raise RandomRoundFailure("Nonfinite repeated KRP norm estimate")
            if nrm_est == 0.:
                return self._zero_with_info(template, "two_zero_sample_norm_estimates")
        threshold = self.safety_factor * eps * nrm_est / math.sqrt(d - 1)
        self.last_info.update(input_norm_estimate=nrm_est, local_threshold=threshold,
                              certified_probability_bound=False)
        lefts = [template.cores[0].new_tensor([[a]]) for a in weights]
        output, estimates = [], []
        all_tests_met = True
        for k in range(d - 1):
            left_rank = lefts[0].shape[0]
            zs = [(left @ x.cores[k].reshape(x.cores[k].shape[0], -1))
                  .reshape(left_rank * template.shape[k], x.cores[k].shape[2])
                  for x, left in zip(tensors, lefts)]
            rows = zs[0].shape[0]
            natural_cap = min(rows, sum(z.shape[1] for z in zs), math.prod(template.shape[k + 1:]))
            cap = natural_cap if self.max_rank is None else min(natural_cap, self.max_rank)
            user_limited = self.max_rank is not None and self.max_rank < natural_cap
            sampled = self._combine_sketch(zs, initial_tails, k + 1)
            initial_sample = sampled[:, :self.initial_block]
            if self.oversample_small_cap and cap <= self.initial_block and sampled.shape[1] > self.initial_block:
                initial_sample = sampled
                self.stats["oversampled_cap_initializations"] += 1
                self.stats["reused_extra_initial_columns"] += sampled.shape[1] - self.initial_block
            q = self._sample_basis(initial_sample, cap)
            if q.shape[1] == 0:
                q = sampled.new_empty((rows, 0))
            no_progress, forced = 0, False
            while True:
                self.stats["validation_tests"] += 1
                val_factors = self._factors(template.shape, k + 1, self.validation_samples)
                val_tails = self._tails(tensors, val_factors, k + 1, self.validation_samples)
                val_sample = self._combine_sketch(zs, val_tails, k + 1)
                self.stats["max_sample_entries"] = max(self.stats["max_sample_entries"], val_sample.numel())
                residual = self._orthogonal_residual(val_sample, q)
                estimate = float(torch.linalg.vector_norm(residual)) / math.sqrt(self.validation_samples)
                if not math.isfinite(estimate):
                    raise RandomRoundFailure(f"Nonfinite residual estimate at core {k}")
                met = estimate <= threshold
                if met:
                    break
                self.stats["failed_validation_tests"] += 1
                if q.shape[1] >= cap:
                    if user_limited:
                        forced = True
                        all_tests_met = False
                        break
                    raise RandomRoundFailure(
                        f"Natural KRP rank exhausted at core {k}: rank={cap}, "
                        f"estimated error={estimate:.4e}, threshold={threshold:.4e}")
                available = min(self.increment, cap - q.shape[1])
                qnew = self._sample_basis(residual, available)
                qnew = self._orthogonal_residual(qnew, q)
                qnew = self._sample_basis(qnew, available)
                if qnew.shape[1] == 0:
                    no_progress += 1
                    if no_progress >= 3:
                        raise RandomRoundFailure(f"KRP basis expansion stagnated at core {k}")
                    continue
                no_progress = 0
                q = torch.cat((q, qnew), dim=1)
                self.stats["basis_expansions"] += 1
            estimates.append(estimate)
            self.last_info["local_errors"].append(dict(
                bond=k + 1, natural_cap=int(natural_cap), effective_cap=int(cap),
                retained_rank=int(q.shape[1]), residual_error_estimate=estimate,
                local_tolerance=threshold, empirical_tolerance_met=met,
                rank_cap_hit=bool(user_limited and q.shape[1] >= cap),
                forced_rank_cap_acceptance=forced))
            if q.shape[1] == 0:
                # Preserve the original large-tolerance zero result, but do
                # not discard the local empirical evidence just collected.
                self.last_info.update(local_residual_estimates=estimates,
                                      estimated_absolute_error=math.hypot(*estimates),
                                      estimated_relative_error=math.hypot(*estimates) / nrm_est,
                                      empirical_tolerance_met=all_tests_met)
                return self._zero(template)
            output.append(q.reshape(left_rank, template.shape[k], q.shape[1]).contiguous())
            lefts = [q.T @ z for z in zs]
        last = lefts[0] @ tensors[0].cores[-1].reshape(tensors[0].cores[-1].shape[0], -1)
        for left, x in zip(lefts[1:], tensors[1:]):
            last.add_(left @ x.cores[-1].reshape(x.cores[-1].shape[0], -1))
        output.append(last.reshape(lefts[0].shape[0], template.shape[-1], 1).contiguous())
        if any(not bool(torch.isfinite(g).all()) for g in output):
            raise FloatingPointError("Nonfinite adaptive TT output")
        error = math.hypot(*estimates)
        self.last_info.update(local_residual_estimates=estimates,
                              estimated_absolute_error=error,
                              estimated_relative_error=error / nrm_est,
                              empirical_tolerance_met=all_tests_met)
        return self.core.TTN(output)
