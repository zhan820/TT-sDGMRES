"""Isolated KRP rounder experiment: oversample a small natural/rank cap.

The sole numerical change to the original _sum_round is at cap<=initial_block:
the initial range basis uses *all already computed* initial sample columns.
The original draws max(initial_block, validation_samples) columns for its norm
estimate, but previously retained only initial_block columns for the range.

No extra random factors or TT contractions are added for this oversampling.
All empirical validation tests, safety factors, tolerances, rank caps, and
failure semantics stay unchanged. The original files are not modified.
Initial range and norm estimation continue sharing samples as in the original;
every validation test still draws fresh factors independent of initial samples.
A changed adaptive branch can change subsequent random-number consumption.

Callers must configure the project's Windows numerical runtime before importing
this module, exactly as for the original random_round module.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[1] / "rounding_comparison_20261016" / "random_round.py"
_SPEC = importlib.util.spec_from_file_location("preventive_original_random_round", _SOURCE)
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)
torch = _BASE.torch
RandomRoundFailure = _BASE.RandomRoundFailure


class OversampledKRPRounder(_BASE.KRPRounder):
    """Preserve the original rounder except the explicit small-cap sample rule."""
    def __init__(self, *args, oversample_small_cap=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.oversample_small_cap = bool(oversample_small_cap)
        self.stats["oversampled_cap_initializations"] = 0
        self.stats["reused_extra_initial_columns"] = 0

    def _sum_round(self, tensors, weights, eps):
        if not tensors or len(tensors) != len(weights):
            raise ValueError("tensors and weights must have the same nonzero length.")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and strictly positive.")
        template = tensors[0]
        if template.device.type != "cpu" or template.dtype != torch.float64:
            raise ValueError("This controlled implementation requires CPU float64.")
        for x in tensors:
            if x.shape != template.shape or x.device != template.device:
                raise ValueError("All TT summands must have identical shapes/devices.")
        # Exact repeats are common in cancellation tests and need not be sampled.
        merged = {}
        for x, alpha in zip(tensors, weights):
            alpha = float(alpha)
            if not math.isfinite(alpha):
                raise ValueError("Weights must be finite.")
            key = tuple((g.data_ptr(), tuple(g.shape), tuple(g.stride())) for g in x.cores)
            if key in merged:
                merged[key][1] += alpha
            else:
                merged[key] = [x, alpha]
        active = [entry for entry in merged.values() if entry[1] != 0]
        if not active:
            return self._zero(template)
        tensors = [entry[0] for entry in active]
        weights = [entry[1] for entry in active]
        count, d = len(tensors), template.d
        self.stats["summands"] += count
        self.stats["max_summands"] = max(self.stats["max_summands"], count)
        if d == 1:
            g = sum((float(a) * x.cores[0] for x, a in zip(tensors, weights)),
                    torch.zeros_like(template.cores[0]))
            return self.core.TTN([g])

        # The initial shared KRP samples provide both norm estimation and the
        # initial sample directions. All summands use the same factors.
        width = max(self.initial_block, self.validation_samples)
        factors = self._factors(template.shape, 1, width)
        initial_tails = self._tails(tensors, factors, 1, width)
        zs0 = [x.cores[0].reshape(template.shape[0], -1) * a
               for x, a in zip(tensors, weights)]
        norm_sketch = self._combine_sketch(zs0, initial_tails, 1)
        nrm_est = float(torch.linalg.vector_norm(norm_sketch)) / math.sqrt(width)
        if not math.isfinite(nrm_est):
            raise RandomRoundFailure("Non-finite KRP norm estimate.")
        if nrm_est == 0.0:
            # A fresh probe guards accidental zero samples; it is still empirical.
            check = self._tails(tensors, self._factors(template.shape, 1, width), 1, width)
            nrm_est = float(torch.linalg.vector_norm(
                self._combine_sketch(zs0, check, 1))) / math.sqrt(width)
            if nrm_est == 0.0:
                return self._zero(template)
        threshold = self.safety_factor * eps * nrm_est / math.sqrt(d - 1)
        lefts = [template.cores[0].new_tensor([[a]]) for a in weights]
        output = []
        estimates = []

        for k in range(d - 1):
            left_rank = lefts[0].shape[0]
            zs = [(left @ x.cores[k].reshape(x.cores[k].shape[0], -1))
                  .reshape(left_rank * template.shape[k], x.cores[k].shape[2])
                  for x, left in zip(tensors, lefts)]
            rows = zs[0].shape[0]
            natural_cap = min(rows, sum(z.shape[1] for z in zs),
                              math.prod(template.shape[k + 1:]))
            cap = natural_cap if self.max_rank is None else min(natural_cap, self.max_rank)
            sampled = self._combine_sketch(zs, initial_tails, k + 1)
            initial_sample = sampled[:, :self.initial_block]
            if (self.oversample_small_cap and cap <= self.initial_block
                    and sampled.shape[1] > self.initial_block):
                # Reuse the columns already computed for the shared norm estimate.
                # Fresh validation factors below are unchanged and independent.
                initial_sample = sampled
                self.stats["oversampled_cap_initializations"] += 1
                self.stats["reused_extra_initial_columns"] += (
                    sampled.shape[1] - self.initial_block)
            q = self._sample_basis(initial_sample, cap)
            if q.shape[1] == 0:
                q = sampled.new_empty((rows, 0))
            no_progress = 0
            while True:
                self.stats["validation_tests"] += 1
                val_factors = self._factors(template.shape, k + 1, self.validation_samples)
                val_tails = self._tails(tensors, val_factors, k + 1, self.validation_samples)
                val_sample = self._combine_sketch(zs, val_tails, k + 1)
                self.stats["max_sample_entries"] = max(
                    self.stats["max_sample_entries"], val_sample.numel())
                residual = self._orthogonal_residual(val_sample, q)
                estimate = float(torch.linalg.vector_norm(residual)) / math.sqrt(self.validation_samples)
                if not math.isfinite(estimate):
                    raise RandomRoundFailure(f"Non-finite residual estimate at core {k}.")
                if estimate <= threshold:
                    estimates.append(estimate)
                    break
                self.stats["failed_validation_tests"] += 1
                if q.shape[1] >= cap:
                    raise RandomRoundFailure(
                        f"KRP rank cap at core {k}: rank={cap}, "
                        f"estimated error={estimate:.4e}, threshold={threshold:.4e}.")
                available = min(self.increment, cap - q.shape[1])
                qnew = self._sample_basis(residual, available)
                qnew = self._orthogonal_residual(qnew, q)
                qnew = self._sample_basis(qnew, available)
                if qnew.shape[1] == 0:
                    no_progress += 1
                    if no_progress >= 3:
                        raise RandomRoundFailure(f"KRP basis expansion stagnated at core {k}.")
                    continue
                no_progress = 0
                q = torch.cat((q, qnew), dim=1)
                self.stats["basis_expansions"] += 1
            # Nonzero input always needs positive TT ranks, even when a local
            # budget permits a zero approximation.
            if q.shape[1] == 0:
                return self._zero(template)
            output.append(q.reshape(left_rank, template.shape[k], q.shape[1]).contiguous())
            lefts = [q.T @ z for z in zs]

        last = lefts[0] @ tensors[0].cores[-1].reshape(tensors[0].cores[-1].shape[0], -1)
        for left, x in zip(lefts[1:], tensors[1:]):
            last.add_(left @ x.cores[-1].reshape(x.cores[-1].shape[0], -1))
        output.append(last.reshape(lefts[0].shape[0], template.shape[-1], 1).contiguous())
        self.last_info = {"input_norm_estimate": nrm_est, "local_threshold": threshold,
                          "local_residual_estimates": estimates,
                          "ranks": [int(g.shape[2]) for g in output[:-1]],
                          "certified_probability_bound": False}
        return self.core.TTN(output)
