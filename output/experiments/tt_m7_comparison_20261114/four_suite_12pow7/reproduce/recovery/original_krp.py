"""Adaptive randomized TT rounding with Gaussian Khatri--Rao projections.

Implements the randomize-then-orthogonalize construction of Al Daas et al.,
arXiv:2511.03598, Algorithms 3.1/3.4 and Appendix D.  Weighted sums are
contracted summand by summand, never materialized as a dense tensor or a
block-diagonal formal TT sum.  This is NOT deterministic TT-SVD rounding.

Implementation choices for this controlled experiment:
* The input norm is estimated using KRP samples (paper Remark 3.1).
* Each local residual test uses fresh independent KRP samples.  A safety
  factor tightens the requested tolerance.  A finite sample test remains
  an empirical estimator, NOT a certified failure-probability bound.
* Failed validation samples may expand the basis; the next check is fresh.
* An SVD of the SMALL randomized sample matrix removes numerically redundant
  sampled directions.  No SVD of the original TT unfolding is performed.
* A rejected user rank cap is retained and logged. There is no SVD fallback.
"""

from __future__ import annotations

import math
import time

import torch


class RandomRoundFailure(RuntimeError):
    """The randomized rounding could not meet its local empirical tests."""


class KRPRounder:
    def __init__(self, core, seed, initial_block=8, increment=8,
                 validation_samples=16, max_rank=None, safety_factor=0.5):
        self.core = core
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(int(seed))
        self.initial_block = int(initial_block)
        self.increment = int(increment)
        self.validation_samples = int(validation_samples)
        self.max_rank = None if max_rank is None else int(max_rank)
        self.safety_factor = float(safety_factor)
        if min(self.initial_block, self.increment, self.validation_samples) < 1:
            raise ValueError("KRP sample block sizes must be positive.")
        if self.max_rank is not None and self.max_rank < 1:
            raise ValueError("max_rank must be positive or None.")
        if not 0 < self.safety_factor <= 1:
            raise ValueError("safety_factor must be in (0, 1].")
        self.stats = {
            "calls": 0, "single_calls": 0, "sum_calls": 0,
            "summands": 0, "gaussian_columns": 0,
            "validation_tests": 0, "failed_validation_tests": 0,
            "basis_expansions": 0, "failures": 0, "zero_returns": 0,
            "max_output_rank": 1, "max_summands": 0,
            "max_sample_entries": 0, "seconds": 0.0,
            "norm_policy": "shared_KRP_estimate",
            "validation_policy": "fresh_independent_KRP_empirical",
            "safety_factor": self.safety_factor,
            "deterministic_rounding_fallbacks": 0,
        }
        self.last_info = {}

    def round(self, x, eps):
        self.stats["single_calls"] += 1
        return self._timed_sum([x], [1.0], eps)

    def sum_round(self, tensors, weights, eps):
        self.stats["sum_calls"] += 1
        return self._timed_sum(list(tensors), list(weights), eps)

    def _timed_sum(self, tensors, weights, eps):
        started = time.perf_counter()
        self.stats["calls"] += 1
        try:
            answer = self._sum_round(tensors, weights, float(eps))
            self.stats["max_output_rank"] = max(
                self.stats["max_output_rank"], max(answer.ranks, default=1))
            return answer
        except Exception:
            self.stats["failures"] += 1
            raise
        finally:
            self.stats["seconds"] += time.perf_counter() - started

    def _zero(self, template):
        cores = [g.new_ones((1, g.shape[1], 1)) for g in template.cores]
        cores[0].zero_()
        self.stats["zero_returns"] += 1
        return self.core.TTN(cores)

    def _factors(self, shape, start, width):
        """Independent Gaussian factors; never form their full KRP."""
        self.stats["gaussian_columns"] += (len(shape) - start) * width
        return {k: torch.randn((shape[k], width), dtype=torch.float64,
                               generator=self.generator).to("cuda")
                for k in range(start, len(shape))}

    @staticmethod
    def _tails(tensors, factors, start, width):
        """W[k] contracts cores k,...,d-1 and is r[k-1] by width."""
        result = []
        for x in tensors:
            w = x.cores[-1].new_ones((1, width))
            tails = {}
            for k in range(x.d - 1, start - 1, -1):
                g = x.cores[k]
                # flattening is (physical index, right TT index), matching H(g).
                krp = (factors[k].unsqueeze(1) * w.unsqueeze(0)).reshape(
                    g.shape[1] * g.shape[2], width)
                w = g.reshape(g.shape[0], -1) @ krp
                tails[k] = w
            result.append(tails)
        return result

    @staticmethod
    def _combine_sketch(zs, tails, k):
        answer = zs[0] @ tails[0][k]
        for z, tail in zip(zs[1:], tails[1:]):
            answer.add_(z @ tail[k])
        return answer

    @staticmethod
    def _orthogonal_residual(sample, q):
        if q.shape[1]:
            sample = sample - q @ (q.T @ sample)
            sample = sample - q @ (q.T @ sample)
        return sample

    @staticmethod
    def _sample_basis(sample, available):
        """Rank-revealing factorization of the SMALL random sample only."""
        if available < 1 or not torch.count_nonzero(sample):
            return sample.new_empty((sample.shape[0], 0))
        qr, r = torch.linalg.qr(sample, mode="reduced")
        ur, sigma, _ = torch.linalg.svd(r, full_matrices=False)
        if sigma.numel() == 0 or float(sigma[0]) == 0:
            return sample.new_empty((sample.shape[0], 0))
        floor = 8 * torch.finfo(sample.dtype).eps * max(sample.shape) * sigma[0]
        rank = min(int(torch.count_nonzero(sigma > floor)), int(available))
        return qr @ ur[:, :rank]

    def _sum_round(self, tensors, weights, eps):
        if not tensors or len(tensors) != len(weights):
            raise ValueError("tensors and weights must have the same nonzero length.")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and strictly positive.")
        template = tensors[0]
        if template.device.type != "cuda" or template.dtype != torch.float64:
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
            q = self._sample_basis(sampled[:, :self.initial_block], cap)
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
                if q.shape[1] == cap:
                    if cap!=self.max_rank:
                        self.stats['natural_cap_failures']=self.stats.get('natural_cap_failures',0)+1
                        self.stats['last_natural_cap']=cap
                        self.stats['max_natural_ratio']=max(self.stats.get('max_natural_ratio',0.),estimate/max(1.e-300,threshold))
                    if self.stats.get("last_forced_call") != self.stats["calls"]:
                        self.stats["last_forced_call"] = self.stats["calls"]
                        self.stats["forced_calls"] += 1
                    self.stats["forced_splits"] += 1
                    estimates.append(estimate)
                    break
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
