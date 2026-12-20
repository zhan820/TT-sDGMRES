"""Adaptive successive randomized compression of sums of MPO--MPS products.

Implements the contraction/projection construction of Camaño--Epperly--Tropp,
Quantum 10, 2022 (2026), Sections 3 and 3.6.  All summands share each KRP
probe and each output basis.  Neither product TT cores nor block-diagonal
sum cores are assembled.  Identity terms need no MPO allocation.

The adaptive error policy deliberately matches the existing KRPRounder:
whole-sum KRP norm estimate, safety_factor * eps / sqrt(order-1) local
budgets, and fresh independent KRP validation at every acceptance attempt.
These finite-sample tests are EMPIRICAL, not certified probability bounds.
Failed validation probes may augment the basis; the subsequent test is fresh.
Only CPU torch.float64 is supported.  Small sample QR/SVD is rank revealing;
there is no deterministic TT-round fallback or silent rank-cap acceptance.
"""
from __future__ import annotations

import math
import time

import torch


class SRCFailure(RuntimeError):
    """The local empirical SRC accuracy test could not be satisfied."""


class SRCRounder:
    def __init__(self, core, seed, initial_block=8, increment=8,
                 validation_samples=16, max_rank=160, safety_factor=.5):
        self.core = core
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(int(seed))
        self.initial_block = int(initial_block)
        self.increment = int(increment)
        self.validation_samples = int(validation_samples)
        self.max_rank = None if max_rank is None else int(max_rank)
        self.safety_factor = float(safety_factor)
        if min(self.initial_block, self.increment, self.validation_samples) < 1:
            raise ValueError("Sample block sizes must be positive.")
        if self.max_rank is not None and self.max_rank < 1:
            raise ValueError("max_rank must be positive or None.")
        if not 0 < self.safety_factor <= 1:
            raise ValueError("safety_factor must lie in (0, 1].")
        torch.set_num_threads(1)
        self.stats = dict(
            calls=0, seconds=0., max_output_rank=1, samples=0,
            gaussian_columns=0, construction_samples=0, failures=0,
            summands=0, max_summands=0, validation_tests=0,
            failed_validation_tests=0, basis_expansions=0, zero_returns=0,
            max_sample_entries=0, max_intermediate_entries=0,
            assembled_product_cores=False, assembled_sum_cores=False,
            norm_policy="shared_KRP_whole_sum_estimate",
            validation_policy="fresh_independent_KRP_empirical",
            certified_probability_bound=False,
            output_gauge="right_canonical", deterministic_rounding_fallbacks=0)
        self.last_info = {}

    @staticmethod
    def _fingerprint(g):
        return (g.data_ptr(), tuple(g.shape), tuple(g.stride()))

    def _validate(self, terms):
        terms = list(terms)
        if not terms:
            raise ValueError("At least one product term is required.")
        merged, output_shape = {}, None
        for op, vector, weight in terms:
            weight = float(weight)
            if not math.isfinite(weight):
                raise ValueError("Weights must be finite.")
            gs = tuple(vector.cores)
            if not gs:
                raise ValueError("An input TT must have at least one core.")
            left = 1
            for g in gs:
                if (not isinstance(g, torch.Tensor) or g.ndim != 3 or
                        min(g.shape) < 1 or g.shape[0] != left or
                        g.dtype != torch.float64 or g.device.type != "cpu"):
                    raise ValueError("Input TT cores must be consistent CPU float64 cores.")
                left = g.shape[2]
            if left != 1:
                raise ValueError("The input TT must have unit boundary ranks.")
            hs = None if op is None else tuple(op.cores if hasattr(op, "cores") else op)
            if hs is None:
                shape = tuple(g.shape[1] for g in gs)
            else:
                if len(hs) != len(gs):
                    raise ValueError("MPO and TT orders differ.")
                left, shape = 1, []
                for h, g in zip(hs, gs):
                    if (not isinstance(h, torch.Tensor) or h.ndim != 4 or
                            min(h.shape) < 1 or h.shape[0] != left or
                            h.shape[2] != g.shape[1] or
                            h.dtype != torch.float64 or h.device.type != "cpu"):
                        raise ValueError("MPO cores must have layout (D_left,out,in,D_right).")
                    left = h.shape[3]
                    shape.append(h.shape[1])
                if left != 1:
                    raise ValueError("The MPO must have unit boundary ranks.")
                shape = tuple(shape)
            if output_shape is None:
                output_shape = shape
            if shape != output_shape:
                raise ValueError("All product terms must have identical output shapes.")
            key = (None if hs is None else tuple(map(self._fingerprint, hs)),
                   tuple(map(self._fingerprint, gs)))
            if key in merged:
                merged[key][2] += weight
            else:
                merged[key] = [hs, gs, weight]
        active = [tuple(t) for t in merged.values() if t[2] != 0.]
        if any(not math.isfinite(t[2]) for t in active):
            raise ValueError("Merged weights overflowed.")
        return active, output_shape

    def _observe(self, *arrays):
        for value in arrays:
            self.stats["max_intermediate_entries"] = max(
                self.stats["max_intermediate_entries"], value.numel())

    def _factors(self, shape, width):
        # samples counts product-state columns; gaussian_columns also counts modes.
        self.stats["samples"] += width
        self.stats["gaussian_columns"] += len(shape) * width
        return [torch.randn((n, width), dtype=torch.float64,
                            generator=self.generator) for n in shape]

    def _prefix_step(self, c, h, g, omega):
        if h is None:
            z = torch.einsum("ka,atr->ktr", c[:, 0, :], g)
            result = torch.einsum("ktr,tk->kr", z, omega).unsqueeze(1)
            self._observe(z, result)
            return result
        # The contraction order keeps the random column dimension separate.
        z = torch.einsum("kba,atr->kbtr", c, g)
        z2 = torch.einsum("kbtr,bstc->kscr", z, h)
        result = torch.einsum("kscr,sk->kcr", z2, omega)
        self._observe(z, z2, result)
        return result

    def _prefixes(self, terms, factors, width, keep_all=False):
        answer = []
        for hs, gs, _ in terms:
            c = gs[0].new_ones((width, 1, 1))
            cached = [c]
            for j, omega in enumerate(factors):
                c = self._prefix_step(c, None if hs is None else hs[j], gs[j], omega)
                if keep_all:
                    cached.append(c)
            answer.append(cached if keep_all else c)
        return answer

    def _sample(self, terms, prefixes, rights, j):
        total = None
        for (hs, gs, weight), c, right in zip(terms, prefixes, rights):
            g = gs[j]
            if hs is None:
                z = torch.einsum("ka,atr->ktr", c[:, 0, :], g)
                value = torch.einsum("ktr,rq->ktq", z, right[:, 0, :])
                self._observe(z, value)
            else:
                z = torch.einsum("kba,atr->kbtr", c, g)
                z2 = torch.einsum("kbtr,bstc->kscr", z, hs[j])
                value = torch.einsum("kscr,rcq->ksq", z2, right)
                self._observe(z, z2, value)
            # Weight once in the sum, never once per physical site.
            if total is None:
                total = value * weight
            else:
                total.add_(value, alpha=weight)
        sample = total.permute(1, 2, 0).reshape(-1, total.shape[0])
        if not torch.isfinite(sample).all():
            raise SRCFailure("Nonfinite SRC sample.")
        self.stats["max_sample_entries"] = max(self.stats["max_sample_entries"], sample.numel())
        return sample

    def _right_step(self, hs, gs, right, eta, j):
        if hs is None:
            z = torch.einsum("atr,rq->atq", gs[j], right[:, 0, :])
            result = torch.einsum("atq,ptq->ap", z, eta).unsqueeze(1)
            self._observe(z, result)
            return result
        z = torch.einsum("atr,rcq->atcq", gs[j], right)
        z2 = torch.einsum("bstc,atcq->absq", hs[j], z)
        result = torch.einsum("absq,psq->abp", z2, eta)
        self._observe(z, z2, result)
        return result

    @staticmethod
    def _residual(sample, q):
        if q.shape[1]:
            sample = sample - q @ (q.T @ sample)
            sample = sample - q @ (q.T @ sample)
        return sample

    @staticmethod
    def _sample_basis(sample, available):
        if available < 1 or not torch.count_nonzero(sample):
            return sample.new_empty((sample.shape[0], 0))
        q, r = torch.linalg.qr(sample, mode="reduced")
        u, sigma, _ = torch.linalg.svd(r, full_matrices=False)
        if not sigma.numel() or float(sigma[0]) == 0.:
            return sample.new_empty((sample.shape[0], 0))
        floor = 8 * torch.finfo(sample.dtype).eps * max(sample.shape) * sigma[0]
        rank = min(int(torch.count_nonzero(sigma > floor)), available)
        return q @ u[:, :rank]

    def _zero(self, shape):
        self.stats["zero_returns"] += 1
        cores = [torch.zeros((1, n, 1), dtype=torch.float64) for n in shape]
        # Put the zero entirely in the first core; preserve right canonical form.
        for g in cores[1:]:
            g[0, 0, 0] = 1.
        self.last_info = dict(zero=True, ranks=[1] * (len(shape) - 1),
                              certified_probability_bound=False)
        return self.core.TTN(cores)

    @torch.no_grad()
    def sum_products(self, terms, eps):
        """Compress sum(weight * MPO @ TT); ``None`` denotes an identity MPO.

        The result is right canonical except for its first core.  Raises
        SRCFailure rather than accepting an unmet local test at the rank cap.
        No input TT or MPO core is modified.
        """
        started = time.perf_counter()
        self.stats["calls"] += 1
        try:
            eps = float(eps)
            if not math.isfinite(eps) or eps <= 0.:
                raise ValueError("eps must be finite and strictly positive.")
            active, shape = self._validate(terms)
            self.stats["summands"] += len(active)
            self.stats["max_summands"] = max(self.stats["max_summands"], len(active))
            if not active:
                return self._zero(shape)
            d = len(shape)
            rights = [gs[0].new_ones((1, 1, 1)) for _, gs, _ in active]
            if d == 1:
                lefts = [gs[0].new_ones((1, 1, 1)) for _, gs, _ in active]
                result = self._sample(active, lefts, rights, 0).reshape(1, shape[0], 1)
                self.last_info = dict(ranks=[], exact_one_site=True,
                                      certified_probability_bound=False)
                return self.core.TTN([result])

            width = max(self.initial_block, self.validation_samples)
            self.stats["construction_samples"] += width
            factors = self._factors(shape[:-1], width)
            cached = self._prefixes(active, factors, width, keep_all=True)
            last_prefix = [cs[-1] for cs in cached]
            norm_sample = self._sample(active, last_prefix, rights, d - 1)
            nrm = float(torch.linalg.vector_norm(norm_sample)) / math.sqrt(width)
            if nrm == 0.:
                fresh = self._factors(shape[:-1], width)
                norm_sample = self._sample(active, self._prefixes(active, fresh, width), rights, d - 1)
                nrm = float(torch.linalg.vector_norm(norm_sample)) / math.sqrt(width)
                if nrm == 0.:
                    return self._zero(shape)
            if not math.isfinite(nrm):
                raise SRCFailure("Nonfinite whole-sum norm estimate.")
            threshold = self.safety_factor * eps * nrm / math.sqrt(d - 1)
            output, estimates, checks = [None] * d, [], []
            for j in range(d - 1, 0, -1):
                right_rank = rights[0].shape[2]
                sample = self._sample(active, [cs[j] for cs in cached], rights, j)
                interface = sum(gs[j].shape[0] * (1 if hs is None else hs[j].shape[0])
                                for hs, gs, _ in active)
                cap = min(sample.shape[0], math.prod(shape[:j]), interface)
                if self.max_rank is not None:
                    cap = min(cap, self.max_rank)
                q = self._sample_basis(sample[:, :self.initial_block], cap)
                no_progress, attempts = 0, 0
                while True:
                    attempts += 1
                    self.stats["validation_tests"] += 1
                    fresh = self._factors(shape[:j], self.validation_samples)
                    prefixes = self._prefixes(active, fresh, self.validation_samples)
                    val = self._sample(active, prefixes, rights, j)
                    residual = self._residual(val, q)
                    estimate = float(torch.linalg.vector_norm(residual)) / math.sqrt(self.validation_samples)
                    if not math.isfinite(estimate):
                        raise SRCFailure(f"Nonfinite validation estimate at site {j}.")
                    if estimate <= threshold:
                        estimates.append(estimate)
                        checks.append(attempts)
                        break
                    self.stats["failed_validation_tests"] += 1
                    if q.shape[1] >= cap:
                        raise SRCFailure(f"SRC rank cap at site {j}: rank={cap}, "
                                         f"estimated error={estimate:.4e}, threshold={threshold:.4e}.")
                    available = min(self.increment, cap - q.shape[1])
                    new = self._sample_basis(residual, available)
                    new = self._sample_basis(self._residual(new, q), available)
                    if not new.shape[1]:
                        no_progress += 1
                        if no_progress >= 3:
                            raise SRCFailure(f"SRC basis expansion stagnated at site {j}.")
                        continue
                    no_progress = 0
                    q = torch.cat((q, new), dim=1)
                    self.stats["basis_expansions"] += 1
                if not q.shape[1]:
                    return self._zero(shape)
                eta = q.T.reshape(q.shape[1], shape[j], right_rank).contiguous()
                output[j] = eta
                rights = [self._right_step(hs, gs, right, eta, j)
                          for (hs, gs, _), right in zip(active, rights)]
            first_prefixes = [gs[0].new_ones((1, 1, 1)) for _, gs, _ in active]
            output[0] = self._sample(active, first_prefixes, rights, 0).reshape(
                1, shape[0], rights[0].shape[2]).contiguous()
            ranks = [int(g.shape[2]) for g in output[:-1]]
            self.stats["max_output_rank"] = max(self.stats["max_output_rank"], max(ranks, default=1))
            self.last_info = dict(
                input_norm_estimate=nrm, local_threshold=threshold,
                local_residual_estimates=list(reversed(estimates)),
                validation_attempts_by_site=list(reversed(checks)), ranks=ranks,
                output_gauge="right_canonical", certified_probability_bound=False,
                validation_policy="fresh_independent_KRP_empirical")
            return self.core.TTN(output)
        except Exception:
            self.stats["failures"] += 1
            raise
        finally:
            self.stats["seconds"] += time.perf_counter() - started
