"""Predictive KRP rounding for TT sums. Uses FP64 on the input device.

The sampled right contractions are shared by the summands. Each split gets
disjoint pilot and validation columns. A prefix of a sampled QR basis is
chosen on pilot data; an independent probe checks the prefix. A rejected full user limit is retained and logged.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch


class RandomRoundFailure(RuntimeError):
    pass


class KRPRounder:
    def __init__(self, core, seed, initial_block=32, increment=32,
                 validation_samples=16, max_rank=None, safety_factor=0.5):
        self.core = core
        self.seed = int(seed)
        self.initial_block = int(initial_block)
        self.increment = int(increment)
        self.validation_samples = int(validation_samples)
        self.max_rank = None if max_rank is None else int(max_rank)
        self.safety_factor = float(safety_factor)
        if min(self.initial_block, self.increment, self.validation_samples) < 1:
            raise ValueError("Positive sample sizes required")
        if self.max_rank is not None and self.max_rank < 1:
            raise ValueError("Invalid rank cap")
        if not 0 < self.safety_factor <= 1:
            raise ValueError("Invalid safety factor")
        self.generator = None
        self.previous = {}
        self.last_info = {}
        self.stats = dict(calls=0, single_calls=0, sum_calls=0, summands=0,
                          gaussian_columns=0, validation_tests=0, failed_validation_tests=0,
                          basis_expansions=0, failures=0, zero_returns=0, max_output_rank=1,
                          max_summands=0, max_sample_entries=0, seconds=0.,
                          norm_policy='shared_KRP_estimate',
                          validation_policy='disjoint_pilot_and_fresh_KRP_validation',
                          safety_factor=self.safety_factor, deterministic_rounding_fallbacks=0,
                          initial_block=self.initial_block, increment=self.increment,
                          probe_columns=self.validation_samples, predicted_splits=0,
                          factor_batches=0, qr_calls=0, rank_transfers=0,
                          at_limit_calls=0, at_limit_splits=0, forced_splits=0, forced_calls=0, max_forced_ratio=0.,
                          forced_by_split={}, first_forced_call=None,
                          cap_policy='retain_full_prefix_at_user_limit')

    def round(self, x, eps):
        self.stats['single_calls'] += 1
        return self._timed_sum([x], [1.], float(eps))

    def sum_round(self, tensors, weights, eps):
        self.stats['sum_calls'] += 1
        return self._timed_sum(list(tensors), list(weights), float(eps))

    def _timed_sum(self, tensors, weights, eps):
        start = time.perf_counter()
        self.stats['calls'] += 1
        try:
            out = self._sum_round(tensors, weights, eps)
            self.stats['max_output_rank'] = max(self.stats['max_output_rank'], *out.ranks, 1)
            return out
        except Exception:
            self.stats['failures'] += 1
            raise
        finally:
            self.stats['seconds'] += time.perf_counter() - start

    def _zero(self, x):
        self.stats['zero_returns'] += 1
        gs = [g.new_ones((1, g.shape[1], 1)) for g in x.cores]
        gs[0].zero_()
        return self.core.TTN(gs)

    def _tails(self, xs, start, width, only_first=False):
        """One Gaussian draw and one right sweep per term, with no full KRP."""
        x = xs[0]
        sizes = tuple(x.shape[start:])
        self.stats['factor_batches'] += 1
        self.stats['gaussian_columns'] += len(sizes)*width
        factors = torch.randn((sum(sizes), width), device=x.device, dtype=x.dtype,
                              generator=self.generator).split(sizes)
        tails = [[] for _ in sizes]
        for term in xs:
            h = term.cores[-1]
            w = h.reshape(h.shape[0], -1) @ factors[-1]
            if not only_first or len(sizes) == 1:
                tails[-1].append(w)
            for i in range(len(sizes)-2, -1, -1):
                h = term.cores[start+i]
                krp = (factors[i][:, None, :] * w[None, :, :]).reshape(-1, width)
                w = h.reshape(h.shape[0], -1) @ krp
                if not only_first or i == 0:
                    tails[i].append(w)
        return [torch.cat(t, dim=0) for t in tails if t]

    def _prefix(self, sample, checks, threshold, force_full=False):
        # A single QR replaces a sequence of small QR/SVD pairs. For each
        # prefix measure the remainder explicitly to avoid loss of digits
        # in the difference of nearly equal squared norms at eps=1e-8.
        self.stats['qr_calls'] += 1
        self.stats['validation_tests'] += 1
        self.stats['max_sample_entries'] = max(self.stats['max_sample_entries'], sample.numel())
        q = torch.linalg.qr(sample, mode='reduced').Q
        c = q.T @ checks
        remainder = torch.addmm(checks, q, c, alpha=-1.)
        v = self.validation_samples
        row_energies = c.view(c.shape[0], 2, v).square().sum(dim=2)
        outside = remainder.reshape(-1, 2, v).square().sum(dim=(0, 2), keepdim=False)
        # Move only two short vectors of squared norms once per split.
        energies = torch.cat((row_energies, outside[None, :]), 0).cpu().numpy()
        self.stats['rank_transfers'] += 1
        tails = np.cumsum(energies[:0:-1], axis=0)[::-1]
        if not np.isfinite(tails).all():
            raise RandomRoundFailure('Non-finite KRP residual')
        # The pilot alone chooses the rank. The second sample tests this
        # choice exactly once. A retry draws entirely new probes.
        candidates = np.flatnonzero(tails[:, 0] <= v * (0.45*threshold)**2)
        rank = q.shape[1] if force_full or not candidates.size else int(candidates[0])+1
        estimate = math.sqrt(float(tails[rank-1, 1])/v)
        return q[:, :rank], estimate

    def _sum_round(self, tensors, weights, eps):
        if not tensors or len(tensors) != len(weights) or not math.isfinite(eps) or eps <= 0:
            raise ValueError('Invalid weighted sum or tolerance')
        x = tensors[0]
        if x.dtype != torch.float64:
            raise ValueError('FP64 required')
        if self.generator is None or self.generator.device != x.device:
            self.generator = torch.Generator(device=x.device).manual_seed(self.seed)
            self.stats['generator_device'] = str(self.generator.device)
        merged = {}
        for t, a in zip(tensors, weights):
            if t.shape != x.shape or t.device != x.device or t.dtype != x.dtype:
                raise ValueError('Incompatible TT summands')
            if not math.isfinite(float(a)):
                raise ValueError('Nonfinite sum coefficient')
            key = tuple((g.data_ptr(), tuple(g.shape), tuple(g.stride())) for g in t.cores)
            if key in merged:
                merged[key][1] += float(a)
            else:
                merged[key] = [t, float(a)]
        terms = [(t, a) for t, a in merged.values() if a != 0.]
        if not terms:
            return self._zero(x)
        xs = [t for t, _ in terms]
        self.stats['summands'] += len(xs)
        self.stats['max_summands'] = max(self.stats['max_summands'], len(xs))
        if x.d == 1:
            return self.core.TTN([sum(a*t.cores[0] for t, a in terms)])

        shape = tuple(x.shape)
        prev = self.previous.get(shape)
        if prev is not None:
            self.stats['predicted_splits'] += x.d-1
        # Limit the pooled width by the geometric rank limits. Previous
        # accepted ranks are separate for the basis and solution rounders.
        limits, widths = [], []
        for k in range(x.d-1):
            cap = min(math.prod(shape[:k+1]), math.prod(shape[k+1:]),
                      sum(t.cores[k].shape[2] for t in xs))
            if self.max_rank is not None:
                cap = min(cap, self.max_rank)
            guess = self.initial_block
            if prev is not None:
                guess = max(guess, 16*((prev[k]+16+15)//16))
            limits.append(cap)
            widths.append(min(guess, cap))
        v = self.validation_samples
        train = max(v, max(widths))
        # Disjoint columns for each bond's rank selection and acceptance.
        pool = self._tails(xs, 1, train + (x.d-1)*2*v)
        z = torch.cat([t.cores[0].reshape(shape[0], -1)*a for t, a in terms], 1)
        initial = z @ pool[0][:, :train]
        nrm = float(torch.linalg.vector_norm(initial))/math.sqrt(train)
        if not math.isfinite(nrm):
            raise RandomRoundFailure('Nonfinite input norm estimate')
        if nrm == 0.:
            nrm = float(torch.linalg.vector_norm(z @ self._tails(xs, 1, v, True)[0]))/math.sqrt(v)
            if nrm == 0.:
                return self._zero(x)
            if not math.isfinite(nrm):
                raise RandomRoundFailure('Nonfinite input norm estimate')
        threshold = self.safety_factor * eps * nrm / math.sqrt(x.d-1)
        cores, estimates, ranks = [], [], []
        forced = []
        left_rank = 1
        for k, n in enumerate(shape[:-1]):
            if k:
                z = torch.cat([(l @ t.cores[k].reshape(l.shape[1], -1)).reshape(left_rank*n,-1)
                               for l, t in zip(lefts, xs)], 1)
            cap = min(z.shape[0], limits[k])
            width = min(widths[k], cap)
            off = train + k*2*v
            sample = initial[:, :width] if k == 0 else z @ pool[k][:, :width]
            checks = z @ pool[k][:, off:off+2*v]
            retries = 0
            while True:
                q, estimate = self._prefix(sample, checks, threshold, force_full=(retries>0))
                if estimate <= threshold:
                    break
                self.stats['failed_validation_tests'] += 1
                if width == cap and q.shape[1] == cap:
                    if self.max_rank != cap:
                        self.stats['natural_cap_failures']=self.stats.get('natural_cap_failures',0)+1
                        self.stats['last_natural_cap']=cap
                        self.stats['max_natural_ratio']=max(self.stats.get('max_natural_ratio',0.),estimate/max(1.e-300,threshold))
                    if not (math.isfinite(estimate) and 0. < threshold < estimate
                            and math.isfinite(estimate / threshold)):
                        raise RandomRoundFailure('Invalid capped KRP error estimate')
                    # Keep q in full. The usual projection below propagates
                    # q.T @ z into the next site without another random draw.
                    st = self.stats
                    if not forced:
                        st['forced_calls'] += 1
                        if st['first_forced_call'] is None:
                            st['first_forced_call'] = st['calls']
                    st['forced_splits'] += 1
                    st['max_forced_ratio'] = max(st['max_forced_ratio'], estimate / threshold)
                    counts = st['forced_by_split']
                    bond = str(k+1)
                    counts[bond] = counts.get(bond, 0) + 1
                    forced.append(k+1)
                    break
                # At the cap a rejected *shorter* prefix can still be
                # retried with all columns and a new validation sample.
                add = min(self.increment, cap-width)
                fresh = z @ self._tails(xs, k+1, add+2*v, True)[0]
                if add:
                    sample = torch.cat((sample, fresh[:, :add]), 1)
                    width += add
                    self.stats['basis_expansions'] += 1
                checks = fresh[:, add:]
                retries += 1
            rank = q.shape[1]
            cores.append(q.reshape(left_rank, n, rank).contiguous())
            projected = q.T @ z
            lefts = projected.split([t.cores[k].shape[2] for t in xs], dim=1)
            ranks.append(rank)
            estimates.append(estimate)
            left_rank = rank
        final = projected @ torch.cat([t.cores[-1].reshape(-1,shape[-1]) for t in xs], 0)
        cores.append(final.reshape(left_rank, shape[-1], 1))
        hits = sum(r == self.max_rank for r in ranks)
        self.stats['at_limit_calls'] += int(bool(hits))
        self.stats['at_limit_splits'] += hits
        self.previous[shape] = ranks
        self.last_info = dict(input_norm_estimate=nrm, local_threshold=threshold,
                              local_residual_estimates=estimates, ranks=ranks,
                              forced_bonds=forced, all_splits_validated=not forced,
                              certified_probability_bound=False)
        return self.core.TTN(cores)
