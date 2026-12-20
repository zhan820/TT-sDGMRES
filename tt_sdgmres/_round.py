"""History-based randomized TT rounding for a weighted sum of TT vectors."""

import math

import torch


def _exact_basis(z, xs, start, cap):
    """At natural rank, retain the full column space despite cancellation."""
    if min(z.shape) > cap:
        # The remaining modes have product cap. Their interface is small
        # enough to factor directly, even if the sum has many terms.
        suffixes = []
        for x in xs:
            h = x[-1].squeeze(-1)
            for g in reversed(x[start:-1]):
                h = (g.reshape(-1, g.shape[2]) @ h).reshape(g.shape[0], -1)
            suffixes.append(h)
        right = torch.linalg.qr(torch.cat(suffixes), mode="reduced").Q
        z = z @ right
    return torch.linalg.qr(z, mode="reduced").Q


class Rounder:
    """Use a separate instance for the Arnoldi basis and for reconstruction.

    At each bond the previous accepted rank predicts the initial sample
    width. A pilot selects a QR prefix and a disjoint sample tests it.
    Validation is an error estimate. A failed test at the requested rank
    cap retains the full prefix and increments the forced truncation counts.
    """

    _block = 32
    _probes = 16

    def __init__(self, rank_cap, seed):
        if rank_cap < 1:
            raise ValueError("rank_cap must be positive")
        self.rank_cap = int(rank_cap)
        self.seed = int(seed)
        self.generator = None
        self.previous = {}
        self.stats = dict(calls=0, predicted_splits=0, basis_expansions=0,
                          validation_tests=0, failed_validation_tests=0,
                          forced_calls=0, forced_splits=0, exact_splits=0, zero_returns=0,
                          max_output_rank=1)

    def _zero(self, x):
        self.stats["zero_returns"] += 1
        cores = [g.new_ones((1, g.shape[1], 1)) for g in x]
        cores[0].zero_()
        return tuple(cores)

    def _tails(self, xs, start, width, first_only=False):
        """Contract shared Gaussian factors from the right, one TT at a time."""
        sizes = [g.shape[1] for g in xs[0][start:]]
        ref = xs[0][0]
        factors = torch.randn(sum(sizes), width, generator=self.generator,
                              device=ref.device, dtype=ref.dtype).split(sizes)
        tails = [[] for _ in range(1 if first_only else len(sizes))]
        for x in xs:
            w = None
            for i in reversed(range(len(sizes))):
                g = x[start + i]
                if w is None:
                    sketch = factors[i]
                else:
                    sketch = (factors[i][:, None, :] * w[None, :, :]).reshape(-1, width)
                w = g.reshape(g.shape[0], -1) @ sketch
                if not first_only or i == 0:
                    tails[i].append(w)
        return [torch.cat(parts, dim=0) for parts in tails]

    def _prefix(self, sample, checks, threshold, retry):
        """Choose the rank using the pilot only. A retry tests the whole QR."""
        self.stats["validation_tests"] += 1
        v = self._probes
        q = torch.linalg.qr(sample, mode="reduced").Q
        c = q.T @ checks
        # Form the residual explicitly to avoid subtracting close norm squares.
        residual = torch.addmm(checks, q, c, alpha=-1.0)
        inside = c.reshape(-1, 2, v).square().sum(dim=2)
        outside = residual.reshape(-1, 2, v).square().sum(dim=(0, 2))
        energies = torch.cat((inside[1:], outside[None, :]))
        tails = energies.flip(0).cumsum(dim=0).flip(0).tolist()
        rank = q.shape[1]
        if not retry:
            cutoff = v * (0.45 * threshold) ** 2
            rank = next((i for i, (pilot, _) in enumerate(tails, 1) if pilot <= cutoff), rank)
        estimate = math.sqrt(tails[rank - 1][1] / v)
        if not math.isfinite(estimate):
            raise FloatingPointError("Nonfinite TT rounding error estimate")
        return q[:, :rank], estimate

    @torch.no_grad()
    def sum_round(self, vectors, coeffs, eps):
        """Return a TT approximation to sum(c*x for c, x in zip(coeffs, vectors))."""
        if not vectors or len(vectors) != len(coeffs) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("Invalid weighted TT sum or tolerance")
        self.stats["calls"] += 1
        x = vectors[0]
        shape = tuple(g.shape[1] for g in x)
        d = len(shape)
        device = x[0].device
        if self.generator is None or self.generator.device != device:
            self.generator = torch.Generator(device=device).manual_seed(self.seed)

        # Cancel repeated terms before estimating the scale of the sum.
        merged = {}
        for t, a in zip(vectors, coeffs):
            if not math.isfinite(a) or tuple(g.shape[1] for g in t) != shape:
                raise ValueError("Incompatible summands or nonfinite coefficient")
            key = tuple((g.data_ptr(), g.shape, g.stride()) for g in t)
            merged[key] = (t, merged.get(key, (t, 0.0))[1] + float(a))
        terms = [(t, a) for t, a in merged.values() if a != 0.0]
        if not terms:
            return self._zero(x)
        if d == 1:
            return (sum(a * t[0] for t, a in terms),)
        xs = [t for t, _ in terms]
        prev = self.previous.get(shape)
        if prev is not None:
            self.stats["predicted_splits"] += d - 1
        limits, widths = [], []
        for k in range(d - 1):
            cap = min(self.rank_cap, math.prod(shape[:k + 1]), math.prod(shape[k + 1:]),
                      sum(t[k].shape[2] for t in xs))
            guess = self._block
            if prev is not None:
                # Add 16 columns of headroom and round up to a multiple of 16.
                guess = max(guess, 16 * ((prev[k] + 31) // 16))
            limits.append(cap)
            widths.append(min(guess, cap))

        v = self._probes
        train = max(v, max(widths))
        pool = self._tails(xs, 1, train + (d - 1) * 2 * v)
        z = torch.cat([t[0].reshape(shape[0], -1) * a for t, a in terms], dim=1)
        initial = z @ pool[0][:, :train]
        norm = torch.linalg.vector_norm
        signal, bound = torch.stack((norm(initial), norm(z) * norm(pool[0][:, :train]))).tolist()
        scale = signal / math.sqrt(train)
        if signal <= 16 * torch.finfo(initial.dtype).eps * bound:
            # A fused matrix product can leave roundoff after exact cancellation.
            # Re-evaluate independent probes term by term before returning zero.
            fresh = self._tails(xs, 1, v, first_only=True)[0]
            parts = fresh.split([t[0].shape[2] for t in xs], dim=0)
            probe = sum(a * (t[0].reshape(shape[0], -1) @ block)
                        for (t, a), block in zip(terms, parts))
            scale = float(norm(probe)) / math.sqrt(v)
            if scale == 0.0:
                return self._zero(x)
        if not math.isfinite(scale):
            raise FloatingPointError("Nonfinite TT sum norm estimate")
        threshold = 0.5 * eps * scale / math.sqrt(d - 1)
        cores, ranks = [], []
        left_rank = 1
        forced = False
        for k, n in enumerate(shape[:-1]):
            if k:
                # Propagate the projected blocks separately. No block diagonal
                # core for the full sum is ever assembled.
                z = torch.cat([(left @ t[k].reshape(left.shape[1], -1)).reshape(left_rank * n, -1)
                               for left, t in zip(lefts, xs)], dim=1)
            cap = min(z.shape[0], limits[k])
            width = min(widths[k], cap)
            offset = train + k * 2 * v
            sample = initial[:, :width] if k == 0 else z @ pool[k][:, :width]
            checks = z @ pool[k][:, offset:offset + 2 * v]
            retry = False
            while True:
                q, estimate = self._prefix(sample, checks, threshold, retry)
                if estimate <= threshold:
                    break
                self.stats["failed_validation_tests"] += 1
                if q.shape[1] == cap:
                    if cap != self.rank_cap:
                        q = _exact_basis(z, xs, k + 1, cap)
                        self.stats["exact_splits"] += 1
                        break
                    self.stats["forced_calls"] += int(not forced)
                    self.stats["forced_splits"] += 1
                    forced = True
                    break
                # A rejected short prefix at full width still gets a fresh test.
                add = min(self._block, cap - width)
                fresh = z @ self._tails(xs, k + 1, add + 2 * v, first_only=True)[0]
                if add:
                    sample = torch.cat((sample, fresh[:, :add]), dim=1)
                    width += add
                    self.stats["basis_expansions"] += 1
                checks = fresh[:, add:]
                retry = True
            rank = q.shape[1]
            cores.append(q.reshape(left_rank, n, rank).contiguous())
            projected = q.T @ z
            lefts = projected.split([t[k].shape[2] for t in xs], dim=1)
            ranks.append(rank)
            left_rank = rank
        final = projected @ torch.cat([t[-1].reshape(-1, shape[-1]) for t in xs], dim=0)
        cores.append(final.reshape(left_rank, shape[-1], 1))
        self.previous[shape] = ranks
        self.stats["max_output_rank"] = max(self.stats["max_output_rank"], *ranks)
        return tuple(cores)
