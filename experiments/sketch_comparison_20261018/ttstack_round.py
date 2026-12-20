"""Adaptive TT rounding with shared-core TTStack random samples.

This changes the random sampling in ``KRPRounder`` while retaining its
orthogonalization, independent empirical residual tests, and explicit failure
semantics.  It never calls a deterministic TT-rounding fallback.

For a requested sample width ``w``, generate ``ceil(w/R)`` independent TT
blocks, with every internal/output rank equal to ``R`` and core entries of
variance ``1/R``.  The R columns within a block share the downstream random
cores; these are genuine TTStack samples, not independent rank-one columns.
The last block may contribute only part of its output columns.

Each suffix interface has row second moment I/R.  Its contraction is therefore
multiplied by sqrt(R), without TTStack's final 1/sqrt(P) factor.  Consequently
the inherited estimator ||M Omega||_F/sqrt(w) remains unbiased in squared norm.
Columns within a block are correlated, so empirical validation is not a
certified probability bound.  Fresh random blocks are used at every test.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import torch


_BASE_NAME = "_ttstack_round_krp_baseline"
if _BASE_NAME in sys.modules:
    _base = sys.modules[_BASE_NAME]
else:
    _source = (Path(__file__).resolve().parents[1]
               / "rounding_comparison_20261016" / "random_round.py")
    _spec = importlib.util.spec_from_file_location(_BASE_NAME, _source)
    if _spec is None or _spec.loader is None:
        raise ImportError(f"Cannot load adaptive rounding implementation: {_source}")
    _base = importlib.util.module_from_spec(_spec)
    sys.modules[_BASE_NAME] = _base
    _spec.loader.exec_module(_base)

RandomRoundFailure = _base.RandomRoundFailure


class _TTStackFactors:
    """One independent draw, including all needed suffix interfaces."""

    __slots__ = ("cores", "start", "width", "rank", "blocks")

    def __init__(self, cores, start, width, rank, blocks):
        self.cores = cores
        self.start = start
        self.width = width
        self.rank = rank
        self.blocks = blocks


class TTStackRounder(_base.KRPRounder):
    """Drop-in adaptive rounder using TTStack sampling internally.

    ``block_rank=1`` recovers the original Gaussian Khatri--Rao distribution
    and random-number ordering.  Default sample widths 8/16 support both
    ``block_rank=4`` and ``block_rank=8`` without partial blocks.
    """

    def __init__(self, core, seed, initial_block=8, increment=8,
                 validation_samples=16, max_rank=None, safety_factor=0.5,
                 block_rank=4):
        self.block_rank = int(block_rank)
        if self.block_rank < 1:
            raise ValueError("block_rank must be positive.")
        super().__init__(core, seed, initial_block, increment,
                         validation_samples, max_rank, safety_factor)
        self.stats.update({
            "sampler": "TTStack",
            "block_rank": self.block_rank,
            "norm_policy": "shared_TTStack_unit_second_moment_estimate",
            "validation_policy": "fresh_independent_TTStack_empirical",
            "ttstack_blocks": 0,
            "ttstack_random_entries": 0,
            "max_random_entries": 0,
            "correlated_columns_within_block": self.block_rank > 1,
        })

    def _factors(self, shape, start, width):
        """Generate independent TTStack blocks without ambient expansion."""
        width, start = int(width), int(start)
        if width < 1 or not 0 <= start < len(shape):
            raise ValueError("Invalid TTStack suffix or sample width.")
        rank = self.block_rank
        blocks = (width + rank - 1) // rank
        sigma = rank ** -0.5
        cores = {}
        for k in range(start, len(shape)):
            if rank == 1:
                # Match the old KRP draw ordering exactly, for an end-to-end
                # R=1 regression check with the same generator seed.
                factor = torch.randn((shape[k], width), dtype=torch.float64,
                                     generator=self.generator)
                cores[k] = factor.T.reshape(blocks, 1, shape[k], 1).contiguous()
            else:
                right = rank if k + 1 < len(shape) else 1
                cores[k] = torch.randn(
                    (blocks, rank, shape[k], right), dtype=torch.float64,
                    generator=self.generator) * sigma
        entries = sum(g.numel() for g in cores.values())
        self.stats["gaussian_columns"] += (len(shape) - start) * width
        self.stats["ttstack_blocks"] += blocks
        self.stats["ttstack_random_entries"] += entries
        self.stats["max_random_entries"] = max(
            self.stats["max_random_entries"], entries)
        return _TTStackFactors(cores, start, width, rank, blocks)

    @staticmethod
    def _tails(tensors, factors, start, width):
        """Unit-second-moment TTStack suffix contractions for every summand."""
        if start != factors.start or width != factors.width:
            raise ValueError("TTStack sample descriptor does not match request.")
        p, rank = factors.blocks, factors.rank
        scale = math.sqrt(rank)
        result = []
        for x in tensors:
            environment = x.cores[-1].new_ones((p, 1, 1))
            tails = {}
            for k in range(x.d - 1, start - 1, -1):
                g = x.cores[k]
                random_core = factors.cores[k]
                left, n, right = g.shape
                random_right = random_core.shape[3]
                # environment[p, random_right, input_right]; no full tensor,
                # block-diagonal formal sum, or dense random matrix appears.
                partial = torch.mm(
                    g.reshape(left * n, right),
                    environment.reshape(p * random_right, right).T)
                partial = partial.reshape(left, n, p, random_right)
                partial = partial.permute(2, 1, 3, 0).reshape(
                    p, n * random_right, left)
                environment = torch.bmm(
                    random_core.reshape(p, rank, n * random_right), partial)
                # Scale the stored interface, never the recursion.  Applying
                # sqrt(R) in each recursion would incorrectly accumulate it.
                tails[k] = (environment.permute(2, 0, 1)
                            .reshape(left, p * rank)[:, :width] * scale)
            result.append(tails)
        return result

    def _sum_round(self, tensors, weights, eps):
        try:
            answer = super()._sum_round(tensors, weights, eps)
        except RandomRoundFailure as error:
            raise RandomRoundFailure(str(error).replace("KRP", "TTStack")) from error
        self.last_info.update({
            "sampler": "TTStack", "block_rank": self.block_rank,
            "correlated_columns_within_block": self.block_rank > 1,
            "certified_probability_bound": False,
        })
        return answer


__all__ = ["TTStackRounder", "RandomRoundFailure"]
