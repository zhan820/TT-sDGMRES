"""Nested orthogonal TTStack and Gaussian KR maps on CPU float64.

Increasing TTStack's block count preserves every old random core exactly.
Each block uses its own reproducible RNG stream, so the final map does not
depend on how many growth stages were used.  Vector application delegates
to the existing workspace-bounded TT contractions.  No ambient vectors,
sketch matrices, or operator products are assembled by this module.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import operator
from pathlib import Path

import torch


_SOURCE = Path(__file__).resolve().parents[1] / "sketch_scaling_20261018" / "bounded_sketches.py"
_SPEC = importlib.util.spec_from_file_location("_adaptive_bounded_sketches", _SOURCE)
_bounded = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_bounded)


def _positive_integer(value, name):
    try:
        integer = operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be an integer") from error
    if integer < 1:
        raise ValueError(f"{name} must be positive")
    return integer


def _block_seed(seed, block):
    """A deterministic, separate generator seed for each absolute block ID."""
    payload = f"nested-orthogonal-ttstack-v1:{seed}:{block}".encode("ascii")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def _kr_growth_seed(seed, first_row):
    payload = f"nested-gaussian-kr-growth-v1:{seed}:{first_row}".encode("ascii")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


class _OrthogonalBlockSketch(_bounded.BoundedTTStackSketch):
    """A contiguous block interval using the existing bounded apply kernel."""

    def _initialize(self, shape, ranks, cores, seed, block_start,
                    block_seeds, max_workspace_bytes):
        self.shape = tuple(shape)
        self.ranks = tuple(ranks)
        self.cores = tuple(cores)
        self.seed = int(seed)
        self.block_rank = self.ranks[0]
        self.blocks = self.cores[0].shape[0]
        self.rows = self.blocks * self.block_rank
        self.block_start = int(block_start)
        self.block_stop = self.block_start + self.blocks
        self.block_seeds = tuple(block_seeds)
        self.core_scales = tuple(math.sqrt(n * ranks[k + 1] / ranks[k])
                                 for k, n in enumerate(shape))
        self.scale = self.blocks ** -0.5
        self.storage_bytes = sum(c.numel() * c.element_size() for c in self.cores)
        self.metadata = dict(
            method="nested_otts", shape=list(self.shape), rows=self.rows,
            blocks=self.blocks, block_rank=self.block_rank, seed=self.seed,
            block_start=self.block_start, block_stop=self.block_stop,
            block_seeds=list(self.block_seeds), ranks=list(self.ranks),
            core_scales=list(self.core_scales), final_scale=self.scale,
            storage_bytes=self.storage_bytes, dtype="float64", device="cpu",
            orthogonal_cores=True, nested=True,
            random_stream="private CPU generator per absolute block; blake2b seed v1",
            row_stiefel_generation="Gaussian thin QR with diagonal-sign correction",
            definition="arXiv:2603.11009v3 Definition 3.4, Eq. (5)",
            contraction="existing bounded right-to-left TTStack mm/bmm",
        )
        self._set_budget(max_workspace_bytes)


class NestedOrthogonalTTStack(_OrthogonalBlockSketch):
    """P independent orthogonal TT blocks, with nested growth at fixed R.

    ``rows`` must be a positive multiple of ``block_rank``.  Suffix TT ranks
    are capped by local physical dimensions, as in the existing orthogonal
    TTStack implementation.  ``grow(new_rows)`` mutates this object and
    returns a sketch containing only the added blocks.  If ``old``, ``new``
    and ``delta`` denote their block counts, for any fixed input ``x``::

        S_new(x) = cat(sqrt(old/new) * S_old(x),
                       sqrt(delta/new) * S_delta(x))

    The same rescaling must be applied to every stored least-squares column,
    right-hand side, and normalization vector.  New rows require actual new
    projections of historical inputs; old samples cannot supply them.
    """

    def __init__(self, shape, rows, seed, block_rank=8,
                 max_workspace_bytes=64 * 1024**2):
        shape = tuple(_positive_integer(n, "mode size") for n in shape)
        if not shape:
            raise ValueError("shape must contain at least one positive mode size")
        rows = _positive_integer(rows, "rows")
        rank = _positive_integer(block_rank, "block_rank")
        budget = _positive_integer(max_workspace_bytes, "max_workspace_bytes")
        seed = operator.index(seed)
        if rows % rank:
            raise ValueError("rows must be divisible by block_rank")
        ranks = [1] * (len(shape) + 1)
        suffix = 1
        for k in range(len(shape) - 1, -1, -1):
            suffix *= shape[k]
            ranks[k] = min(rank, suffix)
        if rank > suffix:
            raise ValueError("orthogonal TTStack requires block_rank <= ambient dimension")
        cores, seeds = self._generate(shape, ranks, seed, 0, rows // rank)
        self._initialize(shape, ranks, cores, seed, 0, seeds, budget)
        self.metadata["growth_events"] = []

    @staticmethod
    @torch.no_grad()
    def _generate(shape, ranks, seed, begin, end):
        by_mode = [[] for _ in shape]
        seeds = tuple(_block_seed(seed, block) for block in range(begin, end))
        for block_seed in seeds:
            generator = torch.Generator(device="cpu").manual_seed(block_seed)
            for k, n in enumerate(shape):
                left, right = ranks[k], ranks[k + 1]
                gaussian = torch.randn(n * right, left, generator=generator,
                                       dtype=torch.float64)
                q, triangular = torch.linalg.qr(gaussian, mode="reduced")
                diagonal = torch.diagonal(triangular)
                signs = torch.where(diagonal < 0, -torch.ones_like(diagonal),
                                    torch.ones_like(diagonal))
                q = q * signs.unsqueeze(0)
                core = q.T.reshape(left, n, right).contiguous()
                by_mode[k].append(core * math.sqrt(n * right / left))
        return tuple(torch.stack(mode, dim=0) for mode in by_mode), seeds

    @torch.no_grad()
    def grow(self, new_rows):
        """Append independently seeded blocks and return their separate map.

        Growth is strict; equal/smaller sizes and partial blocks are rejected.
        No previous core is regenerated or modified.  The returned object
        shares the new core interval with this object and should be released
        after historical projections have been updated.
        """
        new_rows = _positive_integer(new_rows, "new_rows")
        if new_rows <= self.rows:
            raise ValueError("new_rows must be strictly greater than current rows")
        if new_rows % self.block_rank:
            raise ValueError("new_rows must be divisible by block_rank")
        old_blocks, new_blocks = self.blocks, new_rows // self.block_rank
        additions, seeds = self._generate(self.shape, self.ranks, self.seed,
                                          old_blocks, new_blocks)
        combined = tuple(torch.cat((old, added), dim=0)
                         for old, added in zip(self.cores, additions))
        events = list(self.metadata["growth_events"])
        event = dict(old_rows=self.rows, new_rows=new_rows,
                     old_blocks=old_blocks, new_blocks=new_blocks,
                     added_blocks=new_blocks - old_blocks,
                     old_output_scale=math.sqrt(old_blocks / new_blocks),
                     added_output_scale=math.sqrt((new_blocks - old_blocks) / new_blocks))
        events.append(event)
        self._initialize(self.shape, self.ranks, combined, self.seed, 0,
                         self.block_seeds + seeds, self.max_workspace_bytes)
        self.metadata["growth_events"] = events
        added = _OrthogonalBlockSketch.__new__(_OrthogonalBlockSketch)
        added._initialize(self.shape, self.ranks,
                          tuple(c[old_blocks:] for c in self.cores),
                          self.seed, old_blocks, seeds, self.max_workspace_bytes)
        added.metadata["growth_event"] = dict(event)
        return added


class GaussianKR(_bounded.BoundedKhatriRaoSketch):
    """Existing iid Gaussian Khatri--Rao map with rank-one core views.

    Factors and RNG order are unchanged from BoundedKhatriRaoSketch.  Vector
    application keeps its specialized bounded KR kernel.  The core views
    enable the same direct ``apply_operator_chain`` kernel as TTStack, with
    no duplicate factor storage and no change to the Gaussian distribution.

    ``grow`` preserves all existing factor rows and appends independently
    seeded Gaussian rows.  Its seed depends on the root seed and the starting
    row of that growth stage.  Unlike NestedOrthogonalTTStack, changing the
    initial size or growth schedule changes the resulting map; this preserves
    exact compatibility with the original KR constructor's RNG ordering.
    """

    def __init__(self, shape, rows, seed, max_workspace_bytes=64 * 1024**2):
        super().__init__(shape, rows, seed, max_workspace_bytes)
        self.seed = int(seed)
        self.blocks = self.rows
        self.block_rank = 1
        self.ranks = (1,) * (len(self.shape) + 1)
        self.block_start = 0
        self.block_stop = self.rows
        self.cores = tuple(factor[:, None, :, None] for factor in self.factors)
        self.metadata.update(
            fused_core_adapter="rank-one views of original iid N(0,1) factor rows",
            fused_core_additional_storage_bytes=0,
            nested=True, schedule_independent=False, growth_events=[],
        )

    @torch.no_grad()
    def grow(self, new_rows):
        """Append new Gaussian rows, returning their independently scaled map.

        Both the old output and the returned added-row output need rescaling
        by sqrt(old_rows/new_rows) and sqrt(added_rows/new_rows), respectively.
        Strictly increasing integral row counts are required.
        """
        new_rows = _positive_integer(new_rows, "new_rows")
        if new_rows <= self.rows:
            raise ValueError("new_rows must be strictly greater than current rows")
        old_rows = self.rows
        added_rows = new_rows - old_rows
        append_seed = _kr_growth_seed(self.seed, old_rows)
        added = GaussianKR(self.shape, added_rows, append_seed, self.max_workspace_bytes)
        combined = tuple(torch.cat((old, new), dim=0)
                         for old, new in zip(self.factors, added.factors))
        event = dict(old_rows=old_rows, new_rows=new_rows, added_rows=added_rows,
                     old_blocks=old_rows, new_blocks=new_rows, added_blocks=added_rows,
                     append_seed=append_seed, starting_row=old_rows,
                     old_output_scale=math.sqrt(old_rows / new_rows),
                     added_output_scale=math.sqrt(added_rows / new_rows))
        self.factors = combined
        self.rows = self.blocks = new_rows
        self.block_stop = new_rows
        self.scale = new_rows ** -0.5
        self.storage_bytes = sum(f.numel() * f.element_size() for f in self.factors)
        self.cores = tuple(f[:, None, :, None] for f in self.factors)
        self.metadata.update(rows=new_rows, blocks=new_rows, final_scale=self.scale,
                             storage_bytes=self.storage_bytes)
        self.metadata["growth_events"].append(event)
        # Share the appended interval instead of retaining duplicate factors.
        added.factors = tuple(f[old_rows:] for f in self.factors)
        added.cores = tuple(f[:, None, :, None] for f in added.factors)
        added.block_start, added.block_stop = old_rows, new_rows
        added.metadata.update(root_seed=self.seed, block_start=old_rows,
                              block_stop=new_rows, growth_event=dict(event))
        return added


GaussianKRSketch = GaussianKR
