"""Workspace-bounded applications of the existing TT sketch operators.

Persistent random factors, their ordering, and their scaling are unchanged.
Contractions are batched by row or block, also for shared last cores. Predictions
cover explicit torch tensor temporaries, not BLAS-internal packing buffers or
the input TT and persistent random factors.  A mode whose fixed buffers exceed
the budget still uses the minimum batch and reports that fact in metadata.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import torch


_SOURCE = Path(__file__).resolve().parents[1] / "sketch_comparison_20261018" / "sketches.py"
_SPEC = importlib.util.spec_from_file_location("_bounded_original_tt_sketches", _SOURCE)
_original = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_original)


class _WorkspaceMixin:
    def _set_budget(self, max_workspace_bytes):
        self.max_workspace_bytes = int(max_workspace_bytes)
        if self.max_workspace_bytes < 1:
            raise ValueError("max_workspace_bytes must be positive")
        self.metadata.update(
            max_workspace_bytes=self.max_workspace_bytes,
            workspace_prediction_scope=(
                "explicit torch temporaries; excludes input/persistent factors "
                "and BLAS-internal packing"
            ),
            workspace_bounded=True,
        )

    def _record_plan(self, plans):
        predictions = [plan["predicted_bytes"] for plan in plans]
        batch_counts = [plan["batches"] for plan in plans]
        peak = max(predictions, default=0)
        self.metadata.update(
            last_apply_mode_batches=batch_counts,
            last_apply_mode_batch_sizes=[plan["batch_size"] for plan in plans],
            last_apply_mode_temp_prediction_bytes=predictions,
            last_apply_max_temp_prediction_bytes=peak,
            last_apply_batched=any(count > 1 for count in batch_counts),
            last_apply_workspace_target_met=peak <= self.max_workspace_bytes,
            max_apply_temp_prediction_bytes=max(
                peak, self.metadata.get("max_apply_temp_prediction_bytes", 0)
            ),
            max_apply_batches=max(
                max(batch_counts, default=1),
                self.metadata.get("max_apply_batches", 1),
            ),
        )
        return any(plan["use_bounded"] for plan in plans)


class BoundedKhatriRaoSketch(_WorkspaceMixin, _original.KhatriRaoSketch):
    """The original specialized physical-first kernel, batched only if needed."""

    def __init__(self, shape, rows, seed, max_workspace_bytes=64 * 1024**2):
        super().__init__(shape, rows, seed)
        self._set_budget(max_workspace_bytes)

    def _plan(self, cores):
        plans = []
        for mode, core in enumerate(cores):
            left, n, right = core.shape
            # physical_first can copy the permuted input; reserve it even
            # when a boundary shape lets torch reuse the original storage.
            physical_bytes = n * left * right * 8
            # The original loop keeps the preceding weighted core alive
            # while allocating the current one.  Reserve that overlap too.
            previous_scratch = 0
            if mode + 1 < len(cores):
                old = cores[mode + 1]
                previous_scratch = (old.numel() + self.rows * old.shape[0] * old.shape[2]) * 8
            original_peak = physical_bytes + self.rows * (right + left * right + left) * 8 + previous_scratch
            fixed = physical_bytes + self.rows * (right + left) * 8
            per_row = (left * right + left) * 8
            unbounded_peak = max(original_peak, fixed + self.rows * per_row)
            if unbounded_peak <= self.max_workspace_bytes:
                batch = self.rows
                predicted = unbounded_peak
                use_bounded = False
            else:
                # Keep the full previous/next environments.  Their sizes are
                # small compared with the rows-by-left-by-right weighted core.
                batch = min(self.rows, max(1, (self.max_workspace_bytes - fixed) // per_row))
                predicted = fixed + batch * per_row
                use_bounded = True
            plans.append(dict(batch_size=batch, batches=math.ceil(self.rows / batch),
                              predicted_bytes=predicted, use_bounded=use_bounded))
        return plans

    @torch.no_grad()
    def apply(self, x):
        cores = _original._input_cores(x, self.shape)
        plans = self._plan(cores)
        if not self._record_plan(plans):
            return super().apply(cores)
        environment = torch.ones(self.rows, 1, dtype=torch.float64)
        for core, factor, plan in zip(reversed(cores), reversed(self.factors), reversed(plans)):
            left, n, right = core.shape
            physical_first = core.permute(1, 0, 2).reshape(n, left * right)
            batch = plan["batch_size"]
            result = torch.empty(self.rows, left, dtype=torch.float64)
            for begin in range(0, self.rows, batch):
                end = min(begin + batch, self.rows)
                weighted = torch.mm(factor[begin:end], physical_first).reshape(end - begin, left, right)
                result[begin:end] = torch.bmm(
                    weighted, environment[begin:end].unsqueeze(-1)
                ).squeeze(-1)
                del weighted
            environment = result
            del physical_first
        return environment[:, 0] * self.scale


class BoundedTTStackSketch(_WorkspaceMixin, _original.TTStackSketch):
    """The original two-step mm/bmm contraction, batched by TT blocks."""

    def __init__(self, shape, rows, seed, block_rank=4, method="ttstack",
                 max_workspace_bytes=64 * 1024**2):
        super().__init__(shape, rows, seed, block_rank=block_rank, method=method)
        self._set_budget(max_workspace_bytes)

    def _plan(self, cores):
        plans = []
        for mode, (core, random_core) in enumerate(zip(cores, self.cores)):
            left, n, right = core.shape
            random_left, random_right = random_core.shape[1], random_core.shape[3]
            # Include a possible reshape copy for noncontiguous input cores.
            input_copy = 0 if core.is_contiguous() else core.numel() * 8
            partial_per_block = left * n * random_right
            previous = self.blocks * random_right * right
            output = self.blocks * random_left * left
            # The permutation before bmm can have old/new partial buffers
            # alive simultaneously.  The original has no preallocated output.
            original_peak = input_copy + (
                previous + max(2 * self.blocks * partial_per_block,
                               self.blocks * partial_per_block + output)
            ) * 8
            if mode + 1 < len(cores):
                old = cores[mode + 1]
                old_random_right = self.cores[mode + 1].shape[3]
                original_peak += self.blocks * old.shape[0] * old.shape[1] * old_random_right * 8
                if not old.is_contiguous():
                    original_peak += old.numel() * 8
            fixed = input_copy + (previous + output) * 8
            per_block = (2 * partial_per_block + random_left * left) * 8
            unbounded_peak = max(original_peak, fixed + self.blocks * per_block)
            if unbounded_peak <= self.max_workspace_bytes:
                batch = self.blocks
                predicted = unbounded_peak
                use_bounded = False
            else:
                # Conservatively reserve both partials and one bmm batch.
                batch = min(self.blocks, max(1, (self.max_workspace_bytes - fixed) // per_block))
                predicted = fixed + batch * per_block
                use_bounded = True
            plans.append(dict(batch_size=batch, batches=math.ceil(self.blocks / batch),
                              predicted_bytes=predicted, use_bounded=use_bounded))
        return plans

    @torch.no_grad()
    def apply(self, x):
        cores = _original._input_cores(x, self.shape)
        plans = self._plan(cores)
        if not self._record_plan(plans):
            return super().apply(cores)
        environment = torch.ones(self.blocks, 1, 1, dtype=torch.float64)
        for core, random_core, plan in zip(reversed(cores), reversed(self.cores), reversed(plans)):
            left, n, right = core.shape
            random_left, random_right = random_core.shape[1], random_core.shape[3]
            batch = plan["batch_size"]
            result = torch.empty(self.blocks, random_left, left, dtype=torch.float64)
            input_matrix = core.reshape(left * n, right)
            for begin in range(0, self.blocks, batch):
                end = min(begin + batch, self.blocks)
                count = end - begin
                partial = torch.mm(
                    input_matrix,
                    environment[begin:end].reshape(count * random_right, right).T,
                )
                partial = partial.reshape(left, n, count, random_right)
                partial = partial.permute(2, 1, 3, 0).reshape(count, n * random_right, left)
                result[begin:end] = torch.bmm(
                    random_core[begin:end].reshape(count, random_left, n * random_right),
                    partial,
                )
                del partial
            environment = result
            del input_matrix
        return environment[:, :, 0].reshape(self.rows) * self.scale


class BoundedOrthogonalTTStackSketch(BoundedTTStackSketch):
    """Independent or grouped orthogonal cores, using the same bounded kernel.

    Only factor generation differs from BoundedTTStackSketch; its plan
    already supports varying suffix ranks, including QTT mode sizes < R.
    """

    def __init__(self, shape, rows, seed, block_rank=4, method="otts",
                 max_workspace_bytes=64 * 1024**2):
        _original.OrthogonalTTStackSketch.__init__(
            self, shape, rows, seed, block_rank=block_rank, method=method,
        )
        self._set_budget(max_workspace_bytes)


def make_bounded_sketch(method, shape, rows, seed, max_workspace_bytes=64 * 1024**2,
                        block_rank=4):
    """Construct a distribution-identical row/block batched TT sketch.

    Method aliases match ``sketch_comparison_20261018.sketches.make_sketch``.
    Workspace estimates are refreshed on every application, because solver TT
    ranks change.  Small inputs use the original implementation unchanged.
    """
    method = str(method).lower()
    if method in {"kr", "khatri_rao", "khatri-rao"}:
        return BoundedKhatriRaoSketch(shape, rows, seed, max_workspace_bytes)
    if method in {"sequential", "gaussian_tt"}:
        return BoundedTTStackSketch(shape, rows, seed, block_rank=int(rows),
                                    method="sequential", max_workspace_bytes=max_workspace_bytes)
    if method.startswith("ttstack_r"):
        block_rank = int(method[len("ttstack_r"):])
        method = "ttstack"
    if method == "ttstack":
        return BoundedTTStackSketch(shape, rows, seed, block_rank=block_rank,
                                    max_workspace_bytes=max_workspace_bytes)
    if method.startswith("otts_r"):
        block_rank = int(method[len("otts_r"):])
        method = "otts"
    if method.startswith("btts_grouped_r"):
        block_rank = int(method[len("btts_grouped_r"):])
        method = "btts_grouped"
    if method in {"otts", "btts_grouped"}:
        return BoundedOrthogonalTTStackSketch(shape, rows, seed, block_rank=block_rank, method=method,
                                              max_workspace_bytes=max_workspace_bytes)
    raise ValueError(f"unknown sketch method: {method}")
