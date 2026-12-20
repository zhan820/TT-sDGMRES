"""CPU/float64 tensor-train sketches, with no ambient tensor expansion.

The Gaussian TT and TTStack definitions follow Cazeaux--Dupuy--Figueroa
Justiniano, arXiv:2603.11009v3, Definition 3.1; orthogonal TTStack follows
Definition 3.4.  ``sequential`` is the
single-block Gaussian TT case (P=1, R=rows); it is not a tree embedding.
All random numbers use a private CPU Generator, so constructing a sketch
does not change the solver's global random-number stream.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch


def _shape_tuple(shape: Sequence[int]) -> tuple[int, ...]:
    result = tuple(int(n) for n in shape)
    if not result or any(n <= 0 for n in result):
        raise ValueError("shape must contain at least one positive mode size")
    return result


def _input_cores(x, shape: tuple[int, ...]):
    cores = x.cores if hasattr(x, "cores") else x
    if len(cores) != len(shape):
        raise ValueError("TT order does not match sketch shape")
    previous = 1
    for k, (core, n) in enumerate(zip(cores, shape)):
        if not isinstance(core, torch.Tensor) or core.ndim != 3:
            raise TypeError("input cores must be standard three-way torch tensors")
        if core.device.type != "cuda" or core.dtype != torch.float64:
            raise TypeError("input cores must use CPU torch.float64")
        if core.shape[0] != previous or core.shape[1] != n:
            raise ValueError(f"invalid TT core shape at mode {k}")
        previous = core.shape[2]
    if previous != 1:
        raise ValueError("input TT must have right boundary rank 1")
    return cores


class KhatriRaoSketch:
    """Independent Gaussian rank-one rows, normalized by sqrt(rows).

    Each factor has iid N(0,1) entries.  A row is the Kronecker product of
    the corresponding factor rows, divided by sqrt(rows).  This is the
    same distribution as assigning variance rows**(-1/d) to every factor.
    """

    def __init__(self, shape, rows: int, seed: int):
        self.shape = _shape_tuple(shape)
        self.rows = int(rows)
        if self.rows <= 0:
            raise ValueError("rows must be positive")
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        self.factors = tuple(
            torch.randn(self.rows, n, generator=generator, dtype=torch.float64)
            for n in self.shape
        )
        self.scale = 1.0 / math.sqrt(self.rows)
        self.storage_bytes = sum(f.numel() * f.element_size() for f in self.factors)
        self.metadata = dict(
            method="kr", shape=list(self.shape), rows=self.rows,
            blocks=self.rows, block_rank=1, seed=int(seed), dtype="float64",
            device="cpu", factor_variance=1.0, final_scale=self.scale,
            storage_bytes=self.storage_bytes,
            contraction="right-to-left rank-one specialized matmul/bmm",
        )

    @torch.no_grad()
    def apply(self, x) -> torch.Tensor:
        cores = _input_cores(x, self.shape)
        environment = torch.ones(self.rows, 1, dtype=torch.float64)
        for core, factor in zip(reversed(cores), reversed(self.factors)):
            left, n, right = core.shape
            # Sum over the physical mode first.  Each row then contracts
            # its own right environment; no rows-by-ambient array occurs.
            physical_first = core.permute(1, 0, 2).reshape(n, left * right)
            weighted = torch.mm(factor, physical_first).reshape(self.rows, left, right)
            environment = torch.bmm(weighted, environment.unsqueeze(-1)).squeeze(-1)
        return environment[:, 0] * self.scale


class TTStackSketch:
    """P independent Gaussian TT blocks of output/internal rank R.

    Random core layout is (P, R_left, n, R_right).  All R_left=R,
    R_right=R except at the last core, whose R_right is 1.  All entries
    have variance 1/R; the output is divided by sqrt(P).
    """

    def __init__(self, shape, rows: int, seed: int, block_rank: int = 4,
                 method: str = "ttstack"):
        self.shape = _shape_tuple(shape)
        self.rows = int(rows)
        self.block_rank = int(block_rank)
        if self.rows <= 0 or self.block_rank <= 0:
            raise ValueError("rows and block_rank must be positive")
        if self.rows % self.block_rank:
            raise ValueError("rows must be divisible by block_rank")
        self.blocks = self.rows // self.block_rank
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        sigma = self.block_rank ** -0.5
        self.cores = tuple(
            torch.randn(
                self.blocks, self.block_rank, n,
                self.block_rank if k + 1 < len(self.shape) else 1,
                generator=generator, dtype=torch.float64,
            ) * sigma
            for k, n in enumerate(self.shape)
        )
        self.scale = 1.0 / math.sqrt(self.blocks)
        self.storage_bytes = sum(g.numel() * g.element_size() for g in self.cores)
        self.metadata = dict(
            method=method, shape=list(self.shape), rows=self.rows,
            blocks=self.blocks, block_rank=self.block_rank, seed=int(seed),
            dtype="float64", device="cpu", core_variance=1.0 / self.block_rank,
            final_scale=self.scale, storage_bytes=self.storage_bytes,
            contraction="right-to-left batched two-step matmul/bmm",
            definition="arXiv:2603.11009v3 Definition 3.1",
        )

    @torch.no_grad()
    def apply(self, x) -> torch.Tensor:
        cores = _input_cores(x, self.shape)
        p = self.blocks
        # environment[p, random_right_rank, input_right_rank]
        environment = torch.ones(p, 1, 1, dtype=torch.float64, device=cores[0].device)
        for core, random_core in zip(reversed(cores), reversed(self.cores)):
            left, n, right = core.shape
            random_right = random_core.shape[3]
            random_left = random_core.shape[1]
            # First contract input right ranks, then contract the physical
            # and random-right indices.  Each step is a BLAS matrix product.
            partial = torch.mm(
                core.reshape(left * n, right),
                environment.reshape(p * random_right, right).T,
            )
            partial = partial.reshape(left, n, p, random_right)
            partial = partial.permute(2, 1, 3, 0).reshape(p, n * random_right, left)
            environment = torch.bmm(
                random_core.reshape(p, random_left, n * random_right), partial,
            )
        return environment[:, :, 0].reshape(self.rows) * self.scale


class OrthogonalTTStackSketch(TTStackSketch):
    """Independent row-Stiefel TT blocks, as in Definition 3.4, Eq. (5).

    At mode k (zero based), the core has shape (P, rho[k], n[k],
    rho[k+1]).  The feasible suffix ranks are rho[k] = min(R,
    prod(shape[k:])), with rho[d] = 1 and rho[0] = R.  This spells out
    the suffix cap using the core dimensions, avoiding the one-index
    mismatch in the rank formula printed after Eq. (5).

    A row-Stiefel core U is scaled by sqrt(n[k]*rho[k+1]/rho[k]).
    Thus each assembled block has row Gram (N/R)*I_R, and the entire
    sketch is normalized by 1/sqrt(P).  R>N cannot have R orthonormal
    rows and is rejected, rather than silently changing the output size.
    Ordinary Gaussian TTStack generation and application are unchanged.
    """

    def __init__(self, shape, rows: int, seed: int, block_rank: int = 4,
                 method: str = "otts"):
        self.shape = _shape_tuple(shape)
        self.rows = int(rows)
        self.block_rank = int(block_rank)
        if self.rows <= 0 or self.block_rank <= 0:
            raise ValueError("rows and block_rank must be positive")
        if self.rows % self.block_rank:
            raise ValueError("rows must be divisible by block_rank")
        ambient = math.prod(self.shape)
        if self.block_rank > ambient:
            raise ValueError("orthogonal TTStack requires block_rank <= ambient dimension")
        self.blocks = self.rows // self.block_rank
        ranks = [1] * (len(self.shape) + 1)
        suffix = 1
        for k in range(len(self.shape) - 1, -1, -1):
            suffix *= self.shape[k]
            ranks[k] = min(self.block_rank, suffix)
        self.ranks = tuple(ranks)
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        cores, scales = [], []
        for k, n in enumerate(self.shape):
            left, right = ranks[k], ranks[k + 1]
            # A thin QR of an iid Gaussian matrix, with positive R
            # diagonal, produces a uniform column-Stiefel sample.  Its
            # transpose is the required uniform row-Stiefel sample.
            gaussian = torch.randn(self.blocks, n * right, left,
                                   generator=generator, dtype=torch.float64)
            q, triangular = torch.linalg.qr(gaussian, mode="reduced")
            diagonal = torch.diagonal(triangular, dim1=-2, dim2=-1)
            signs = torch.where(diagonal < 0, -torch.ones_like(diagonal),
                                torch.ones_like(diagonal))
            q = q * signs.unsqueeze(-2)
            scale = math.sqrt(n * right / left)
            cores.append(q.transpose(-2, -1).reshape(self.blocks, left, n, right)
                         .contiguous() * scale)
            scales.append(scale)
        self.cores = tuple(cores)
        self.core_scales = tuple(scales)
        self.scale = 1.0 / math.sqrt(self.blocks)
        self.storage_bytes = sum(g.numel() * g.element_size() for g in self.cores)
        self.metadata = dict(
            method=method, shape=list(self.shape), rows=self.rows,
            blocks=self.blocks, block_rank=self.block_rank, seed=int(seed),
            dtype="float64", device="cpu", orthogonal_cores=True,
            ranks=list(self.ranks), core_scales=list(self.core_scales),
            row_stiefel_generation="private Gaussian thin QR with diagonal-sign correction",
            rank_cap="rho[k]=min(R,prod(shape[k:])); rho[d]=1; R<=N",
            final_scale=self.scale, storage_bytes=self.storage_bytes,
            contraction="right-to-left batched two-step matmul/bmm",
            definition="arXiv:2603.11009v3 Definition 3.4, Eq. (5)",
        )


def make_sketch(method, shape, rows, seed, block_rank=4):
    """Construct ``kr``, ``sequential``, ``ttstack`` or ``otts``.

    ``ttstack_rK`` and ``otts_rK`` select block rank K.

    ``apply(x)`` accepts either an object with ``x.cores`` or a sequence of
    standard TT cores, and returns a CPU float64 vector of length rows.
    Storage counts persistent random factors only, not temporary workspace.
    """
    method = str(method).lower()
    if method in {"kr", "khatri_rao", "khatri-rao"}:
        return KhatriRaoSketch(shape, rows, seed)
    if method in {"sequential", "gaussian_tt"}:
        return TTStackSketch(shape, rows, seed, block_rank=int(rows), method="sequential")
    if method.startswith("ttstack_r"):
        block_rank = int(method[len("ttstack_r"):])
        method = "ttstack"
    if method == "ttstack":
        return TTStackSketch(shape, rows, seed, block_rank=block_rank)
    if method.startswith("otts_r"):
        block_rank = int(method[len("otts_r"):])
        method = "otts"
    if method == "otts":
        return OrthogonalTTStackSketch(shape, rows, seed, block_rank=block_rank)
    raise ValueError(f"unknown sketch method: {method}")
