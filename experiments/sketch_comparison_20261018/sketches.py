"""CPU/float64 tensor-train sketches, with no ambient tensor expansion.

The Gaussian TT and TTStack definitions follow Cazeaux--Dupuy--Figueroa
Justiniano, arXiv:2603.11009v3, Definition 3.1; orthogonal TTStack follows
Definition 3.4.  The optional ``btts_grouped`` mode shares one orthogonal
basis across the last cores of each complete group of blocks.
``sequential`` is the single-block Gaussian TT case (P=1, R=rows).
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
        if core.device.type != "cpu" or core.dtype != torch.float64:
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
        environment = torch.ones(p, 1, 1, dtype=torch.float64)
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


def _stiefel_rows(count, rows, width, generator):
    """Independent row frames from thin Gaussian QR with positive diagonal."""
    gaussian = torch.randn(count, width, rows, generator=generator, dtype=torch.float64)
    q, triangular = torch.linalg.qr(gaussian, mode="reduced")
    diagonal = torch.diagonal(triangular, dim1=-2, dim2=-1)
    signs = torch.where(diagonal < 0, -torch.ones_like(diagonal),
                        torch.ones_like(diagonal))
    return (q * signs.unsqueeze(-2)).transpose(-2, -1)


def _grouped_last_rows(groups, length, remainder, rank, n, generator):
    """Every row of a group's Haar basis occurs length*rank/n times."""
    bases = _stiefel_rows(groups, n, n, generator)
    indices = torch.arange(length * rank) % n
    frames = bases.index_select(1, indices).reshape(groups * length, rank, n)
    if remainder:
        tail = _stiefel_rows(remainder, rank, n, generator)
        frames = torch.cat((frames, tail), dim=0)
    return frames


class OrthogonalTTStackSketch(TTStackSketch):
    """Row-Stiefel cores, independent for ``otts`` (Definition 3.4, Eq. (5)).

    With ``btts_grouped``, the first d-1 modes are still independent. In
    the last mode each complete group of L=n_d/gcd(n_d,R) blocks shares
    a Haar basis. Block j takes rows (j*R+i) mod n_d for i=0,...,R-1.
    Leftover blocks use independent frames, including when P < L.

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
        grouped = method == "btts_grouped"
        if grouped and not 1 <= self.block_rank < self.shape[-1]:
            raise ValueError("btts_grouped requires 1 <= block_rank < shape[-1]")
        if self.rows <= 0 or self.block_rank <= 0:
            raise ValueError("rows and block_rank must be positive")
        if self.rows % self.block_rank:
            raise ValueError("rows must be divisible by block_rank")
        ambient = math.prod(self.shape)
        if self.block_rank > ambient:
            raise ValueError("orthogonal TTStack requires block_rank <= ambient dimension")
        self.blocks = self.rows // self.block_rank
        if grouped:
            length = self.shape[-1] // math.gcd(self.shape[-1], self.block_rank)
            groups, remainder = divmod(self.blocks, length)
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
            if grouped and groups and k == len(self.shape) - 1:
                frames = _grouped_last_rows(groups, length, remainder, left, n, generator)
            else:
                frames = _stiefel_rows(self.blocks, left, n * right, generator)
            scale = math.sqrt(n * right / left)
            cores.append(frames.reshape(self.blocks, left, n, right).contiguous() * scale)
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
        if grouped:
            self.metadata.update(
                definition="BTTS grouped last-core sampling with cyclic Haar row selection",
                group_size=length, full_groups=groups, remainder_blocks=remainder,
                grouping_active=groups > 0, independent_blocks=groups == 0,
                last_core_selection="(j*R+i) mod n_d within each complete group",
                rank_cap="1 <= R < n_d; rho[0:d]=R; rho[d]=1",
            )


def make_sketch(method, shape, rows, seed, block_rank=4):
    """Construct ``kr``, ``sequential``, ``ttstack``, ``otts`` or ``btts_grouped``.

    ``ttstack_rK``, ``otts_rK`` and ``btts_grouped_rK`` select block rank K.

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
    if method.startswith("btts_grouped_r"):
        block_rank = int(method[len("btts_grouped_r"):])
        method = "btts_grouped"
    if method in {"otts", "btts_grouped"}:
        return OrthogonalTTStackSketch(shape, rows, seed, block_rank=block_rank, method=method)
    raise ValueError(f"unknown sketch method: {method}")
