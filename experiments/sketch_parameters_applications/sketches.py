"""Tensor-compatible random maps with the same ``apply(TT)`` interface."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

try:
    import tt_ops as tt
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ablation_gap'))
    import tt_ops as tt


class RowKhatriRao:
    r"""S(l,:) = rows^(-1/2) kron_mu Omega_mu(l,:).

    The Omega factors are independent standard Gaussian arrays.  Rows are
    independent and E[S.T S]=I.  No rows-by-ambient-dimension array is formed.
    ``rank`` is accepted for compatibility; every sampled row has TT rank one.
    """

    def __init__(self, dims, rows, rank, seed, like):
        self.dims = tuple(int(n) for n in dims)
        self.rows = int(rows)
        self.rank = 1
        self.blocks = self.rows
        if not self.dims or min(self.dims) < 1 or self.rows < 1:
            raise ValueError('Require positive mode sizes and sketch rows.')
        generator = torch.Generator(device=like.device).manual_seed(int(seed))
        self.factors = [torch.randn(self.rows, n, generator=generator,
                                   dtype=like.dtype, device=like.device)
                        for n in self.dims]
        # Used only for storage accounting by the existing solver.
        self.cores = self.factors

    def apply(self, vector):
        if tuple(c.shape[1] for c in vector) != self.dims:
            raise ValueError('TT tensor mode sizes do not match sketch.')
        env = vector[0].new_ones((self.rows, 1))
        for omega, core in zip(self.factors, vector):
            env = torch.einsum('sa,aib,si->sb', env, core, omega)
        return env[:, 0] / math.sqrt(self.rows)


def make_sketch(kind, dims, rows, rank, seed, like):
    normalized = str(kind).lower().replace('-', '').replace('_', '')
    if normalized in ('kr', 'rowkr', 'rowkhatri rao', 'rowkhatrirao'):
        return RowKhatriRao(dims, rows, rank, seed, like)
    if normalized in ('ttstack', 'orthogonalttstack', 'tt'):
        return tt.OrthogonalTTStack(dims, rows, rank, seed, like)
    raise ValueError('Unknown tensor sketch: '+str(kind))


@torch.inference_mode()
def small_checks():
    """Compare TT contraction with a tiny explicit Kronecker matrix."""
    generator = torch.Generator().manual_seed(704)
    dims=(2,3,2)
    vector=torch.randn(math.prod(dims), generator=generator, dtype=torch.float64)
    tensor=tt.dense_to_tt(vector, dims, 0)
    sketch=RowKhatriRao(dims, 7, 1, 11, vector)
    explicit=sketch.factors[0]
    for factor in sketch.factors[1:]:
        explicit=torch.einsum('si,sj->sij', explicit, factor).reshape(7,-1)
    explicit=explicit/math.sqrt(7)
    error=float(torch.linalg.vector_norm(sketch.apply(tensor)-explicit@vector))
    assert error < 1e-12, error
    return {'kind':'CPU small check only','N':math.prod(dims),'rows':7,
            'kr_contraction_absolute_error':error}
