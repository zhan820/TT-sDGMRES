"""TT operations following the pinned MATLAB source's arithmetic sequence.

Source references (TT-Toolbox commit 40d0d9d; tt-sgmres commit 5a895b7):
* @tt_tensor/round.m:41--49 QR normalization; 76--78 local SVD tolerance;
  95--107 core norm balancing. No fixed global absolute SVD budget is used.
* @tt_tensor/norm.m:32--49 QR normalization and product of local norms.
* @tt_tensor/mtimes.m:31--45 left scalar, 70--84 right scalar;
  @tt_tensor/mrdivide.m:16--17 delegates division to right scaling.
* STTA_sum_recovery.m:8--34 ordered weighted sums, full SVD, explicit
  5*eps threshold, then (Sum_Psi*V)*pinv(S)*U'.

Fortran unfoldings retain MATLAB's index ordering. PyTorch/LAPACK and MATLAB
can still differ in signs, roundoff and RNG; this is not a bitwise claim.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch


class TTN:
    """Minimal real float64 TT container compatible with the sketch modules."""

    def __init__(self, cores):
        self.cores = list(cores)
        if not self.cores or any(g.ndim != 3 for g in self.cores):
            raise ValueError("TT cores must be a nonempty sequence of rank-three arrays")
        if self.cores[0].shape[0] != 1 or self.cores[-1].shape[2] != 1:
            raise ValueError("Boundary TT ranks must equal one")
        if any(a.shape[2] != b.shape[0] for a, b in zip(self.cores, self.cores[1:])):
            raise ValueError("Adjacent TT ranks differ")
        if any(g.dtype != torch.float64 or g.device != self.cores[0].device for g in self.cores):
            raise TypeError("All TT cores must use real float64 on the same device")

    @property
    def shape(self):
        return tuple(int(g.shape[1]) for g in self.cores)

    @property
    def ranks(self):
        return tuple(int(g.shape[2]) for g in self.cores[:-1])

    @property
    def d(self):
        return len(self.cores)

    @property
    def device(self):
        return self.cores[0].device

    @property
    def dtype(self):
        return self.cores[0].dtype

    @property
    def storage(self):
        return sum(g.numel() for g in self.cores)

    def copy(self):
        return TTN([g.clone() for g in self.cores])

    def scaled(self, alpha):
        """Left scaling; use scale_right explicitly for MATLAB x/alpha."""
        return scale_left(self, alpha)


def reshape_f(array, shape):
    """MATLAB reshape on an ordinary indexed torch tensor."""
    return array.permute(tuple(range(array.ndim-1, -1, -1))).reshape(
        tuple(reversed(shape))).permute(tuple(range(len(shape)-1, -1, -1)))


def fro(array):
    return float(torch.linalg.vector_norm(array.reshape(-1)))


def randn_f(shape, generator, device="cpu"):
    """Assign a flat torch normal stream to MATLAB column-major indices.

    This preserves draw-to-index ordering, not MATLAB's Gaussian RNG itself.
    """
    return reshape_f(torch.randn(math.prod(shape), dtype=torch.float64,
                                 generator=generator, device=device), tuple(shape))


def gaussian_tt(shape, ranks, generator, device="cpu"):
    """tt_gaussian.m: flat independent draws divided by sqrt(core size)."""
    cores = []
    for k, n in enumerate(shape):
        dims = (ranks[k], n, ranks[k+1])
        cores.append(randn_f(dims, generator, device)/math.sqrt(math.prod(dims)))
    return TTN(cores)


def scale_left(x, alpha):
    cores = [g.clone() for g in x.cores]
    cores[0] = float(alpha) * cores[0]
    return TTN(cores)


def scale_right(x, alpha):
    cores = [g.clone() for g in x.cores]
    cores[-1] = cores[-1] * float(alpha)
    return TTN(cores)


def add_tt(x, y):
    """Exact TT block sum, including explicit zero tensors."""
    if x.shape != y.shape or x.device != y.device:
        raise ValueError("TT sum requires matching shapes and devices")
    if x.d == 1:
        return TTN([x.cores[0] + y.cores[0]])
    cores = [torch.cat((x.cores[0], y.cores[0]), dim=2)]
    for a, b in zip(x.cores[1:-1], y.cores[1:-1]):
        g = a.new_zeros((a.shape[0]+b.shape[0], a.shape[1], a.shape[2]+b.shape[2]))
        g[:a.shape[0], :, :a.shape[2]] = a
        g[a.shape[0]:, :, a.shape[2]:] = b
        cores.append(g)
    cores.append(torch.cat((x.cores[-1], y.cores[-1]), dim=0))
    return TTN(cores)


def zero_tt(shape, device="cpu"):
    return TTN([torch.zeros((1, n, 1), dtype=torch.float64, device=device) for n in shape])


def inner_tt(x, y):
    """TT-Toolbox dot(x,y): contract y first, then conjugated x."""
    if x.shape != y.shape:
        raise ValueError("TT inner product shapes differ")
    p = x.cores[0].new_ones((1, 1))
    for a, b in zip(x.cores, y.cores):
        work = p @ reshape_f(b, (b.shape[0], b.shape[1]*b.shape[2]))
        work = reshape_f(work, (a.shape[0]*a.shape[1], b.shape[2]))
        p = reshape_f(a, (a.shape[0]*a.shape[1], a.shape[2])).T @ work
    return float(p[0, 0])


def norm_tt(x):
    """Scaled QR sweep and norm product, as @tt_tensor/norm.m."""
    work = x.cores[0].clone()
    factors = []
    for k in range(x.d-1):
        r0, n, r1 = work.shape
        _, transfer = torch.linalg.qr(reshape_f(work, (r0*n, r1)), mode="reduced")
        factor = max(fro(transfer), 1e-308)
        factors.append(factor)
        transfer = transfer / factor
        nxt = x.cores[k+1]
        work = reshape_f(transfer @ reshape_f(nxt, (r1, nxt.shape[1]*nxt.shape[2])),
                         (transfer.shape[0], nxt.shape[1], nxt.shape[2]))
    factors.append(fro(work))
    return math.prod(factors)


def chop_rank(singular_values, tolerance):
    """my_chop2: strict discarded squared-tail < tolerance**2."""
    count = singular_values.numel()
    if fro(singular_values) == 0:
        return 1
    if tolerance <= 0:
        return count
    tails = torch.cumsum(singular_values.flip(0).square(), dim=0)
    removable = torch.nonzero(tails < float(tolerance)**2, as_tuple=False)
    return count if not removable.numel() else max(1, count-int(removable[-1, 0])-1)


def round_tt(x, eps, cap=None):
    """Source QR normalization, local relative truncation, and core balancing.

    cap bounds internal ranks; when active, it may override the error budget.
    A scalar cap or a d+1 sequence including boundary entries is supported.
    """
    eps = float(eps)
    if not math.isfinite(eps) or eps < 0 or eps >= 1:
        raise ValueError("eps must lie in [0,1)")
    cores = [g.clone() for g in x.cores]
    if cap is None or cap == math.inf:
        caps = [math.inf] * (x.d+1)
    elif isinstance(cap, (int, float)):
        if int(cap) != cap or cap < 1:
            raise ValueError("Rank cap must be a positive integer")
        caps = [int(cap)] * (x.d+1)
    else:
        caps = list(cap)
        if len(caps) != x.d+1 or any(v < 1 for v in caps):
            raise ValueError("Rank-cap vector requires d+1 positive entries")
    norms = [0.0] * x.d
    for k in range(x.d-1):
        r0, n, r1 = cores[k].shape
        q, transfer = torch.linalg.qr(reshape_f(cores[k], (r0*n, r1)), mode="reduced")
        norms[k+1] = fro(transfer)
        if norms[k+1] != 0:
            transfer = transfer / norms[k+1]
        nxt = cores[k+1]
        cores[k] = reshape_f(q, (r0, n, q.shape[1])).clone()
        cores[k+1] = reshape_f(transfer @ reshape_f(nxt, (r1, nxt.shape[1]*nxt.shape[2])),
                               (q.shape[1], nxt.shape[1], nxt.shape[2]))
    local_eps = eps/math.sqrt(x.d-1) if x.d > 1 else eps
    for k in range(x.d-1, 0, -1):
        r0, n, r1 = cores[k].shape
        u, singular_values, vh = torch.linalg.svd(reshape_f(cores[k], (r0, n*r1)),
                                                full_matrices=False)
        rank = int(min(chop_rank(singular_values, fro(singular_values)*local_eps), caps[k]))
        transfer = u[:, :rank] * singular_values[:rank]
        prev = cores[k-1]
        cores[k-1] = reshape_f(reshape_f(prev, (prev.shape[0]*prev.shape[1], r0)) @ transfer,
                               (prev.shape[0], prev.shape[1], rank))
        cores[k] = reshape_f(vh[:rank], (rank, n, r1)).clone()
    norms[0] = fro(cores[0])
    if norms[0] != 0:
        cores[0] = cores[0]/norms[0]
    common = math.exp(sum(math.log(v) for v in norms)/x.d) if all(v > 0 for v in norms) else 0.0
    result = TTN([common*g for g in cores])
    if any(not bool(torch.isfinite(g).all()) for g in result.cores):
        raise FloatingPointError("Source-style TT rounding produced nonfinite cores")
    return result


def matlab_eps(value):
    """Spacing above a finite nonnegative double, matching MATLAB eps(value)."""
    return float(np.spacing(np.float64(abs(float(value)))))


def matlab_pinv(matrix):
    """SVD pseudoinverse with MATLAB's max(size(A))*eps(norm(A)) default."""
    u, sigma, vh = torch.linalg.svd(matrix, full_matrices=False)
    tol = max(matrix.shape) * matlab_eps(float(sigma[0]))
    keep = sigma > tol
    if not bool(keep.any()):
        return matrix.new_zeros((matrix.shape[1], matrix.shape[0]))
    return (vh.T[:, keep]/sigma[keep]) @ u[:, keep].T


def stta_recover(samples, weights: Sequence[float], y_ranks, z_ranks, shape):
    """Recover from samples exposing .psi[k] and .omega[k], without TT-round.

    Three-index psi cores use (Y-left rank, mode, Z-right rank). Weighted
    contractions are linear, so samples may also hold preaggregated data.
    The result retains requested Y ranks, including redundant boundary cuts.
    """
    weights = [float(v) for v in weights]
    if not weights or len(weights) > len(samples):
        raise ValueError("One saved STTA sample is needed per coefficient")
    cores = []
    machine_eps = torch.finfo(torch.float64).eps
    for k, n in enumerate(shape):
        psi = weights[0]*samples[0].psi[k]
        for weight, sample in zip(weights[1:], samples[1:]):
            psi = psi + weight*sample.psi[k]
        if k == len(shape)-1:
            cores.append(reshape_f(psi, (y_ranks[k], n, 1)).clone())
            continue
        omega = weights[0]*samples[0].omega[k]
        for weight, sample in zip(weights[1:], samples[1:]):
            omega = omega + weight*sample.omega[k]
        u, sigma, vh = torch.linalg.svd(omega, full_matrices=True)
        s_matrix = omega.new_zeros(omega.shape)
        diag = torch.arange(sigma.numel(), device=omega.device)
        s_matrix[diag, diag] = sigma
        s_matrix = torch.where(s_matrix < 5*machine_eps*float(sigma[0]),
                               torch.zeros_like(s_matrix), s_matrix)
        psi_matrix = reshape_f(psi, (y_ranks[k]*n, z_ranks[k+1]))
        result = ((psi_matrix @ vh.T) @ matlab_pinv(s_matrix)) @ u.T
        cores.append(reshape_f(result, (y_ranks[k], n, y_ranks[k+1])).clone())
    return TTN(cores)


# Compatibility names for the existing preconditioner/capture interfaces.
ttn_norm = norm_tt
ttn_round = round_tt
ttn_inner = inner_tt


def ttn_axpy(y, x, alpha, eps=None):
    result = add_tt(y, scale_left(x, alpha))
    return result if eps is None else round_tt(result, eps)
