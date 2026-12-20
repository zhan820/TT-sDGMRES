"""Python translation of the public Figure 5-left TT-sGMRES operations.

Source: numpi/tt-sgmres commit 5a895b75682b375479012e719c159b649fa242e5.
No general dense vector or global matrix is formed. Local matrix exponentials
are dense, as in the source. A shared generator preserves sequential sampling;
Python and MATLAB normal streams and BLAS arithmetic are not bit-identical.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np
import scipy.linalg
import torch

import source_tt as core


def reshape_f(a, shape):
    """MATLAB reshape of a tensor, retaining the order of logical elements."""
    axes = tuple(range(a.ndim-1, -1, -1))
    flat = a.permute(axes).contiguous().reshape(-1)
    return flat.reshape(tuple(shape)[::-1]).permute(tuple(range(len(shape)-1, -1, -1)))


def add_tt(a, b):
    if a.d == 1:
        return core.TTN([a.cores[0] + b.cores[0]])
    cs = [torch.cat((a.cores[0], b.cores[0]), dim=2)]
    for x, y in zip(a.cores[1:-1], b.cores[1:-1]):
        l, n, r = x.shape
        ll, _, rr = y.shape
        c = torch.zeros((l+ll, n, r+rr), dtype=torch.float64)
        c[:l, :, :r], c[l:, :, r:] = x, y
        cs.append(c)
    cs.append(torch.cat((a.cores[-1], b.cores[-1]), dim=0))
    return core.TTN(cs)


def dot_tt(a, b):
    return core.inner_tt(a, b)


class KhatriRao:
    def __init__(self, shape, rows, generator):
        self.factors = [reshape_f(torch.randn(rows*n, generator=generator, dtype=torch.float64),
                           (rows, n)) / math.sqrt(rows)**(1/len(shape)) for n in shape]
        self.rows = rows

    def apply(self, x):
        # KR_sketching.m contracts each physical core first, then each row.
        local = []
        for s, c in zip(self.factors, x.cores):
            l, n, r = c.shape
            m = reshape_f(c.permute(1, 0, 2), (n, l*r))
            local.append(reshape_f(s @ m, (self.rows, l, r)))
        ans = []
        for row in range(self.rows):
            v = local[0][row]
            for t in local[1:]:
                v = v @ t[row]
            ans.append(v.reshape(()))
        return torch.stack(ans)


@dataclass
class Sample:
    omega: list
    psi: list


class STTA:
    def __init__(self, shape, rank, generator):
        self.shape = tuple(shape)
        d = len(shape)
        self.y_ranks = (1, *([rank]*(d-1)), 1)
        self.z_ranks = (1, *([rank+20]*(d-1)), 1)
        self.y, self.z = [], []
        for ranks, target in ((self.y_ranks, self.y), (self.z_ranks, self.z)):
            for k, n in enumerate(shape):
                dims = (ranks[k], n, ranks[k+1])
                count = math.prod(dims)
                target.append(reshape_f(torch.randn(count, generator=generator,
                                  dtype=torch.float64)/math.sqrt(count), dims))
        self.samples = []

    def contract(self, x):
        d = len(self.shape)
        left, right = [None]*(d-1), [None]*(d-1)
        cs = x.cores
        left[0] = reshape_f(self.y[0], (self.shape[0], self.y_ranks[1])).T @ reshape_f(cs[0], (self.shape[0], cs[0].shape[2]))
        for k in range(1, d-1):
            l, n, r = cs[k].shape
            temp = left[k-1].T @ reshape_f(self.y[k], (self.y_ranks[k], n*self.y_ranks[k+1]))
            left[k] = reshape_f(temp, (l*n, self.y_ranks[k+1])).T @ reshape_f(cs[k], (l*n, r))
        right[-1] = reshape_f(cs[-1], (cs[-1].shape[0], self.shape[-1])) @ reshape_f(self.z[-1], (self.z_ranks[-2], self.shape[-1])).T
        for k in range(d-2, 0, -1):
            l, n, r = cs[k].shape
            temp = reshape_f(self.z[k], (self.z_ranks[k]*n, self.z_ranks[k+1])) @ right[k].T
            right[k-1] = reshape_f(cs[k], (l, n*r)) @ reshape_f(temp, (self.z_ranks[k], n*r)).T
        omega = [l @ r for l, r in zip(left, right)]
        psi = [reshape_f(cs[0], (self.shape[0], cs[0].shape[2])) @ right[0]]
        for k in range(1, d-1):
            l, n, r = cs[k].shape
            temp = left[k-1] @ reshape_f(cs[k], (l, n*r))
            psi.append(reshape_f(temp, (self.y_ranks[k]*n, r)) @ right[k])
        psi.append(left[-1] @ reshape_f(cs[-1], (cs[-1].shape[0], self.shape[-1])))
        return Sample(omega, [reshape_f(p, (self.y_ranks[k], self.shape[k], self.z_ranks[k+1]))
                              for k, p in enumerate(psi)])

    def capture(self, x):
        self.samples.append(self.contract(x))

    def recover(self, weights):
        return core.stta_recover(self.samples, weights, self.y_ranks, self.z_ranks, self.shape)


def make_problem(n, d=5, convection=.01):
    h = 2/(n+1)
    eye = torch.eye(n, dtype=torch.float64)
    off = torch.ones(n-1, dtype=torch.float64)
    lap = (2*eye-torch.diag(off, 1)-torch.diag(off, -1))/h**2
    deriv = (torch.diag(off, 1)-eye)/h
    a1 = .01*lap + convection*deriv
    # setup_pde.m adds d rank-one Kronecker terms and rounds every sum.
    flat_a, flat_i = reshape_f(a1, (1, n*n, 1)), reshape_f(eye, (1, n*n, 1))
    operator = None
    for j in range(d):
        term = core.TTN([(flat_a if k == j else flat_i).clone() for k in range(d)])
        operator = term if operator is None else core.round_tt(add_tt(operator, term), 1e-8)
    mpo = [reshape_f(g, (g.shape[0], n, n, g.shape[2])) for g in operator.cores]
    grid = torch.linspace(-1, 1, n+2, dtype=torch.float64)[1:-1]
    f = torch.exp(-10*grid**2)
    b = core.TTN([f.reshape(1, n, 1).clone() for _ in range(d)])

    def action(x):
        cs = []
        for op, g in zip(mpo, x.cores):
            ml, _, _, mr = op.shape
            vl, _, vr = g.shape
            mat = reshape_f(reshape_f(op, (ml*n*n, mr)).T, (mr*ml*n, n))
            vec = reshape_f(g.permute(1, 0, 2), (n, vl*vr))
            prod = reshape_f(mat @ vec, (mr, ml, n, vl, vr)).permute(1, 3, 2, 0, 4)
            cs.append(reshape_f(prod, (ml*vl, n, mr*vr)))
        return core.TTN(cs)

    return a1, b, mpo, action


class Preconditioner:
    def __init__(self, a1, d, generator, guard=None, q=8):
        self.shape = (a1.shape[0],)*d
        self.generator, self.guard = generator, guard
        eta = math.pi/math.sqrt(q)
        beta = np.exp(np.arange(q, -q-1, -1)*eta)
        self.alpha = eta*beta
        # All modes in this example have identical factors. Sharing their
        # exponentials changes storage and setup work, not the applied map.
        self.exps = [torch.from_numpy(scipy.linalg.expm(-v*a1.numpy().T).copy()) for v in beta]

    def __call__(self, x, tol):
        d = len(self.shape)
        rank = 2*max(x.ranks)+d
        if self.guard:
            self.guard("preconditioner", rank, x)
        sketch = STTA(self.shape, rank, self.generator)
        total = None
        for coefficient, matrix in zip(self.alpha, self.exps):
            cs = list(x.cores)
            for k in range(d-1, -1, -1):
                c = cs[k]
                l, n, r = c.shape
                unfolding = reshape_f(c.permute(0, 2, 1), (l*r, n))
                cs[k] = reshape_f(unfolding @ matrix, (l, r, n)).permute(0, 2, 1)
            sample = sketch.contract(core.TTN(cs))
            # Identical term and addition order to STTA_sum_recovery, without
            # retaining all 2*q+1 samples simultaneously in RAM.
            if total is None:
                total = Sample([float(coefficient)*v for v in sample.omega],
                               [float(coefficient)*v for v in sample.psi])
            else:
                for k in range(d):
                    total.psi[k] = total.psi[k] + float(coefficient)*sample.psi[k]
                for k in range(d-1):
                    total.omega[k] = total.omega[k] + float(coefficient)*sample.omega[k]
        sketch.samples = [total]
        return core.round_tt(sketch.recover([1.0]), tol)


def solve_sgmres(b, action, generator, *, cap=None, preconditioner=None,
                 maxit=20, hook=None, guard=None):
    rank, iap = (50, .01) if cap is None else (30, .1)
    tol, eps = 1e-9, iap*1e-9
    started = time.perf_counter()
    sketch = KhatriRao(b.shape, 2*maxit, generator)
    x = core.TTN([torch.zeros((1, n, 1), dtype=torch.float64) for n in b.shape])
    residual = core.round_tt(add_tt(b, core.scale_left(action(x), -1.0)), eps, cap)
    stream = STTA(b.shape, rank, generator)
    sb = sketch.apply(residual)
    basis = [core.scale_right(residual, 1/core.norm_tt(residual))]
    stream.capture(basis[0])
    columns, history = [], []
    status = "iteration_limit"
    for j in range(1, maxit+2):
        if guard:
            guard("basis", max(basis[-1].ranks), basis[-1])
        w = basis[-1] if preconditioner is None else preconditioner(basis[-1], 1e-12)
        w = action(w)
        columns.append(sketch.apply(w))
        coefficient = dot_tt(w, basis[-1])
        w = core.round_tt(add_tt(w, core.scale_left(basis[-1], -coefficient)), eps, cap)
        wn = core.norm_tt(w)
        if not math.isfinite(wn) or wn == 0:
            raise FloatingPointError("Zero/nonfinite basis norm: original normalization undefined")
        basis.append(core.scale_right(w, 1/wn))
        stream.capture(basis[-1])
        matrix = torch.stack(columns, dim=1)
        augmented = torch.cat((matrix, torch.zeros((j, j), dtype=torch.float64)))
        q, r = torch.linalg.qr(augmented, mode="reduced")
        weights = torch.linalg.solve_triangular(r, (q[:len(sb)].T @ sb)[:, None], upper=True)[:, 0]
        rho = float(torch.linalg.vector_norm(matrix @ weights-sb)/torch.linalg.vector_norm(sb))
        condition = float(torch.linalg.cond(matrix))
        row = dict(iteration=j, sketched_residual=rho, basis_rank=max(basis[-1].ranks),
                   condition=condition, elapsed_seconds=time.perf_counter()-started)
        history.append(row)
        if hook:
            hook(row)
        if rho < tol or j > maxit or condition > 1e50:
            status = "sketched_tolerance" if rho < tol else "iteration_limit" if j > maxit else "condition_limit"
            break
    correction = stream.recover(weights)
    if preconditioner is not None:
        correction = preconditioner(correction, eps)
    x = core.round_tt(add_tt(x, correction), eps)
    return x, history, dict(status=status, algorithm_seconds=time.perf_counter()-started,
                           final_rank=max(x.ranks), peak_basis_rank=max(r["basis_rank"] for r in history))
