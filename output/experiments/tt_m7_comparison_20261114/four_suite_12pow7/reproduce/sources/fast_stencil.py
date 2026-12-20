"""FP64 action of A = -Q for chapter-five row generators on a C-order grid.

The reference uses local tridiagonals and enumerates the extra transitions.
The fused CUDA kernel uses differences, with a running overflow rate. Neither
path accesses the MPO. Warm up on the actual grid before timing the solver.
"""
import functools
import math

import torch


class ChainOperator:
    def __init__(self, model, like):
        self.name = model.name
        self.dims = tuple(int(n) for n in model.shape)
        self.d = len(self.dims)
        self.n = self.dims[0]
        self.device, self.dtype = like.device, like.dtype
        if self.name not in ('markov', 'overflow') or self.dtype != torch.float64:
            raise ValueError('Expected an FP64 markov or overflow problem')
        if self.n < 2 or self.dims != (self.n,)*self.d:
            raise ValueError('Expected equal mode sizes >= 2')
        self.shape = (math.prod(self.dims),)*2
        local = torch.stack([torch.as_tensor(m, dtype=self.dtype) for m in model.locals])
        if local.shape != (self.d, self.n, self.n):
            raise ValueError('Inconsistent local generator dimensions')
        up = local.diagonal(1, dim1=1, dim2=2)
        down = local.diagonal(-1, dim1=1, dim2=2)
        self.up = torch.nn.functional.pad(up, (0, 1)).to(self.device)
        self.down = torch.nn.functional.pad(down, (1, 0)).to(self.device)
        self.diag = local.diagonal(dim1=1, dim2=2).contiguous().to(self.device)
        self.gamma = float(model.gamma) if self.name == 'markov' else 0.
        self.coupling = torch.tensor([self.gamma], dtype=self.dtype, device=self.device)
        self.arrivals = tuple(float(a) for a in model.arrivals) if self.name == 'overflow' else ()
        self.storage_bytes = sum(t.numel()*t.element_size()
                                 for t in (self.up, self.down, self.diag, self.coupling))

    def __matmul__(self, x):
        if x.shape != (self.shape[1],) or x.dtype != self.dtype or x.device != self.device:
            raise ValueError('Expected a matching FP64 vector')
        t = x.reshape(self.dims)
        out = torch.zeros_like(t)
        broadcast = (-1,) + (1,)*(self.d-1)
        for j in range(self.d):
            z = t.movedim(j, 0)
            v = out.movedim(j, 0)
            v.addcmul_(z, self.diag[j].view(broadcast), value=-1.)
            v[:-1].addcmul_(z[1:], self.up[j, :-1].view(broadcast), value=-1.)
            v[1:].addcmul_(z[:-1], self.down[j, 1:].view(broadcast), value=-1.)
        if self.name == 'markov':
            for j in range(self.d-1):
                dst = (slice(None),)*j + (self.n-2, self.n-2)
                src = (slice(None),)*j + (self.n-1, self.n-1)
                out[dst].add_(t[dst] - t[src], alpha=self.gamma)
        else:
            for i in range(self.d-1):
                for j in range(i+1, self.d):
                    full = (slice(None),)*i + (self.n-1,)*(j-i)
                    dst = full + (slice(None, -1),)
                    src = full + (slice(1, None),)
                    out[dst].add_(t[dst] - t[src], alpha=self.arrivals[i])
        return out.reshape(-1)


@functools.lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def fused_chain(X, Y, Up, Down, Gamma, N: tl.constexpr, D: tl.constexpr,
                    SIDE: tl.constexpr, Strides: tl.constexpr,
                    OVERFLOW: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < N
        center = tl.load(X + i, mask=valid, other=0.0)
        total = tl.full((BLOCK,), 0.0, tl.float64)
        carry = tl.full((BLOCK,), 0.0, tl.float64)
        for j in tl.static_range(0, D):
            coord = (i // Strides[j]) % SIDE
            right = tl.load(X + i + Strides[j],
                            mask=valid & (coord < SIDE-1), other=center)
            left = tl.load(X + i - Strides[j], mask=valid & (coord > 0), other=center)
            if OVERFLOW:
                # At a full queue the forward difference vanishes and all
                # arrivals, including redirected arrivals, go to the next one.
                rate = tl.load(Up + j*SIDE) + carry
                total += rate * (center - right) + tl.load(Down + j*SIDE + 1) * (center - left)
                carry = tl.where(coord == SIDE-1, rate, 0.0)
            else:
                total += tl.load(Up + j*SIDE + coord) * (center - right)
                total += tl.load(Down + j*SIDE + coord) * (center - left)
                if j > 0:
                    prev = (i // Strides[j-1]) % SIDE
                    pair = (prev == SIDE-2) & (coord == SIDE-2)
                    moved = tl.load(X + i + Strides[j-1] + Strides[j],
                                    mask=valid & pair, other=center)
                    total += tl.load(Gamma) * (center - moved)
        tl.store(Y + i, total, mask=valid)

    return fused_chain


def make_matvec(operator, like):
    if like.dtype != torch.float64 or like.device != operator.device or like.dtype != operator.dtype:
        raise ValueError('Expected matching FP64 device and dtype')
    if like.device.type == 'cpu':
        return operator.__matmul__
    n = operator.shape[1]
    if like.device.type != 'cuda' or not 0 < n < 2**30:
        raise ValueError('Expected CUDA with a grid fitting int32 offsets')
    strides = tuple(math.prod(operator.dims[j+1:]) for j in range(operator.d))
    kernel = _kernel()
    block = 256
    grid = ((n + block-1)//block,)

    def matvec(x):
        if x.shape != (n,) or x.dtype != torch.float64 or x.device != operator.device:
            raise ValueError('Expected a matching FP64 vector')
        x = x.contiguous()
        y = torch.empty_like(x)
        kernel[grid](x, y, operator.up, operator.down, operator.coupling, n,
                     operator.d, operator.n, strides, operator.name == 'overflow', block,
                     num_warps=4, enable_fp_fusion=False)
        return y

    return matvec
