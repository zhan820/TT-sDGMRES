"""Single-launch FP64 version of baseline_pkg.problem.NeumannOperator.

Warm up with make_matvec(operator, b)(b) on the actual grid before timing.
The 5^3 smoke test and 12^7 benchmark compile different specializations.
"""
import functools
import math

import torch


@functools.lru_cache(maxsize=1)
def _kernel():
    # Triton must see tl in the kernel's globals. CPU checks need no Triton.
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def fused_neumann(X, Y, Weights, N: tl.constexpr, D: tl.constexpr,
                      Sizes: tl.constexpr, Strides: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < N
        center = tl.load(X + i, mask=valid, other=0.0)
        total = tl.full((BLOCK,), 0.0, tl.float64)
        for axis in tl.static_range(0, D):
            # C-order flattening. Missing neighbors equal the center, giving
            # zero outward difference at both ends of a Neumann path.
            coord = (i // Strides[axis]) % Sizes[axis]
            right = tl.load(X + i + Strides[axis],
                            mask=valid & (coord < Sizes[axis] - 1), other=center)
            left = tl.load(X + i - Strides[axis],
                           mask=valid & (coord > 0), other=center)
            total += ((center - right) - (left - center)) * tl.load(Weights + axis)
        tl.store(Y + i, total, mask=valid)

    return fused_neumann


def make_matvec(operator, like):
    """Return x -> A x for a flat vector. Use the original CPU implementation."""
    if like.dtype != torch.float64 or operator.dtype != like.dtype or operator.device != like.device:
        raise ValueError('Expected matching float64 device and dtype')
    if like.device.type == 'cpu':
        return operator.__matmul__
    dims = tuple(operator.dims)
    n = math.prod(dims)
    if like.device.type != 'cuda' or not 0 < n < 2**30:
        raise ValueError('The fused stencil requires CUDA and a grid fitting int32 offsets')
    strides = tuple(math.prod(dims[j+1:]) for j in range(len(dims)))
    # Keep the scale in float64, including the non-binary-exact factor 1/28.
    weights = (operator.weights / operator.scale).contiguous()
    kernel = _kernel()
    block = 256
    grid = ((n + block - 1) // block,)

    def matvec(x):
        if x.shape != (n,) or x.dtype != torch.float64 or x.device != weights.device:
            raise ValueError('Expected a length-N float64 vector on the operator device')
        x = x.contiguous()
        y = torch.empty_like(x)
        kernel[grid](x, y, weights, n, len(dims), dims, strides, block,
                     num_warps=4, enable_fp_fusion=False)
        return y

    return matvec
