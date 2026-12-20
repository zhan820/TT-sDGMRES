"""Exact sparse-physical contractions for S A**p x, p=1 or 2.

This uses the axis order and contraction sequence of
experiments/ttstack_paper_sync_20261018/fused_sketch.py.  Only the local
``left @ operator_matrix`` kernel changes to sparse CSR multiplication.
Every call reconstructs its own transposed CSR factors from the supplied MPO
cores.  There is no cross-iteration cache and no A**2 MPO/product TT vector.
Exact zeros are omitted; no numerical sparsification threshold is applied.
"""
from __future__ import annotations

import math

try:
    from .shared import ROOT, torch
except ImportError:
    from shared import ROOT, torch
from experiments.ttstack_paper_sync_20261018 import fused_sketch as generic


DEPENDENCY_FILES = [
    "experiments/neumann_papertruncation_20261024/shared.py",
    "experiments/ttstack_paper_sync_20261018/fused_sketch.py",
]


def _plan(vector, matrices, random, blocks, exponent, budget):
    """Reserve CSR data, dense conversion scratch, and explicit SpMM copies.

    Input MPO/random/vector cores are persistent and excluded.  CSR data and
    its index arrays are temporary per application.  Counting exact nonzeros
    scans the local physical matrices but performs no approximation.
    """
    operator_copies = sum(h.numel() for h in matrices)*8
    sparse_bytes = sum(16*int(torch.count_nonzero(h)) + 8*(h.shape[0]*h.shape[2]+1)
                       for h in matrices)
    plans = []
    for g, h, c in zip(vector, matrices, random):
        xl, nx, xr = g.shape
        hl, no, ni, hr = h.shape
        rl, rr = c.shape[1], c.shape[3]
        previous, following = rr*hr**exponent*xr, rl*hl**exponent*xl
        fixed = operator_copies+sparse_bytes+(g.numel()+blocks*(previous+following))*8
        size = rl*no*hr**exponent*xr
        scratch = size
        for layer in range(exponent):
            next_size = rl*hl**(layer+1)*ni*hr**(exponent-layer-1)*xr
            # partial -> permuted left -> contiguous transpose; then SpMM;
            # its transposed output is made contiguous before axis reshaping.
            scratch = max(scratch, 3*size, size+next_size, 2*next_size)
            size = next_size
        scratch = max(scratch, 2*size+following)
        per_block = (scratch+rl*no*rr)*8
        batch = min(blocks, max(1, (budget-fixed)//max(1, per_block)))
        plans.append(dict(batch_size=int(batch), batches=math.ceil(blocks/batch),
            predicted_bytes=int(fixed+batch*per_block), fixed_bytes=int(fixed),
            per_block_bytes=int(per_block), csr_total_bytes=int(sparse_bytes)))
    return plans


def _contract_mode(environment, random_core, operator_transpose_csr, vector_matrix,
                   vector_shape, operator_shape, exponent):
    count, rl, no, rr = random_core.shape
    xl, nx, xr = vector_shape
    hl, _, ni, hr = operator_shape
    partial = torch.bmm(random_core.reshape(count, rl*no, rr),
        environment.reshape(count, rr, hr**exponent*xr)
    ).reshape(count, rl, no, *([hr]*exponent), xr)
    for layer in range(exponent):
        physical, bond = 2+layer, 3+layer
        keep = [axis for axis in range(partial.ndim) if axis not in (physical, bond)]
        keep_shape = [partial.shape[axis] for axis in keep]
        left = partial.permute(*(keep+[physical, bond])).reshape(-1, no*hr)
        dense_rhs = left.T.contiguous()
        del left, partial
        applied = torch.sparse.mm(operator_transpose_csr, dense_rhs)
        del dense_rhs
        contracted = applied.T.contiguous()
        del applied
        contracted = contracted.reshape(*keep_shape, hl, ni)
        prefix, last = 2+layer, contracted.ndim
        order = list(range(prefix))+[last-2, last-1]+list(range(prefix, last-2))
        partial = contracted.permute(*order)
        del contracted
    left = partial.reshape(-1, nx*xr)
    result = torch.mm(left, vector_matrix)
    del left, partial
    return result.reshape(count, rl, *([hl]*exponent), xl)


@torch.no_grad()
def apply_operator_chain(sketch, operator_cores, x, exponent):
    """Return S A**p x using per-call exact local sparse CSR factors.

    Real CPU float64, ordinary Gaussian or orthogonal TTStack, p in {1,2}.
    A sparse physical multiplication changes floating-point summation order;
    algebra and output scaling coincide with the generic dense contraction.
    """
    vector, matrices, random, exponent = generic._validate(sketch, operator_cores, x, exponent)
    if exponent not in (1, 2):
        raise ValueError("Sparse physical contraction supports exponent 1 or 2")
    blocks = int(sketch.blocks)
    budget = int(getattr(sketch, "max_workspace_bytes", 64*1024**2))
    if budget < 1:
        raise ValueError("max_workspace_bytes must be positive")
    plans = _plan(vector, matrices, random, blocks, exponent, budget)
    operator_transposes = []
    for h in matrices:
        # Same (out,right)->(left,in) unfolding, then CSR of its transpose.
        unfolded = h.permute(1, 3, 0, 2).reshape(h.shape[1]*h.shape[3],
                                               h.shape[0]*h.shape[2])
        operator_transposes.append(unfolded.T.contiguous().to_sparse_csr())
        del unfolded
    environment = torch.ones(blocks, *([1]*(exponent+2)), dtype=torch.float64)
    for mu in range(len(vector)-1, -1, -1):
        g, h, c, plan = vector[mu], matrices[mu], random[mu], plans[mu]
        result = torch.empty(blocks, c.shape[1], *([h.shape[0]]*exponent),
                             g.shape[0], dtype=torch.float64)
        vector_matrix = g.permute(1, 2, 0).reshape(g.shape[1]*g.shape[2], g.shape[0])
        for begin in range(0, blocks, plan["batch_size"]):
            end = min(begin+plan["batch_size"], blocks)
            result[begin:end] = _contract_mode(environment[begin:end], c[begin:end],
                operator_transposes[mu], vector_matrix, g.shape, h.shape, exponent)
        environment = result
        del result, vector_matrix
    output = environment.reshape(sketch.rows)*sketch.scale
    peak = max(plan["predicted_bytes"] for plan in plans)
    metadata = getattr(sketch, "metadata", None)
    if metadata is not None:
        metadata.update(
            fused_contraction="right-to-left; exact sparse physical MPO layers",
            fused_physical_kernel="torch.sparse.mm with per-call transposed CSR",
            fused_sparse_physical=True, fused_sparse_threshold=0.0,
            fused_operator_layout="(h_left, n_out, n_in, h_right)",
            fused_last_exponent=exponent, fused_assembled_product_cores=False,
            fused_assembled_operator_power=False, fused_cross_iteration_cache=False,
            fused_last_csr_conversions=len(matrices),
            fused_last_csr_nnz=[int(a._nnz()) for a in operator_transposes],
            fused_last_mode_batch_sizes=[p["batch_size"] for p in plans],
            fused_last_mode_batches=[p["batches"] for p in plans],
            fused_last_mode_temp_prediction_bytes=[p["predicted_bytes"] for p in plans],
            fused_last_max_temp_prediction_bytes=peak,
            fused_max_temp_prediction_bytes=max(peak, metadata.get("fused_max_temp_prediction_bytes", 0)),
            fused_last_batched=any(p["batches"] > 1 for p in plans),
            fused_workspace_target_bytes=budget, fused_last_workspace_target_met=peak <= budget,
            fused_workspace_prediction_scope="explicit temporaries including per-call CSR; excludes input cores and kernel-internal packing")
    return output
