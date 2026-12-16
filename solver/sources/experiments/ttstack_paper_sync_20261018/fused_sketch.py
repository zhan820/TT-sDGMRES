"""Direct TTStack sketches of TT operator chains, without product TT cores.

The one-operator contraction follows Cazeaux--Dupuy--Figueroa Justiniano,
``Linear-scaling Tensor Train Sketching``, Section 5.2.2 and Figure 4.
Its extension here to A**exponent retains one environment rank per operator
layer; it never forms A**exponent, a product MPO core, or an A**exponent x
vector core.  Each site contracts the random core, the operator layers from
top to bottom, and the input vector core, then moves right to left.

Workspace predictions cover explicit torch tensors, not BLAS packing.
Independent TTStack blocks are batched if necessary.  As in the existing
bounded sketch routines, an impossibly small target uses batch size one and
reports that the target was not met rather than silently changing the map.
"""
from __future__ import annotations

import math
import operator as _operator

import torch


def _tensor(value, ndim, name):
    if not isinstance(value, torch.Tensor) or value.ndim != ndim:
        raise TypeError(f"{name} must be a {ndim}-way torch tensor")
    if value.dtype != torch.float64 or value.device.type != "cuda":
        raise TypeError(f"{name} must use CPU torch.float64")


def _validate(sketch, operator_cores, x, exponent):
    try:
        exponent = _operator.index(exponent)
    except TypeError as error:
        raise TypeError("exponent must be an integer") from error
    if exponent < 0:
        raise ValueError("exponent must be nonnegative")
    if not hasattr(sketch, "cores"):
        raise TypeError("direct contraction requires TTStack random cores")
    vector = tuple(x.cores if hasattr(x, "cores") else x)
    matrices = tuple(operator_cores.cores if hasattr(operator_cores, "cores")
                     else operator_cores)
    random = tuple(sketch.cores)
    if not vector or len(vector) != len(random) or len(vector) != len(matrices):
        raise ValueError("vector, operator and sketch must have the same positive order")
    if len(sketch.shape) != len(vector):
        raise ValueError("sketch shape and cores have different orders")
    if int(sketch.blocks) < 1 or int(sketch.rows) < 1:
        raise ValueError("sketch blocks and rows must be positive")
    xl = hl = 1
    for mu, (g, h, c, n) in enumerate(zip(vector, matrices, random, sketch.shape)):
        _tensor(g, 3, f"vector core {mu}")
        _tensor(h, 4, f"operator core {mu}")
        _tensor(c, 4, f"random core {mu}")
        if min(*g.shape, *h.shape, *c.shape) < 1:
            raise ValueError("all core dimensions must be positive")
        if g.shape[0] != xl or h.shape[0] != hl:
            raise ValueError(f"inconsistent vector or MPO bond at mode {mu}")
        xl, hl = g.shape[-1], h.shape[-1]
        if c.shape[0] != sketch.blocks or c.shape[2] != n:
            raise ValueError(f"random core shape disagrees with sketch at mode {mu}")
        if mu and random[mu - 1].shape[-1] != c.shape[1]:
            raise ValueError(f"inconsistent random-core bond at mode {mu}")
        if exponent == 0:
            if g.shape[1] != n:
                raise ValueError("identity action requires matching physical sizes")
        elif h.shape[1] != n or h.shape[2] != g.shape[1]:
            raise ValueError(f"operator physical sizes disagree at mode {mu}")
        if exponent > 1 and h.shape[1] != h.shape[2]:
            raise ValueError("repeated operator powers require square local modes")
    if xl != 1 or hl != 1 or random[-1].shape[-1] != 1:
        raise ValueError("vector, operator and random TT right boundaries must be one")
    if random[0].shape[1] * sketch.blocks != sketch.rows:
        raise ValueError("sketch rows must equal blocks times its output rank")
    return vector, matrices, random, exponent


def _plan(vector, matrices, random, blocks, exponent, budget):
    # Each local operator matrix is a permutation/reshape of the original
    # MPO core, never a product of operator cores. Reserve copies even when
    # a boundary or stride pattern makes one unnecessary.
    operator_copies = sum(h.numel() for h in matrices) * 8
    plans = []
    for g, h, c in zip(vector, matrices, random):
        xl, nx, xr = g.shape
        hl, no, ni, hr = h.shape
        rl, rr = c.shape[1], c.shape[3]
        previous = rr * hr**exponent * xr
        following = rl * hl**exponent * xl
        # The input-vector permutation used by the final GEMM is the only
        # vector-sized temporary. Neither of its TT ranks is multiplied.
        fixed = operator_copies + (g.numel() + blocks * (previous + following)) * 8
        size = rl * no * hr**exponent * xr
        scratch = size
        for layer in range(exponent):
            next_size = rl * hl**(layer + 1) * ni * hr**(exponent - layer - 1) * xr
            # Old intermediate, a possible permutation copy, and GEMM result.
            scratch = max(scratch, 2 * size + next_size)
            size = next_size
        scratch = max(scratch, 2 * size + following)
        # Conservatively allow a reshape copy of each random-core batch.
        per_block = (scratch + rl * no * rr) * 8
        batch = min(blocks, max(1, (budget - fixed) // max(1, per_block)))
        plans.append(dict(
            batch_size=int(batch), batches=math.ceil(blocks / batch),
            predicted_bytes=int(fixed + batch * per_block),
            fixed_bytes=int(fixed), per_block_bytes=int(per_block),
        ))
    return plans


def _contract_mode(environment, random_core, operator_matrix, vector_matrix,
                   vector_shape, operator_shape, exponent):
    """One site; all contractions are explicitly ordered binary GEMMs."""
    count, rl, no, rr = random_core.shape
    xl, nx, xr = vector_shape
    hl, _, ni, hr = operator_shape
    # E[b, random_right, h_right_1,...,h_right_p, x_right].
    partial = torch.bmm(
        random_core.reshape(count, rl * no, rr),
        environment.reshape(count, rr, hr**exponent * xr),
    ).reshape(count, rl, no, *([hr] * exponent), xr)
    for layer in range(exponent):
        # Prefix: batch, random_left, already-contracted left MPO bonds.
        # Move the current physical index and current right MPO bond last.
        physical = 2 + layer
        bond = physical + 1
        keep = [axis for axis in range(partial.ndim) if axis not in (physical, bond)]
        keep_shape = [partial.shape[axis] for axis in keep]
        left = partial.permute(*(keep + [physical, bond])).reshape(-1, no * hr)
        contracted = torch.mm(left, operator_matrix)
        del left, partial
        contracted = contracted.reshape(*keep_shape, hl, ni)
        prefix = 2 + layer
        last = contracted.ndim
        order = list(range(prefix)) + [last - 2, last - 1] + list(range(prefix, last - 2))
        partial = contracted.permute(*order)
        del contracted
    # Sum the final physical mode and vector-right rank in one GEMM.
    left = partial.reshape(-1, nx * xr)
    result = torch.mm(left, vector_matrix)
    del left, partial
    return result.reshape(count, rl, *([hl] * exponent), xl)


@torch.no_grad()
def apply_operator_chain(sketch, operator_cores, x, exponent):
    """Return ``sketch @ A**exponent @ x`` from separate TT/MPO cores.

    ``operator_cores[k]`` has layout (h_left, n_out, n_in, h_right).
    ``sketch.cores[k]`` has layout (blocks, rho_left, n_out, rho_right).
    Both ordinary Gaussian and Orthogonal TTStack are supported, including
    capped, varying random ranks.  The exponent-one case also supports
    rectangular local operators; powers greater than one require squares.
    Exponent zero delegates to the sketch's unchanged vector application.
    No stochastic samples or rounding operations occur here.
    """
    vector, matrices, random, exponent = _validate(sketch, operator_cores, x, exponent)
    if exponent == 0:
        return sketch.apply(x)
    blocks = int(sketch.blocks)
    budget = int(getattr(sketch, "max_workspace_bytes", 64 * 1024**2))
    if budget < 1:
        raise ValueError("max_workspace_bytes must be positive")
    plans = _plan(vector, matrices, random, blocks, exponent, budget)
    # (n_out, h_right) -> (h_left, n_in), reused for every layer and batch.
    operator_matrices = [h.permute(1, 3, 0, 2).reshape(h.shape[1] * h.shape[3],
                                                    h.shape[0] * h.shape[2])
                         for h in matrices]
    environment = torch.ones(blocks, *([1] * (exponent + 2)), dtype=torch.float64, device=vector[0].device)
    for mu in range(len(vector) - 1, -1, -1):
        g, h, c, plan = vector[mu], matrices[mu], random[mu], plans[mu]
        result = torch.empty(blocks, c.shape[1], *([h.shape[0]] * exponent),
                             g.shape[0], dtype=torch.float64, device=vector[0].device)
        vector_matrix = g.permute(1, 2, 0).reshape(g.shape[1] * g.shape[2], g.shape[0])
        batch = plan["batch_size"]
        for begin in range(0, blocks, batch):
            end = min(begin + batch, blocks)
            result[begin:end] = _contract_mode(
                environment[begin:end], c[begin:end], operator_matrices[mu],
                vector_matrix, g.shape, h.shape, exponent,
            )
        environment = result
        del result, vector_matrix
    output = environment.reshape(sketch.rows) * sketch.scale
    peak = max(plan["predicted_bytes"] for plan in plans)
    metadata = getattr(sketch, "metadata", None)
    if metadata is not None:
        metadata.update(
            fused_contraction="right-to-left; random core, separate operator layers, vector core",
            fused_operator_layout="(h_left, n_out, n_in, h_right)",
            fused_last_exponent=exponent,
            fused_assembled_product_cores=False,
            fused_assembled_operator_power=False,
            fused_last_mode_batch_sizes=[plan["batch_size"] for plan in plans],
            fused_last_mode_batches=[plan["batches"] for plan in plans],
            fused_last_mode_temp_prediction_bytes=[plan["predicted_bytes"] for plan in plans],
            fused_last_max_temp_prediction_bytes=peak,
            fused_max_temp_prediction_bytes=max(peak, metadata.get("fused_max_temp_prediction_bytes", 0)),
            fused_last_batched=any(plan["batches"] > 1 for plan in plans),
            fused_workspace_target_bytes=budget,
            fused_last_workspace_target_met=peak <= budget,
            fused_workspace_prediction_scope="explicit torch temporaries; excludes input/persistent factors and BLAS packing",
        )
    return output
