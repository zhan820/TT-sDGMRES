"""Core-only benchmark problems, including a Jordan block of index three."""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/sketch_comparison_20261018"))
import problem_solver as common

np, torch, core = common.np, common.torch, common.core


def setup_problem(n, d, seed, family="neumann"):
    """Forward existing families unchanged and add a core-only index-3 case.

    The new family has total order d and shape (3,n,...,n). Its operator is
    A = I3 kron L + 0.2*J3 kron I, with spatial Neumann Kronecker sum L.
    The reference lies in the invariant complement of the generalized
    nullspace, so b=A*x_star+0.1*(e3 kron q) has Drazin solution x_star.
    """
    if family != "jordan3_neumann":
        return common.setup_problem(n, d, seed, family)
    n, d = int(n), int(d)
    if n < 3 or d < 3:
        raise ValueError("jordan3_neumann requires n>=3 and total order d>=3.")
    core.configure_tt("cpu")
    spatial_d = d - 1
    shape = (3,) + (n,) * spatial_d
    rng = np.random.default_rng(int(seed))
    lap = np.diag(np.r_[1.0, np.full(n - 2, 2.0), 1.0])
    lap += np.diag(-np.ones(n - 1), 1) + np.diag(-np.ones(n - 1), -1)
    local = torch.as_tensor(lap / (4.0 * spatial_d), dtype=torch.float64)
    jordan = torch.diag(torch.full((2,), 0.2, dtype=torch.float64), diagonal=1)
    matrices = [jordan] + [local] * spatial_d

    def action(x):
        # Exact heterogeneous Kronecker-sum action, assembled as TT blocks.
        result = []
        for mu, (g, matrix) in enumerate(zip(x.cores, matrices)):
            acted = torch.einsum("ij,ajb->aib", matrix, g)
            if mu == 0:
                new_g = torch.cat((acted, g), dim=2)
            elif mu == x.d - 1:
                new_g = torch.cat((g, acted), dim=0)
            else:
                new_g = torch.cat((torch.cat((g, torch.zeros_like(g)), dim=2),
                                   torch.cat((acted, g), dim=2)), dim=0)
            result.append(new_g)
        return core.TTN(result)

    grid = np.arange(n) + 0.5
    eig = np.cos(np.pi * grid[:, None] * np.arange(n)[None, :] / n)
    eig[:, 0] /= np.sqrt(n)
    eig[:, 1:] *= np.sqrt(2.0 / n)
    terms, frequency_records, head_records = [], [], []
    for term in range(3):
        head = rng.normal(size=3)
        head /= np.linalg.norm(head)
        factors, frequencies = [head], []
        for mu in range(spatial_d):
            count = min(n - 1, 5)
            freqs = np.sort(rng.choice(np.arange(1, n), size=count, replace=False))
            if mu != term % spatial_d:
                freqs = np.r_[0, freqs]
            weights = rng.normal(size=len(freqs)) / np.sqrt(1.0 + freqs)
            if mu != term % spatial_d:
                weights[0] = 0.8 + 0.2 * rng.normal()
            factor = eig[:, freqs] @ weights
            factor /= np.linalg.norm(factor)
            factors.append(factor)
            frequencies.append([int(k) for k in freqs])
        terms.append(common._rank_one(factors).scaled(float(rng.normal())))
        frequency_records.append(frequencies)
        head_records.append(head.tolist())
    reference = terms[0]
    for term in terms[1:]:
        reference = core.ttn_add(reference, term)
    reference = reference.scaled(1.0 / core.ttn_norm(reference))
    constant_factors = [np.ones(n) / math.sqrt(n)] * spatial_d
    null_basis = [common._rank_one([np.eye(3)[i]] + constant_factors) for i in range(3)]
    constant = null_basis[-1]
    b = core.ttn_axpy(action(reference), constant, 0.1, eps=None)

    operator_cores = []
    for mu, matrix in enumerate(matrices):
        identity = torch.eye(matrix.shape[0], dtype=torch.float64)
        if mu == 0:
            mpo = torch.stack((matrix, identity), dim=-1).unsqueeze(0)
        elif mu == d - 1:
            mpo = torch.stack((identity, matrix), dim=0).unsqueeze(-1)
        else:
            mpo = torch.zeros(2, matrix.shape[0], matrix.shape[1], 2, dtype=torch.float64)
            mpo[0, :, :, 0] = identity
            mpo[1, :, :, 0] = matrix
            mpo[1, :, :, 1] = identity
        operator_cores.append(mpo)
    metadata = {
        "family": family, "n": n, "d": d, "N": math.prod(shape),
        "shape": list(shape), "problem_seed": int(seed), "index": 3,
        "reference_max_rank": max(reference.ranks), "reference_terms": 3,
        "operator": "I3 kron (Neumann_sum/(4*(d-1))) + 0.2*J3 kron I",
        "rhs": "A*x_star + 0.1*(e3 kron unit_constant)",
        "local_frequencies": frequency_records, "reference_heads": head_records,
        "dense_global_objects": False,
    }
    return dict(shape=shape, b=b, reference=reference, action=action,
                operator_cores=tuple(operator_cores), index=3, constant=constant,
                null_basis=null_basis, metadata=metadata)
