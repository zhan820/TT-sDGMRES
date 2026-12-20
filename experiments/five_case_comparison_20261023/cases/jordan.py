"""Case 5: fixed n^d size with tunable Drazin index.

A = B (x) I + I (x) L_spatial, B=diag(gamma*J_a(0), positive diagonal).
The first mode has length n, not a, so default total size remains 12**6.
The generalized zero space is span{e_1,...,e_a} (x) constant_spatial.
"""
import math
from ._common import (parameters, neumann_laplacian, nearest_neighbor_mpo,
                      finish, rank_one, torch, np)

DEFAULTS = dict(n=12, d=6, seed=2026, reference_terms=3,
                null_component=0.1, jordan_index=3, jordan_strength=0.2,
                tail_min=0.25, tail_max=0.75)

# 本算例单独的求解参数；留空时使用总配置。
# 例如 {"tolerance": 1e-6, "max_iterations": 100, "basis_round_tolerance": 1e-9}
SOLVER_OVERRIDES = {}


def build(**overrides):
    p = parameters(DEFAULTS, overrides)
    n, d = p["n"], p["d"]
    a = int(p["jordan_index"])
    if a != p["jordan_index"] or not 1 <= a <= n:
        raise ValueError("jordan_index must be an integer in [1,n]")
    if not 0 < float(p["jordan_strength"]) < float("inf"):
        raise ValueError("jordan_strength must be positive and finite")
    if not 0 < float(p["tail_min"]) <= float(p["tail_max"]) < float("inf"):
        raise ValueError("Require 0 < tail_min <= tail_max < infinity")
    head = torch.zeros((n, n), dtype=torch.float64)
    for j in range(a - 1):
        head[j, j + 1] = p["jordan_strength"]
    if a < n:
        head[a:, a:] = torch.diag(torch.linspace(p["tail_min"], p["tail_max"], n - a, dtype=torch.float64))
    local = neumann_laplacian(n) / (4. * (d - 1))
    mpo = nearest_neighbor_mpo([head] + [local] * (d - 1))
    null_basis = [rank_one([np.eye(n)[j]] + [np.ones(n) / math.sqrt(n)] * (d - 1)) for j in range(a)]
    return finish("jordan", p, mpo, a,
                  "diag(gamma*J_a, positive tail) kron I + I kron Neumann_spatial_sum/(4*(d-1))",
                  {"boundary": "Neumann in spatial modes", "symmetric": a == 1,
                   "jordan_mode_size": n, "nilpotent_block_size": a,
                   "reference_range_condition": "every rank-one term has a zero-mean spatial factor"},
                  spatial_start=1, null_basis=null_basis)
