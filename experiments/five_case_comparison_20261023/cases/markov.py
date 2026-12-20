"""Case 4: manufactured response of an interacting finite-state Markov chain.

Q=-A uses the row-generator convention. Local forward/backward cyclic jumps
ensure irreducibility; simultaneous adjacent events P (x) R couple components.
R is an involutive swap permutation which does not commute with the cyclic P.
All transitions are permutations, so the stationary distribution is uniform.
This is a synthetic interacting cyclic-state network, not a calibrated queue.
"""
from ._common import parameters, cyclic_shift, nearest_neighbor_mpo, finish, torch

DEFAULTS = dict(n=12, d=6, seed=2026, reference_terms=3,
                null_component=0.1, forward_rate=1.0, backward_rate=0.2,
                interaction_rate=0.7, rate_modulation=0.2)

# 本算例单独的求解参数；留空时使用总配置。
# 例如 {"tolerance": 1e-6, "max_iterations": 100, "basis_round_tolerance": 1e-9}
SOLVER_OVERRIDES = {}


def build(**overrides):
    p = parameters(DEFAULTS, overrides)
    if not 0 < float(p["forward_rate"]) < float("inf"):
        raise ValueError("forward_rate must be positive and finite")
    for key in ("backward_rate", "interaction_rate"):
        if not 0 <= float(p[key]) < float("inf"):
            raise ValueError(f"{key} must be nonnegative and finite")
    if not 0 <= float(p["rate_modulation"]) < 1:
        raise ValueError("rate_modulation must be in [0,1)")
    n, d = p["n"], p["d"]
    eye = torch.eye(n, dtype=torch.float64)
    shift = cyclic_shift(n)
    swap = eye.clone()
    swap[[0, 1]] = swap[[1, 0]]
    local_terms = []
    for mu in range(d):
        factor = 1. + p["rate_modulation"] * (2. * mu / max(1, d - 1) - 1.)
        local = factor * (p["forward_rate"] * (eye - shift) + p["backward_rate"] * (eye - shift.T))
        if mu < d - 1:
            local = local + p["interaction_rate"] * eye
        local_terms.append(local)
    scale = 2. * ((p["forward_rate"] + p["backward_rate"]) * d * (1. + p["rate_modulation"])
                  + p["interaction_rate"] * (d - 1))
    bonds = [[(-p["interaction_rate"] * shift / scale, swap)] for _ in range(d - 1)]
    mpo = nearest_neighbor_mpo([local / scale for local in local_terms], bonds)
    return finish("markov", p, mpo, 1,
                  "A=-Q; cyclic local jumps and synchronized adjacent P kron R jumps",
                  {"generator_convention": "row: Q*1=0; pi^T*Q=0", "stationary_distribution": "uniform",
                   "application": "manufactured centered Poisson response of a synthetic interacting Markov network",
                   "symmetric": False, "normalization": scale})
