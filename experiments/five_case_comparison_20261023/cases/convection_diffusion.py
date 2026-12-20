"""Case 3: periodic divergence-free variable-velocity convection diffusion.

Every adjacent pair contributes C_mu D_(mu+1) + D_mu C_(mu+1),
where C is skew centered periodic differentiation and D is a sine profile.
Both row and column sums vanish. Positive diffusion gives index one.
"""
from ._common import parameters, cyclic_shift, nearest_neighbor_mpo, finish, torch

DEFAULTS = dict(n=12, d=6, seed=2026, reference_terms=3,
                null_component=0.1, diffusion=0.05, convection=1.0)

# 本算例单独的求解参数；留空时使用总配置。
# 例如 {"tolerance": 1e-6, "max_iterations": 100, "basis_round_tolerance": 1e-9}
SOLVER_OVERRIDES = {}


def build(**overrides):
    p = parameters(DEFAULTS, overrides)
    if not 0 < float(p["diffusion"]) < float("inf"):
        raise ValueError("diffusion must be positive and finite")
    if not 0 <= float(p["convection"]) < float("inf"):
        raise ValueError("convection must be nonnegative and finite")
    n, d = p["n"], p["d"]
    shift = cyclic_shift(n)
    eye = torch.eye(n, dtype=torch.float64)
    # h=1/n: retain physical relative scaling of diffusion and convection.
    lap = n * n * (2. * eye - shift - shift.T)
    derivative = 0.5 * n * (shift - shift.T)
    diagonal = torch.diag(torch.sin(2. * torch.pi * torch.arange(n, dtype=torch.float64) / n))
    scale = 4. * p["diffusion"] * d * n * n + 2. * p["convection"] * (d - 1) * n
    bonds = [[(p["convection"] * derivative / scale, diagonal),
              (p["convection"] * diagonal / scale, derivative)] for _ in range(d - 1)]
    mpo = nearest_neighbor_mpo([p["diffusion"] * lap / scale] * d, bonds)
    return finish("convection_diffusion", p, mpo, 1,
                  "periodic diffusion + divergence-free adjacent sine-velocity centered convection",
                  {"boundary": "periodic", "symmetric": p["convection"] == 0,
                   "normalization": scale, "velocity": "beta_mu = convection * sum of sine profiles in adjacent coordinates"})
