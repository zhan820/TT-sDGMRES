"""Case 2: positive separable neighbor-dependent diffusion coefficients.

    A = [sum_mu L_mu + coupling*sum_(mu,mu+1)
         (L_mu D_(mu+1) + D_mu L_(mu+1))] / scale.

D is positive diagonal. Each term is symmetric PSD and annihilates constants;
the uncoupled connected Laplacian makes the zero eigenvalue simple.
"""
from ._common import parameters, neumann_laplacian, nearest_neighbor_mpo, finish, torch

DEFAULTS = dict(n=12, d=6, seed=2026, reference_terms=3,
                null_component=0.1, coupling=0.8, contrast=0.85)

# 本算例单独的求解参数；留空时使用总配置。
# 例如 {"tolerance": 1e-6, "max_iterations": 100, "basis_round_tolerance": 1e-9}
SOLVER_OVERRIDES = {}


def build(**overrides):
    p = parameters(DEFAULTS, overrides)
    if not 0 <= float(p["coupling"]) < float("inf"):
        raise ValueError("coupling must be nonnegative and finite")
    if not 0 <= float(p["contrast"]) < 1:
        raise ValueError("contrast must be in [0,1) to keep coefficients positive")
    n, d = p["n"], p["d"]
    grid = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    diagonal = torch.diag(1. + p["contrast"] * torch.cos(2. * torch.pi * grid))
    lap = neumann_laplacian(n)
    scale = 4. * d * (1. + 2. * p["coupling"] * (1. + p["contrast"]))
    bonds = [[(p["coupling"] * lap / scale, diagonal),
              (p["coupling"] * diagonal / scale, lap)] for _ in range(d - 1)]
    mpo = nearest_neighbor_mpo([lap / scale] * d, bonds)
    return finish("coupled_diffusion", p, mpo, 1,
                  "positive neighbor-dependent diffusion: sum L + coupling*sum(L kron D + D kron L)",
                  {"boundary": "homogeneous Neumann", "symmetric": True,
                   "normalization": scale, "coefficient_diagonal_min": float(torch.diag(diagonal).min())})
