"""Case 1: singular Neumann-Poisson; edit DEFAULTS to change this case."""
from ._common import parameters, neumann_laplacian, nearest_neighbor_mpo, finish

DEFAULTS = dict(n=12, d=6, seed=2026, reference_terms=3,
                null_component=0.1, diffusion=1.0)

# 本算例单独的求解参数；留空时使用总配置。
# 例如 {"tolerance": 1e-6, "max_iterations": 100, "basis_round_tolerance": 1e-9}
SOLVER_OVERRIDES = {}


def build(**overrides):
    p = parameters(DEFAULTS, overrides)
    if not 0 < float(p["diffusion"]) < float("inf"):
        raise ValueError("diffusion must be positive and finite")
    local = p["diffusion"] * neumann_laplacian(p["n"]) / (4. * p["d"])
    mpo = nearest_neighbor_mpo([local] * p["d"])
    return finish("neumann", p, mpo, 1, "diffusion * Neumann Kronecker sum / (4*d)",
                  {"boundary": "homogeneous Neumann", "symmetric": True})
