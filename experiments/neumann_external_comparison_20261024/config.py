"""Same original Neumann problem and metric for five independently named solvers."""
from experiments.five_case_comparison_20261023.config import DEFAULT_SOLVER

METHODS = ("ours", "paper_sgmres", "amen", "mals", "tt_dgmres")
LABELS = {
    "ours": "Our TT-sDGMRES (ell=1, adaptive)",
    "paper_sgmres": "Enhanced TT-sGMRES on A^2 x = A b",
    "amen": "AMEn (zero-mean Neumann formulation)",
    "mals": "MALS / two-site DMRG (zero-mean)",
    "tt_dgmres": "TT-DGMRES",
}
CONFIG = dict(DEFAULT_SOLVER, max_iterations=60, cycle_length=60,
              max_restarts=0, reuse_operator_power=False,
              max_sweeps=20, stta_rank=50, stta_oversampling=20,
              local_workspace_bytes=512 * 1024**2)
