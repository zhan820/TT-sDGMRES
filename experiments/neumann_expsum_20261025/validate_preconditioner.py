"""Independent dense checks at n=4,d=3 only, never production size."""
from __future__ import annotations

import json

from experiments.neumann_papertruncation_20261024.shared import core, torch, np, add_tt
from experiments.neumann_papertruncation_20261024.problem import build_problem
from experiments.neumann_papertruncation_20261024.validate_problem import dense, independent_matrix
from .preconditioner import NeumannExponentialSum, logarithmic_quadrature, source_sinc_quadrature


def main():
    n, d = 4, 3
    p = build_problem(n, d)
    # Delete both manufactured reference and RHS from the constructor's view.
    view = {k: v for k, v in p.items() if k not in ("b", "reference")}
    preconditioner = NeumannExponentialSum(view, spectral_tolerance=1e-3, summation="deterministic")
    a = independent_matrix(n, d, 1.)
    eig, u = torch.linalg.eigh(a)
    inverse = torch.zeros_like(eig)
    inverse[1:] = 1/eig[1:]
    approx = np.sum(np.exp(-eig[1:].numpy()[:, None]*preconditioner.nodes[None, :])
                    *preconditioner.weights[None, :], axis=1)
    response = torch.cat((torch.zeros(1, dtype=torch.float64), torch.as_tensor(approx)))
    bmatrix = (u*response) @ u.T
    generator = torch.Generator().manual_seed(927)
    x = core.gaussian_tt((n,)*d, (1, 2, 2, 1), generator)
    y = preconditioner(x)
    yd, xd = dense(y), dense(x)
    relative = float(torch.linalg.vector_norm(yd-bmatrix@xd)/torch.linalg.vector_norm(bmatrix@xd))
    qd = dense(p["q"])
    null_norm = core.norm_tt(preconditioner(p["q"]))
    commutation = core.norm_tt(add_tt(p["action"](y), core.scale_left(preconditioner(p["action"](x)), -1)))
    commutation /= core.norm_tt(p["action"](y))
    null_component = abs(core.inner_tt(p["q"], y))/core.norm_tt(y)
    assert relative < 2e-10, relative
    assert null_norm < 1e-10, null_norm
    assert commutation < 3e-10, commutation
    assert null_component < 1e-13, null_component
    source = NeumannExponentialSum(view, summation="source_stta", seed=714)
    source_y = source(x)
    source_relative = float(torch.linalg.vector_norm(dense(source_y)-bmatrix@xd)
                            /torch.linalg.vector_norm(bmatrix@xd))
    source_null = core.norm_tt(source(p["q"]))
    assert source_relative < 3e-10, source_relative
    assert source_null < 1e-10, source_null
    # Every production interval is validated with independent scalar sampling.
    intervals = []
    for nn in (128, 256, 512, 1024):
        lo = np.sin(np.pi/(2*nn))**2/5
        hi = np.cos(np.pi/(2*nn))**2
        nodes, weights, info = logarithmic_quadrature(lo, hi, 1e-3)
        probe = np.geomspace(lo, hi, 14017)
        defect = float(np.max(np.abs(probe*(np.exp(-probe[:, None]*nodes)*weights).sum(axis=1)-1)))
        assert defect < 1e-3
        q8nodes, q8weights, q8info = source_sinc_quadrature(lo, hi, 8)
        q8defect = float(np.max(np.abs(probe*(np.exp(-probe[:, None]*q8nodes)*q8weights).sum(axis=1)-1)))
        assert q8defect < .05
        intervals.append(dict(n=nn, log_laplace_terms=len(nodes), log_laplace_sampled_defect=defect,
                              source_q8_terms=len(q8nodes), source_q8_sampled_defect=q8defect))
    print(json.dumps(dict(relative_action_error=relative, Bq_norm=null_norm,
        commutation_relative_error=commutation, null_component_relative=null_component,
        source_STTA_relative_action_error=source_relative, source_STTA_Bq_norm=source_null,
        production_interval_checks=intervals, statistics=preconditioner.statistics()), indent=2))


if __name__ == "__main__":
    main()
