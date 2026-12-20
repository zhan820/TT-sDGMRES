"""Small independently assembled n=4,d=3 validation; not a formal experiment."""
from pathlib import Path
import json
import sys
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import scipy.linalg as la
from experiments.jordan_index2_comparison_20261027.problem import build_problem, local_matrices, apply_mpo
from experiments.jordan_index2_comparison_20261027.metrics import build_dense_view, evaluate_dense, evaluate_tt, transformed_rhs_norm
from experiments.neumann_dense_pair_20261026.dense_problem import tt_to_dense
from experiments.neumann_papertruncation_20261024.shared import core, add_tt


def main():
    reports = []
    for a in (1, 2, 3):
        p = build_problem(4, d=3, jordan_index=a)
        h, local = local_matrices(4, 3, p["metadata"]["parameters"])
        h, local = h.numpy(), local.numpy()
        I = np.eye(4)
        A = np.kron(np.kron(h, I), I)+np.kron(np.kron(I, local), I)+np.kron(np.kron(I, I), local)
        data = build_dense_view(p)
        p["_abnorm"] = transformed_rhs_norm(p)
        ref, b = tt_to_dense(p["reference"]), tt_to_dense(p["b"])
        rng = np.random.default_rng(917+a)
        probe = rng.normal(size=len(b))
        assert np.linalg.norm(data["action"](probe)-A@probe) < 2e-13*np.linalg.norm(probe)
        generic = tt_to_dense(apply_mpo(p["operator_cores"], p["reference"]))
        structured = tt_to_dense(p["action"](p["reference"]))
        assert np.linalg.norm(generic-A@ref) < 1e-13
        assert np.linalg.norm(structured-A@ref) < 1e-13
        ranks = [int(np.linalg.matrix_rank(np.linalg.matrix_power(A, j), tol=1e-10)) for j in range(a+2)]
        assert ranks[a-1] > ranks[a] == ranks[a+1]
        norm_direct = float(la.svdvals(A)[0])
        assert abs(norm_direct-data["operator_norm"]) < 2e-13
        Q = np.stack([tt_to_dense(q) for q in p["null_basis"]], axis=1)
        U = la.null_space(Q.T)
        independently_solved = U @ la.solve(U.T @ A @ U, U.T @ b)
        assert np.linalg.norm(independently_solved-ref) < 3e-12
        inconsistency = float(abs(Q[:, -1] @ b))
        assert abs(inconsistency-.1) < 1e-13
        reference_metric = evaluate_tt(p["reference"], p)
        assert reference_metric["spectral_backward_error"] < 3e-14
        assert reference_metric["relative_generalized_nullspace_component"] < 2e-14
        # A nontrivial candidate is used to compare metrics without cancellation.
        candidate = core.scale_left(p["reference"], .7)
        tt_metric = evaluate_tt(candidate, p)
        dense_metric = evaluate_dense(tt_to_dense(candidate), data)
        for key in ("spectral_backward_error", "transformed_relative_residual", "transformed_residual_norm", "solution_norm"):
            assert abs(tt_metric[key]-dense_metric[key]) < 1e-12*max(1., abs(dense_metric[key]))
        polluted = add_tt(p["reference"], core.scale_left(p["null_basis"][0], .2))
        pollution_metric = evaluate_tt(polluted, p)
        assert pollution_metric["spectral_backward_error"] < 3e-14
        assert pollution_metric["generalized_nullspace_component"] > .199999999
        reports.append(dict(index=a, small_shape=[4,4,4], ranks_of_A_powers=ranks,
            spectral_norm=norm_direct, independent_drazin_error=float(np.linalg.norm(independently_solved-ref)),
            input_inconsistency_coefficient=inconsistency,
            reference_jordan_channel_energy_fractions=p["metadata"]["reference_jordan_channel_energy_fractions"],
            active_nonnormal_coupling_ratio=p["metadata"]["nilpotent_coupling_norm_over_Ax"],
            actual_metric_agreement=True, nullspace_diagnostic_detects_pollution=True,
            status="PASS"))
    destination = Path(__file__).resolve().parent/"problem_validation.json"
    destination.write_text(json.dumps(reports, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
