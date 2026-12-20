"""Small independent dense/TT backward-error checks; no reference metrics."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.neumann_papertruncation_20261024.shared import core, torch, np
from experiments.neumann_papertruncation_20261024.problem import build_problem
from experiments.neumann_papertruncation_20261024.neumann_kernels import structured_action
from experiments.neumann_dense_pair_20261026.dense_problem import tt_to_dense
from experiments.neumann_backward_pair_20261026.metrics import build_dense_view, evaluate_dense, evaluate_tt
from threadpoolctl import threadpool_limits


class NoOracle(dict):
    def __getitem__(self, key):
        if key in ("q", "reference"):
            raise AssertionError("Backward-error evaluation accessed "+key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in ("q", "reference"):
            raise AssertionError("Backward-error evaluation accessed "+key)
        return super().get(key, default)


def main():
    with threadpool_limits(limits=1):
        original = build_problem(4, d=3)
        del original["reference"], original["q"]
        p = NoOracle(original)
        p["action"] = lambda x: structured_action(p, x)
        p["_abnorm"] = core.norm_tt(p["action"](p["b"]))
        dense = build_dense_view(p)
        assert "reference" not in dense and "q" not in dense
        generator = torch.Generator().manual_seed(20261026)
        x = core.gaussian_tt((4,4,4), (1,2,2,1), generator)
        x = core.scale_left(x, 1/core.norm_tt(x))
        vector = tt_to_dense(x)

        tt_calls, dense_calls = [0], [0]
        original_tt_action, original_dense_action = p["action"], dense["action"]
        def counted_tt(v):
            tt_calls[0] += 1
            return original_tt_action(v)
        def counted_dense(v):
            dense_calls[0] += 1
            return original_dense_action(v)
        p["action"], dense["action"] = counted_tt, counted_dense
        mt, md = evaluate_tt(x, p), evaluate_dense(vector, dense)
        expected_keys = {"spectral_backward_error", "transformed_relative_residual",
                         "transformed_residual_norm", "solution_norm"}
        assert set(mt) == set(md) == expected_keys
        assert tt_calls[0] == dense_calls[0] == 2

        # A separate 64-by-64 explicit Kronecker matrix exists only in this
        # small validator, not in either metric implementation or benchmark.
        local = np.diag([1.,2.,2.,1.])-np.diag(np.ones(3),1)-np.diag(np.ones(3),-1)
        eye = np.eye(4)
        A = (np.kron(np.kron(local,eye),eye)+np.kron(np.kron(eye,local),eye)
             +np.kron(np.kron(eye,eye),local))/12
        rhs = dense["b"]
        transformed_norm = float(np.linalg.norm(A@(rhs-A@vector)))
        abnorm = float(np.linalg.norm(A@rhs))
        xnorm = float(np.linalg.norm(vector))
        spectral = float(np.linalg.norm(A,2))
        direct = dict(spectral_backward_error=transformed_norm/(spectral**2*xnorm+abnorm),
            transformed_relative_residual=transformed_norm/abnorm,
            transformed_residual_norm=transformed_norm, solution_norm=xnorm)
        cross = max(abs(mt[k]-md[k]) for k in expected_keys)
        direct_error = max(abs(md[k]-direct[k]) for k in expected_keys)
        assert cross < 2e-13 and direct_error < 2e-13, (cross,direct_error)
        assert abs(p["_abnorm"]-abnorm) < 2e-13
    checks = dict(reference_and_q_deleted=True,access_traps_passed=True,
        returned_metric_keys=sorted(expected_keys),two_actions_per_evaluation=True,
        dense_vs_TT_max_absolute_difference=cross,
        explicit_matrix_formula_max_absolute_difference=direct_error,
        Abnorm_cached_before_evaluation=True)
    print(json.dumps(dict(passed=True,checks=checks),indent=2))
    return checks


if __name__ == "__main__":
    main()
