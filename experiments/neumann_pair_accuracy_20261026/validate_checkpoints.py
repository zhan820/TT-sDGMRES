"""Small independent prefix-preservation checks; no production timings.

Run serially before a measured experiment. The new monitors always reject
their candidate in the primary tests, so each solver must return exactly the
same eight-direction iterate as its frozen, unobserved predecessor.
"""
from pathlib import Path
import json
import math
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neumann_papertruncation_20261024.shared import core, torch
from experiments.neumann_papertruncation_20261024.problem import build_problem
from experiments.neumann_papertruncation_20261024.neumann_kernels import structured_action
from experiments.neumann_papertruncation_20261024.solver import solve as old_sketch
from experiments.neumann_three_method_comparison_20261026.baseline import solve as old_full
from experiments.neumann_pair_accuracy_20261026.full_solver import solve as new_full
from experiments.neumann_pair_accuracy_20261026.sketched_solver import solve as new_sketch
from threadpoolctl import threadpool_limits


class NoOracle(dict):
    def __getitem__(self, key):
        if key in ("q", "reference"):
            raise AssertionError("Direction construction accessed "+key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in ("q", "reference"):
            raise AssertionError("Direction construction accessed "+key)
        return super().get(key, default)


def relative(x, y):
    difference = core.add_tt(x, core.scale_left(y, -1.))
    return core.norm_tt(difference)/max(core.norm_tt(y), 1e-300)


def main():
    p = build_problem(4, d=3)
    p["action"] = lambda x: structured_action(p, x)
    guarded = NoOracle({k:v for k,v in p.items() if k not in ("q", "reference")})
    cfg = dict(maxit=8, rows=400, block_rank=8, basis_cap=30, rank_cap=30,
        round_eps=1e-10, stop_tol=1e-30, seed=0, max_seconds=120.,
        workspace_mib=256, max_basis_bytes=128*1024**2,
        sketch_workspace_bytes=64*1024**2, checkpoints=[1,2,4,8],native_monitor_gap=10)
    result = {}
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory(
            dir=ROOT/"tmp", prefix="pair_checkpoint_validation_") as temporary:
        root = Path(temporary)
        observations = {"full":[], "sketched":[]}

        def observe(name):
            def callback(x, state):
                assert math.isfinite(core.norm_tt(x))
                assert state["correction_dimension"] in (1,2,4,8)
                assert state["elapsed_seconds"] >= 0
                assert state["started_at_perf_counter"] > 0
                observations[name].append(dict(state))
                return False
            return callback

        full_old, ho, so = old_full(guarded, cfg)
        rng = torch.get_rng_state().clone()
        full_new, hn, sn = new_full(guarded, cfg, monitor=observe("full"))
        assert torch.equal(rng, torch.get_rng_state()), "Checkpoint consumed global random state"
        error_full = relative(full_new, full_old)
        assert error_full < 2e-11, error_full
        assert sn["iterations"] == so["iterations"] == 9
        assert sn["returned_correction_dimension"] == 8
        assert sn["status"] == "iteration_limit" and not sn["actual_accuracy_target_met"]
        assert observations["full"][-1]["final"]
        assert [r["correction_dimension"] for r in observations["full"] if not r["final"]] == [1,2,4,8]
        assert sn["checkpoint_recoveries"] == 4 and sn["monitor_calls"] == 5
        assert sn["monitor_seconds"] > 0 and sn["checkpoint_recovery_seconds"] > 0
        assert sn["orthogonalization_inner_products"] == so["orthogonalization_inner_products"]
        assert [r.get("model_relative_residual") for r in hn] == [r.get("model_relative_residual") for r in ho]
        result["full_eight_direction_relative_difference"] = error_full
        result["full_prefix_and_counter_preservation"] = True

        sketch_old, ho, so = old_sketch(guarded, cfg, root/"old_sketch")
        rng = torch.get_rng_state().clone()
        sketch_new, hn, sn = new_sketch(guarded, cfg, root/"new_sketch", monitor=observe("sketched"))
        assert torch.equal(rng, torch.get_rng_state()), "Checkpoint consumed global random state"
        error_sketch = relative(sketch_new, sketch_old)
        assert error_sketch < 2e-11, error_sketch
        assert sn["iterations"] == so["iterations"] == 8
        assert sn["returned_correction_dimension"] == 8
        assert sn["status"] == "iteration_limit" and not sn["actual_accuracy_target_met"]
        assert observations["sketched"][-1]["final"]
        assert [r["correction_dimension"] for r in observations["sketched"] if not r["final"]] == [1,2,4,8]
        assert sn["checkpoint_recoveries"] == 4 and sn["monitor_calls"] == 5
        assert sn["monitor_seconds"] > 0 and sn["checkpoint_recovery_seconds"] > 0
        assert sn["orthogonalization_inner_products"] == so["orthogonalization_inner_products"]
        assert [r["sketched_residual"] for r in hn] == [r["sketched_residual"] for r in ho]
        old_weights = torch.load(root/"old_sketch/weights.pt", weights_only=True)
        new_weights = torch.load(root/"new_sketch/weights.pt", weights_only=True)
        assert torch.equal(old_weights, new_weights), "Checkpoint changed small-problem weights"
        result["sketched_eight_direction_relative_difference"] = error_sketch
        result["sketched_fixed_maps_and_weights_preservation"] = True

        # The acceptance protocol is separate from either internal residual.
        # This fake acceptance tests control flow only, not numerical accuracy.
        accepted_full, hf, sf = new_full(guarded, cfg, monitor=lambda x,state:True)
        accepted_sketch, hs, ss = new_sketch(guarded,cfg,root/"accept_sketch",monitor=lambda x,state:True)
        assert sf["status"] == ss["status"] == "actual_accuracy_target"
        assert sf["returned_correction_dimension"] == ss["returned_correction_dimension"] == 1
        assert sf["iterations"] == 2 and ss["iterations"] == 1
        result["external_accuracy_acceptance_controls_both_stops"] = True
        result["direction_construction_does_not_access_q_or_reference"] = True
        result["all_recoveries_and_monitor_work_are_charged"] = True
    print(json.dumps(dict(passed=True,checks=result), indent=2))
    return result


if __name__ == "__main__":
    main()
