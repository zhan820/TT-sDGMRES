"""Small, serial DCA truncation-sensitivity audit; no production benchmark.

All three cases use n=16,d=3, original singular inconsistent A,b, zero x0,
400 DCA updates and the same native residual check interval.  A deliberately
unreachable 1e-30 stop tolerance keeps their iteration budgets identical.
No solver code or previous measured output is modified.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neumann_papertruncation_20261024.shared import core, torch, np
from experiments.neumann_papertruncation_20261024.problem import build_problem, evaluate
from experiments.neumann_papertruncation_20261024.neumann_kernels import structured_action
from experiments.neumann_dca_comparison_20261025.dca_solver import solve
from threadpoolctl import threadpool_limits


class NoOracle(dict):
    """Reject direct access to reference/q during the recurrence itself."""
    def __getitem__(self, key):
        if key in ("reference", "q"):
            raise AssertionError("DCA accessed diagnostic-only data: "+key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in ("reference", "q"):
            raise AssertionError("DCA accessed diagnostic-only data: "+key)
        return super().get(key, default)


def finite(value):
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [finite(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write(path, value):
    path.write_text(json.dumps(finite(value), indent=2, ensure_ascii=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
        default=ROOT/"output/experiments/neumann_dca_audit_20261026/truncation_01")
    args = parser.parse_args()
    output = args.out.resolve()
    if output.exists():
        raise FileExistsError("Use a new audit output directory; preserve previous results")
    output.mkdir(parents=True)
    sources = ["experiments/neumann_dca_comparison_20261025/dca_solver.py",
        "experiments/neumann_papertruncation_20261024/problem.py",
        "experiments/neumann_papertruncation_20261024/neumann_kernels.py",
        "experiments/paper_figure5_python_sourceport_20261024/source_tt.py",
        "experiments/neumann_dca_audit_20261026/validate_truncation.py"]
    hashes = {relative:sha(ROOT/relative) for relative in sources}
    cases = [dict(name="eps0_cap30", round_eps=0., rank_cap=30),
             dict(name="eps1e-10_cap30", round_eps=1e-10, rank_cap=30),
             dict(name="eps1e-10_cap8", round_eps=1e-10, rank_cap=8)]
    shared = dict(maxit=400, stop_tol=1e-30, check_every=20,
                  max_seconds=120., workspace_mib=1536, index=1)
    write(output/"manifest.json", dict(kind="small TT truncation sensitivity audit",
        n=16, d=3, cases=cases, common_configuration=shared,
        dtype="float64", threads=1, source_sha256=hashes,
        solver_reference_and_q_access="blocked by NoOracle",
        original_problem="same original inconsistent Neumann A,b; no nullspace projection or SPD rewrite",
        interpretation="Differences test TT arithmetic/truncation sensitivity; rank equality alone is not proof of material discarded error.",
        timing="diagnostic measurements only, not production speed comparisons"))
    records = []
    with threadpool_limits(limits=1):
        problem = build_problem(16, d=3)
        problem["action"] = lambda x: structured_action(problem, x)
        guarded = NoOracle({key:value for key,value in problem.items()
                            if key not in ("q", "reference")})
        torch.save({key:problem[key].cores for key in ("b", "q", "reference")}, output/"inputs.pt")
        for case in cases:
            gc.collect()
            config = dict(shared, round_eps=case["round_eps"], rank_cap=case["rank_cap"])
            print(json.dumps(dict(stage="start", case=case["name"], config=config)), flush=True)
            at = time.perf_counter()
            x, history, summary = solve(guarded, config)
            wall = time.perf_counter()-at
            if x is None:
                raise AssertionError("Small audit case did not return a TT iterate: "+case["name"])
            # Only now read the manufactured reference and q, outside solve.
            metrics = evaluate(x, problem)
            record = dict(case=case["name"], configuration=config,
                summary=summary, metrics=metrics, measured_call_wall_seconds=wall,
                completed_requested_updates=summary["iterations"]==shared["maxit"],
                solver_reference_or_q_access=False)
            torch.save(x.cores, output/(case["name"]+"_solution.pt"))
            write(output/(case["name"]+".json"), dict(record, history=history))
            records.append(record)
            write(output/"summary.json", records)
            print(json.dumps(finite(dict(stage="finished", case=case["name"],
                status=summary["status"], iterations=summary["iterations"],
                peak_rank=summary["peak_rank"],
                rho_D=metrics["transformed_relative_residual"],
                rho_G=metrics["constrained_relative_residual"],
                relative_Drazin_error=metrics["actual_relative_drazin_error"],
                relative_null_component=metrics["relative_nullspace_component"]))), flush=True)
            del x, history
    write(output/"completed.json", dict(completed=True, records=len(records),
        sources_unchanged=all(sha(ROOT/relative)==expected for relative,expected in hashes.items()),
        all_requested_update_counts_met=all(r["completed_requested_updates"] for r in records)))
    print(output)


if __name__ == "__main__":
    main()
