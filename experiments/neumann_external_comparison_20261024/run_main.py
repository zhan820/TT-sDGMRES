"""Direct primary Neumann comparison, including the zero-mean paper baseline.

No parent/supplement run is needed. All numerical solver implementations are
reused. Large-scale diagnostics stay in TT format and have an explicit scratch
budget; exceeding it omits that diagnostic rather than modifying solver stops.
"""
from __future__ import annotations

import argparse
import math
import time
import traceback
import json
from pathlib import Path

from .run import (ROOT, core, torch, BackwardErrorEvaluator, build_case,
                  clean, write_json, write_csv, manifest, snapshot_sources,
                  problem_digest, load_solver)
from .config import CONFIG, METHODS, LABELS
from .paper_neumann_spd_adapter import solve as solve_paper_spd


def _shape_bytes(shapes):
    return 8*sum(math.prod(s) for s in shapes)


class BoundedTTDiagnostics(BackwardErrorEvaluator):
    """Conservative guard for the existing exact TT difference/QR evaluator."""
    def __init__(self, problem, config):
        super().__init__(problem, config)
        self.workspace_budget = int(config.get("diagnostic_tt_workspace_bytes", 512*1024**2))
        self.metadata["diagnostic_tt_workspace_bytes"] = self.workspace_budget
        self.metadata["diagnostic_guard_scope"] = "explicit TT products, formal differences, QR copies and contraction intermediates; excludes process RSS and hidden BLAS workspace"

    def planned_bytes(self, candidate):
        x = [tuple(g.shape) for g in candidate.cores]
        image = [(h.shape[0]*g.shape[0], h.shape[1], h.shape[3]*g.shape[2])
                 for h, g in zip(self.transformed_operator, candidate.cores)]
        difference = [(1 if i == 0 else a[0]+b.shape[0], a[1],
                       1 if i == len(image)-1 else a[2]+b.shape[2])
                      for i, (a,b) in enumerate(zip(image, self.c.cores))]
        # At the transformed norm stage: resident image, formal difference,
        # a QR copy of every core, current Q/R and the next contraction.
        # A factor of two covers also original-image and reference differences.
        largest = max(math.prod(s) for s in difference)
        max_bond = max(max(s[0],s[2]) for s in difference)
        return int(2*(_shape_bytes(x)+_shape_bytes(image)+2*_shape_bytes(difference)
                      +8*(6*largest+4*max_bond**2)))

    def __call__(self, candidate, row):
        predicted = self.planned_bytes(candidate)
        row["diagnostic_tt_predicted_bytes"] = predicted
        if self.selected_backend == "tt" and predicted > self.workspace_budget:
            row.update(diagnostic_backend="tt", diagnostic_status="workspace_limit",
                       diagnostic_seconds=0., backward_error=None, original_backward_error=None,
                       transformed_relative_residual=None, relative_solution_error=None,
                       transformed_residual_norm=None, original_residual_norm=None,
                       solution_norm=None)
            return row
        super().__call__(candidate, row)
        row["diagnostic_status"] = "evaluated"
        return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--d", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS,
                        default=["amen", "mals", "ours", "paper_sgmres", "tt_dgmres"])
    parser.add_argument("--max-seconds", type=float, default=300.)
    parser.add_argument("--max-iterations", type=int, default=60)
    parser.add_argument("--max-sweeps", type=int, default=20)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if out.exists():
        parser.error("Use a new output directory")
    out.mkdir(parents=True)
    config = dict(CONFIG, max_seconds=args.max_seconds, max_iterations=args.max_iterations,
                  cycle_length=args.max_iterations, max_sweeps=args.max_sweeps,
                  diagnostic_tt_workspace_bytes=512*1024**2)
    parameters = dict(n=args.n, d=args.d, seed=2026, reference_terms=3,
                      null_component=.1, diffusion=1.)
    labels = dict(LABELS, paper_sgmres="Enhanced TT-sGMRES (zero-mean system)")
    write_json(out / "settings.json", dict(problem_parameters=parameters, solver_config=config,
        methods=list(args.methods), labels=labels, primary_paper_formulation="G=A+qq^T; f=b-q(q^T b)",
        mathematical_target="x=A^D b, original symmetric singular Neumann problem",
        time_policy="all numerical preparation/final recovery included; offline error evaluation and nonterminal diagnostic recovery excluded",
        primary_accuracy="actual transformed relative residual, with offline zero-mean eligibility",
        primary_time_plot="independent candidate costs as scatter; cumulative algorithm clock as separately labeled line"))
    environment = manifest()
    write_json(out / "environment.json", environment)
    snapshot_sources(out, environment)
    solvers = {m: solve_paper_spd if m == "paper_sgmres" else load_solver(m) for m in args.methods}
    problem = build_case("neumann", parameters)
    evaluator = BoundedTTDiagnostics(problem, config)
    write_json(out / "diagnostic_definition.json", evaluator.metadata)
    digest = problem_digest(problem)
    write_json(out / "problem_metadata.json", dict(problem["metadata"], core_input_sha256=digest))
    print(f"Neumann n={args.n},d={args.d},N={args.n**args.d}; diagnostics={evaluator.selected_backend}; out={out}", flush=True)
    records = []
    def evaluate(candidate, row):
        evaluator(candidate, row)
        norm = row.get("solution_norm")
        row["relative_nullspace_component"] = (abs(float(core.ttn_inner(problem["constant"], candidate)))/max(norm, 1e-300)
                                               if norm is not None else None)
        row.setdefault("rank", max(candidate.ranks, default=1))
        row["candidate_core_bytes"] = sum(g.numel()*g.element_size() for g in candidate.cores)
        return row
    for method in args.methods:
        print(f"\n{method}: {labels[method]}", flush=True)
        live = out / (method+"_live.jsonl")
        live.write_text("", encoding="utf-8")
        def observer(candidate, row):
            evaluate(candidate, row)
            with live.open("a", encoding="utf-8") as f:
                f.write(json.dumps(clean(row), ensure_ascii=False, allow_nan=False)+"\n")
            rho = row.get("transformed_relative_residual")
            rho_text = f"{rho:.3e}" if rho is not None else "unavailable"
            print(f"  step={row.get('iteration',0):3d} rho={rho_text} t={row.get('algorithm_seconds',0):.4f}s rank={row['rank']}", flush=True)
            return row
        started = time.perf_counter()
        try:
            result = solvers[method](problem, config, observer=observer)
        except Exception as exc:
            result = dict(summary=dict(status="error", error=repr(exc), traceback=traceback.format_exc()),
                          history=[json.loads(l) for l in live.read_text(encoding="utf-8").splitlines() if l], solution=None)
        wall = time.perf_counter()-started
        summary, history = result["summary"], result["history"]
        summary.setdefault("error", summary.get("failure"))
        summary.setdefault("wall_seconds", wall)
        summary["measured_call_wall_seconds"] = wall
        summary["implementation_method"] = summary.get("method", method)
        summary["method"] = method
        summary["input_problem_unchanged"] = problem_digest(problem) == digest
        step = history[-1]["iteration"] if history else 0
        for field in ("iterations", "attempted_iterations", "returned_iteration"):
            summary.setdefault(field, step)
        summary["saved_observations"] = len(history)
        terminal = dict(iteration=summary["attempted_iterations"], returned_iteration=summary["returned_iteration"],
                        algorithm_seconds=summary.get("algorithm_seconds"))
        solution = result.get("solution")
        if solution is not None:
            evaluate(solution, terminal)
            summary.update(final_backward_error=terminal.get("backward_error"),
                final_transformed_relative_residual=terminal.get("transformed_relative_residual"),
                final_relative_solution_error=terminal.get("relative_solution_error"), final_rank=max(solution.ranks))
            torch.save(dict(cores=[g.detach().clone().cpu() for g in solution.cores], shape=problem["shape"]), out / (method+"_solution.pt"))
        record = dict(method=method, label=labels[method], summary=summary, history=history, terminal=terminal)
        records.append(record)
        write_json(out / (method+".json"), record)
        write_csv(out / (method+".csv"), history)
        ordered = sorted(records, key=lambda r: METHODS.index(r["method"]))
        write_json(out / "results.json", ordered)
        write_json(out / "summary.json", [r["summary"] for r in ordered])
        print(f"  finished: {summary.get('status')}; algorithm={summary.get('algorithm_seconds')}; error={summary.get('error')}", flush=True)
        if not summary["input_problem_unchanged"]:
            raise RuntimeError("Common inputs were mutated")
    print(f"Saved: {out}", flush=True)
    return out


if __name__ == "__main__":
    main()
