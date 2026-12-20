"""Run Neumann with our method and four external/reference methods.

Example: python -m experiments.neumann_external_comparison_20261024.run
All algorithm setup and necessary final assembly are timed. The shared
original-A diagnostics and nonterminal diagnostic reconstructions are excluded.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.five_case_comparison_20261023.backend import core, torch
from experiments.five_case_comparison_20261023.cases import build_case
from experiments.five_case_comparison_20261023.metrics import BackwardErrorEvaluator
from experiments.five_case_comparison_20261023.run import (
    clean, write_json, write_csv, manifest as base_manifest, snapshot_sources,
)
from experiments.five_case_comparison_20261023.solvers import solve as solve_dgmres
from experiments.neumann_external_comparison_20261024.config import CONFIG, METHODS, LABELS


def problem_digest(problem):
    h = hashlib.sha256()
    for name in ("operator_cores", "b", "constant", "reference"):
        item = problem[name]
        tensors = item if name == "operator_cores" else item.cores
        for tensor in tensors:
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def manifest():
    info = base_manifest()
    package = Path(__file__).resolve().parent
    extras = list(package.rglob("*.py")) + list(package.rglob("*.json"))
    extras += [p for p in package.rglob("*") if p.is_file() and "LICENSE" in p.name.upper()]
    extras += [ROOT / "experiments/sgmres_fourway_20261015/source_stta.py",
               ROOT / "experiments/rounding_comparison_20261016/stta_ops.py",
               ROOT / "reproduce_tt_sgmres/tt_sgmres_pytorch.py"]
    for p in extras:
        if p.is_file():
            info["source_sha256"][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    info["experiment"] = "Neumann, five methods, common original Drazin diagnostics"
    return info


def load_solver(method):
    if method == "ours":
        return lambda p, c, observer: solve_dgmres(p, "ell1_adaptive", c, observer)
    if method == "tt_dgmres":
        return lambda p, c, observer: solve_dgmres(p, "tt_dgmres", c, observer)
    name = {"paper_sgmres": "paper_sgmres_adapter", "amen": "amen_adapter", "mals": "mals_adapter"}[method]
    return importlib.import_module(f"experiments.neumann_external_comparison_20261024.{name}").solve


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--d", type=int, default=6)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--max-iterations", type=int, default=60)
    parser.add_argument("--max-sweeps", type=int, default=20)
    parser.add_argument("--max-seconds", type=float, default=300.)
    parser.add_argument("--stta-rank", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261023)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    config = dict(CONFIG, max_iterations=args.max_iterations,
                  cycle_length=args.max_iterations, max_sweeps=args.max_sweeps,
                  max_seconds=args.max_seconds, stta_rank=args.stta_rank, seed=args.seed)
    out = args.out or ROOT / "output/experiments/neumann_external_comparison_20261024" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out = out.resolve()
    if out.exists() and (out / "environment.json").exists() and not args.resume:
        parser.error("Existing result directory; select a new --out or explicitly --resume")
    out.mkdir(parents=True, exist_ok=True)
    parameters = dict(n=args.n, d=args.d, seed=2026, reference_terms=3,
                      null_component=.1, diffusion=1.)
    metadata = dict(problem_parameters=parameters, solver_config=config,
                    methods=list(args.methods), labels=LABELS,
                    mathematical_target="x=A^D b, original symmetric singular Neumann problem",
                    time_policy="algorithm preparation and final solution included; offline diagnostics and intermediate diagnostic reconstructions excluded",
                    main_time_plot="all five methods; Krylov steps and ALS sweeps are not equated")
    env = manifest()
    if args.resume:
        previous = json.loads((out / "settings.json").read_text(encoding="utf-8"))
        for key in ("problem_parameters", "solver_config"):
            if previous[key] != clean(metadata[key]):
                parser.error(f"Cannot resume: changed {key}")
        prior = json.loads((out / "environment.json").read_text(encoding="utf-8"))
        if prior["source_sha256"] != env["source_sha256"]:
            parser.error("Cannot resume with changed source code")
    else:
        write_json(out / "environment.json", env)
        write_json(out / "settings.json", metadata)
        snapshot_sources(out, env)
    print(f"Neumann n={args.n}, d={args.d}, N={args.n**args.d}; output={out}", flush=True)
    # Warm imports consistently before timing each numerical algorithm.
    solvers = {name: load_solver(name) for name in args.methods}
    problem = build_case("neumann", parameters)
    evaluator = BackwardErrorEvaluator(problem, config)
    write_json(out / "diagnostic_definition.json", evaluator.metadata)
    original_digest = problem_digest(problem)
    records = []
    for method in args.methods:
        record_path = out / f"{method}.json"
        if args.resume and record_path.exists():
            records.append(json.loads(record_path.read_text(encoding="utf-8")))
            continue
        print(f"\n{method}: {LABELS[method]}", flush=True)
        live = out / f"{method}_live.jsonl"
        live.write_text("", encoding="utf-8")
        def observer(candidate, row):
            evaluator(candidate, row)
            row["relative_nullspace_component"] = abs(float(core.ttn_inner(problem["constant"], candidate))) / max(row["solution_norm"], 1e-300)
            row.setdefault("rank", max(candidate.ranks, default=1))
            row["candidate_core_bytes"] = sum(g.numel()*g.element_size() for g in candidate.cores)
            with live.open("a", encoding="utf-8") as f:
                f.write(json.dumps(clean(row), ensure_ascii=False, allow_nan=False) + "\n")
            print(f"  step={row.get('iteration', 0):3d}  eta_F={row['backward_error']:.3e}  t={row.get('algorithm_seconds', 0):.4f}s  rank={row['rank']}", flush=True)
            return row
        call_started = time.perf_counter()
        try:
            result = solvers[method](problem, config, observer=observer)
        except Exception as exc:
            result = dict(summary=dict(status="error", error=repr(exc), traceback=traceback.format_exc()),
                          history=[], solution=None)
            if live.exists():
                result["history"] = [json.loads(line) for line in live.read_text(encoding="utf-8").splitlines() if line]
        call_wall = time.perf_counter() - call_started
        unchanged = problem_digest(problem) == original_digest
        summary, history = result["summary"], result["history"]
        summary.setdefault("error", summary.get("failure"))
        summary.setdefault("wall_seconds", call_wall)
        summary["measured_call_wall_seconds"] = call_wall
        summary["implementation_method"] = summary.get("method", method)
        summary["method"] = method
        summary["input_problem_unchanged"] = unchanged
        last_step = history[-1]["iteration"] if history else 0
        summary.setdefault("iterations", last_step)
        summary.setdefault("attempted_iterations", last_step)
        summary["saved_observations"] = len(history)
        summary.setdefault("returned_iteration", history[-1]["iteration"] if history else 0)
        terminal = dict(iteration=summary["attempted_iterations"],
                        returned_iteration=summary["returned_iteration"],
                        algorithm_seconds=summary.get("algorithm_seconds", 0.))
        solution = result.get("solution")
        if solution is not None:
            evaluator(solution, terminal)
            terminal["relative_nullspace_component"] = abs(float(core.ttn_inner(problem["constant"], solution))) / max(terminal["solution_norm"], 1e-300)
            summary.update(final_backward_error=terminal["backward_error"],
                           final_relative_solution_error=terminal["relative_solution_error"],
                           final_transformed_relative_residual=terminal["transformed_relative_residual"],
                           final_rank=max(solution.ranks, default=1))
            torch.save(dict(cores=[g.detach().clone().cpu() for g in solution.cores], shape=problem["shape"]), out / f"{method}_solution.pt")
        record = dict(method=method, label=LABELS[method], summary=summary, history=history, terminal=terminal)
        records.append(record)
        write_json(record_path, record)
        write_csv(out / f"{method}.csv", history)
        write_json(out / "results.json", records)
        write_json(out / "summary.json", [r["summary"] for r in records])
        print(f"  finished: {summary.get('status')} ; algorithm={summary.get('algorithm_seconds')} ; error={summary.get('error')}", flush=True)
        if not unchanged:
            raise RuntimeError(f"{method} mutated the common problem; do not continue with invalid inputs")
    if not args.no_plots:
        from experiments.neumann_external_comparison_20261024.plotting import plot_comparison
        plot_comparison(records, out)
    print(f"Saved: {out}", flush=True)
    return out


if __name__ == "__main__":
    main()
