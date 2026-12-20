"""Supplement published TT-sGMRES on G and consolidate an audited comparison.

The four completed parent trajectories are copied without changing numerical
observations or clocks. The A^2 adaptation is retained as auxiliary evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

from .run import (build_case, BackwardErrorEvaluator, core, torch, clean,
                  write_json, write_csv, manifest, snapshot_sources,
                  problem_digest, load_solver)
from .config import METHODS, LABELS
from .paper_neumann_spd_adapter import solve


def verify_sources(environment):
    checks = {p: Path(p).is_file() and hashlib.sha256(Path(p).read_bytes()).hexdigest() == expected
              for p, expected in environment["source_sha256"].items()}
    if not all(checks.values()):
        raise RuntimeError("Changed parent sources: " + repr([p for p, ok in checks.items() if not ok]))
    return dict(all_source_hashes_match=True, source_file_count=len(checks))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    parent, out = args.parent.resolve(), args.out.resolve()
    parent_settings = json.loads((parent / "settings.json").read_text(encoding="utf-8"))
    original = json.loads((parent / "results.json").read_text(encoding="utf-8"))
    if {r["method"] for r in original} != set(METHODS):
        raise ValueError("Parent five-method run must finish before serial supplement")
    parent_audit = verify_sources(json.loads((parent / "environment.json").read_text(encoding="utf-8")))
    if out.exists():
        raise ValueError("Use a new output directory")
    out.mkdir(parents=True)
    labels = dict(LABELS, paper_sgmres="Enhanced TT-sGMRES (zero-mean system)")
    settings = dict(parent_settings, labels=labels,
                    primary_paper_formulation="G=A+qq^T; f=b-q(q^T b)",
                    parent_directory=str(parent),
                    primary_time_plot="Candidate availability; current recovery included, preceding unused diagnostic recoveries excluded")
    write_json(out / "settings.json", settings)
    environment = manifest()
    write_json(out / "environment.json", environment)
    snapshot_sources(out, environment)
    auxiliary = out / "auxiliary_A_squared"
    auxiliary.mkdir()
    for p in parent.glob("paper_sgmres*"):
        if p.is_file():
            shutil.copy2(p, auxiliary / p.name)
    write_json(out / "provenance.json", dict(parent_directory=str(parent),
        parent_source_audit=parent_audit,
        unchanged_parent_methods=[m for m in METHODS if m != "paper_sgmres"],
        supplement_method="paper_sgmres_neumann_spd",
        record_hashes={r["method"]: hashlib.sha256((parent / (r["method"]+".json")).read_bytes()).hexdigest()
                       for r in original},
        reason="Avoid squaring the nonzero Neumann spectrum for the primary literature baseline"))
    records = {r["method"]: r for r in original if r["method"] != "paper_sgmres"}
    for method in records:
        for p in parent.glob(method+"*"):
            if p.is_file():
                shutil.copy2(p, out / p.name)
    # Match parent import warm-up, outside all numerical solver clocks.
    for method in METHODS:
        load_solver(method)
    problem = build_case("neumann", settings["problem_parameters"])
    config = settings["solver_config"]
    evaluator = BackwardErrorEvaluator(problem, config)
    write_json(out / "diagnostic_definition.json", evaluator.metadata)
    digest = problem_digest(problem)
    live = out / "paper_sgmres_live.jsonl"
    live.write_text("", encoding="utf-8")

    def observer(candidate, row):
        evaluator(candidate, row)
        row["relative_nullspace_component"] = abs(float(core.ttn_inner(problem["constant"], candidate))) / max(row["solution_norm"], 1e-300)
        row.setdefault("rank", max(candidate.ranks, default=1))
        row["candidate_core_bytes"] = sum(g.numel()*g.element_size() for g in candidate.cores)
        with live.open("a", encoding="utf-8") as f:
            f.write(json.dumps(clean(row), ensure_ascii=False, allow_nan=False)+"\n")
        print(f"  step={row.get('iteration', 0):3d} eta_F={row['backward_error']:.3e} t={row['algorithm_seconds']:.4f}s rank={row['rank']}", flush=True)
        return row

    print("Serial supplement: enhanced TT-sGMRES on G=A+q*q^T", flush=True)
    started = time.perf_counter()
    result = solve(problem, config, observer=observer)
    call_wall = time.perf_counter()-started
    summary, history, solution = result["summary"], result["history"], result.get("solution")
    summary.setdefault("error", summary.get("failure"))
    summary.setdefault("wall_seconds", call_wall)
    summary["measured_call_wall_seconds"] = call_wall
    summary["implementation_method"] = summary.get("method")
    summary["method"] = "paper_sgmres"
    summary["input_problem_unchanged"] = problem_digest(problem) == digest
    step = history[-1]["iteration"] if history else 0
    summary.setdefault("iterations", step)
    summary.setdefault("attempted_iterations", step)
    summary.setdefault("returned_iteration", step)
    summary["saved_observations"] = len(history)
    terminal = dict(iteration=summary["attempted_iterations"],
                    returned_iteration=summary["returned_iteration"],
                    algorithm_seconds=summary.get("algorithm_seconds", 0.))
    if solution is not None:
        evaluator(solution, terminal)
        terminal["relative_nullspace_component"] = abs(float(core.ttn_inner(problem["constant"], solution))) / max(terminal["solution_norm"], 1e-300)
        summary.update(final_backward_error=terminal["backward_error"],
            final_relative_solution_error=terminal["relative_solution_error"],
            final_transformed_relative_residual=terminal["transformed_relative_residual"],
            final_rank=max(solution.ranks, default=1))
        torch.save(dict(cores=[g.detach().clone().cpu() for g in solution.cores], shape=problem["shape"]), out / "paper_sgmres_solution.pt")
    if not summary["input_problem_unchanged"]:
        raise RuntimeError("Supplement modified the common problem")
    record = dict(method="paper_sgmres", label=labels["paper_sgmres"], summary=summary, history=history, terminal=terminal)
    write_json(out / "paper_sgmres.json", record)
    write_csv(out / "paper_sgmres.csv", history)
    records["paper_sgmres"] = record
    ordered = [records[m] for m in METHODS]
    write_json(out / "results.json", ordered)
    write_json(out / "summary.json", [r["summary"] for r in ordered])
    write_json(out / "postrun_source_audit.json", verify_sources(environment))
    print(f"Saved: {out}; status={summary['status']}; algorithm={summary.get('algorithm_seconds')}", flush=True)
    return out


if __name__ == "__main__":
    main()
