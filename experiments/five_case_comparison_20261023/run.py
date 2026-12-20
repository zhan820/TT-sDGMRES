"""Run each problem with three solvers and save two backward-error plots.

Examples (from this directory):
    python run.py --case neumann
    python run.py --case all
    python run.py --smoke
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import importlib
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.five_case_comparison_20261023.backend import core, torch, np, CORE_PATH
from experiments.five_case_comparison_20261023.config import DEFAULT_SOLVER, METHODS, SUPPORTED_METHODS
from experiments.five_case_comparison_20261023.cases import CASES, build_case, get_defaults
from experiments.five_case_comparison_20261023.metrics import BackwardErrorEvaluator
from experiments.five_case_comparison_20261023.plotting import plot_case
from experiments.five_case_comparison_20261023.solvers import solve


def clean(value):
    """Strict JSON, with unavailable/nonfinite numbers represented by null."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, data):
    path.write_text(json.dumps(clean(data), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, history):
    fields = list(dict.fromkeys(key for row in history for key in row))
    if not fields:
        fields = ["iteration", "algorithm_seconds", "backward_error"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in history:
            writer.writerow({key: (json.dumps(clean(value), ensure_ascii=False)
                                    if isinstance(value, (list, dict, tuple)) else clean(value))
                             for key, value in row.items()})


def parse_assignments(values):
    result = {}
    for assignment in values or []:
        key, separator, value = assignment.partition("=")
        if not separator or not key:
            raise ValueError(f"Expected KEY=JSON, got {assignment!r}")
        result[key] = json.loads(value)
    return result


def case_module(name):
    return importlib.import_module(f"experiments.five_case_comparison_20261023.cases.{name}")


def manifest():
    files = list(PACKAGE.rglob("*.py"))
    files += [CORE_PATH / "tt_core.py",
              ROOT / "experiments/preventive_stability_20261021/oversampled_round.py",
              ROOT / "experiments/rounding_comparison_20261016/random_round.py",
              ROOT / "experiments/ttstack_paper_sync_20261018/fused_sketch.py",
              ROOT / "experiments/sketch_scaling_20261018/bounded_sketches.py",
              ROOT / "experiments/sketch_comparison_20261018/sketches.py"]
    return {"python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__,
            "threads": torch.get_num_threads(), "device": "cpu", "dtype": "float64",
            "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in files if p.is_file()}}


def check_resume_sources(previous, current):
    """A diagnostic-only continuation must preserve the numerical solvers."""
    allowed = {str(PACKAGE / name) for name in ("run.py", "metrics.py", "config.py")}
    for name, digest in previous.get("source_sha256", {}).items():
        if name in allowed or Path(name).parent == PACKAGE / "tests":
            continue
        if current.get("source_sha256", {}).get(name) != digest:
            raise ValueError(f"Resume refused: numerical source changed: {name}")
    for key in ("torch", "numpy"):
        if previous.get(key) != current.get(key):
            raise ValueError(f"Resume refused: {key} version changed")


def snapshot_sources(out, environment, suffix=""):
    """Keep the exact numerical source alongside the recorded file hashes."""
    destination = out / ("source_snapshot" + suffix)
    mapping = {}
    for name, digest in environment.get("source_sha256", {}).items():
        source = Path(name)
        try:
            relative = Path("workspace") / source.relative_to(ROOT)
        except ValueError:
            relative = Path("external") / source.name
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Source changed during snapshot: {source}")
        mapping[name] = str(relative)
    write_json(destination / "source_mapping.json", mapping)


def check_resume_settings(previous, problem_parameters, config):
    if previous.get("problem_parameters") != clean(problem_parameters):
        raise ValueError("Resume refused: problem parameters differ from saved run")
    previous_config = previous.get("solver_config", {})
    for key in previous_config.keys() | config.keys():
        if not key.startswith("diagnostic_") and clean(config.get(key)) != previous_config.get(key):
            raise ValueError(f"Resume refused: solver setting changed: {key}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", *CASES], default="all")
    parser.add_argument("--methods", nargs="+", choices=SUPPORTED_METHODS, default=list(METHODS))
    parser.add_argument("--n", type=int)
    parser.add_argument("--d", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--cycle-length", type=int)
    parser.add_argument("--tol", type=float)
    parser.add_argument("--round-tol", type=float)
    parser.add_argument("--max-tt-rank", type=int, help="Hard output-rank cap for all vector rounding (default 1000)")
    parser.add_argument("--sketch-rows", type=int)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--set", action="append", metavar="KEY=JSON", default=[], help="Override a solver setting")
    parser.add_argument("--problem-param", action="append", metavar="KEY=JSON", default=[], help="Override a case parameter")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true",
                        help="Keep completed methods; rerun interrupted methods with identical solver settings")
    parser.add_argument("--smoke", action="store_true", help="Explicit small verification: n=4,d=3,8 steps")
    args = parser.parse_args(argv)
    if args.resume and args.out is None:
        parser.error("--resume requires --out pointing to the existing run")
    out = args.out or ROOT / "output/experiments/five_case_comparison_20261023" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and (out / "environment.json").exists():
        parser.error("Output already contains a run; use --resume or a new output directory")
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    current_manifest = manifest()
    environment_name = "environment.json"
    if args.resume:
        previous_path = out / "environment.json"
        if not previous_path.is_file():
            parser.error("Cannot resume a directory without its original environment.json")
        previous_manifest = json.loads(previous_path.read_text(encoding="utf-8"))
        check_resume_sources(previous_manifest, current_manifest)
        environment_name = f"environment_resume_{run_stamp}.json"
        current_manifest["continued_from"] = "environment.json"
        current_manifest["completed_records_before_resume"] = {
            str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in out.glob("*/*.json") if p.stem in SUPPORTED_METHODS}
    write_json(out / environment_name, current_manifest)
    snapshot_sources(out, current_manifest, f"_resume_{run_stamp}" if args.resume else "")
    selected = list(CASES) if args.case == "all" else [args.case]
    all_summaries = []
    if args.resume and (out / "summary.json").is_file():
        all_summaries = [row for row in json.loads((out / "summary.json").read_text(encoding="utf-8"))
                         if row.get("case") not in selected or row.get("method") not in args.methods]
    for name in selected:
        problem_parameters = get_defaults(name).copy()
        config = {**DEFAULT_SOLVER, **getattr(case_module(name), "SOLVER_OVERRIDES", {})}
        if args.smoke:
            problem_parameters.update(n=4, d=3)
            config.update(max_iterations=8, cycle_length=5, tolerance=1e-6,
                          basis_round_tolerance=1e-9, update_round_tolerance=1e-9,
                          sketch_rows=48, auxiliary_rows=48, max_seconds=60.0)
        for key in ("n", "d", "seed"):
            value = getattr(args, key)
            if value is not None:
                problem_parameters[key] = value
        mapping = {"seed": "seed", "max_iterations": "max_iterations", "cycle_length": "cycle_length",
                   "tol": "tolerance", "sketch_rows": "sketch_rows", "max_seconds": "max_seconds",
                   "max_tt_rank": "max_tt_rank"}
        for argument, key in mapping.items():
            value = getattr(args, argument)
            if value is not None:
                config[key] = value
        if args.round_tol is not None:
            config.update(basis_round_tolerance=args.round_tol, update_round_tolerance=args.round_tol)
        config.update(parse_assignments(args.set))
        problem_parameters.update(parse_assignments(args.problem_param))
        unknown = set(config) - set(DEFAULT_SOLVER)
        if unknown:
            parser.error(f"Unknown solver settings: {sorted(unknown)}")
        folder = out / name
        folder.mkdir(exist_ok=True)
        settings_path = folder / "settings.json"
        prior_settings = None
        if args.resume and settings_path.is_file():
            prior_settings = json.loads(settings_path.read_text(encoding="utf-8"))
            check_resume_settings(prior_settings, problem_parameters, config)
        print(f"\n{name}: building shape ({problem_parameters['n']},) * {problem_parameters['d']}", flush=True)
        build_start = time.perf_counter()
        problem = build_case(name, problem_parameters)
        build_seconds = time.perf_counter() - build_start
        diagnostic_start = time.perf_counter()
        evaluator = BackwardErrorEvaluator(problem, config)
        diagnostic_setup = time.perf_counter() - diagnostic_start
        metadata = {"case": name, "problem_parameters": problem_parameters, "solver_config": config,
                    "shape": problem["shape"], "N": math.prod(problem["shape"]),
                    "problem_metadata": problem["metadata"], "problem_build_seconds": build_seconds,
                    "diagnostic_setup_seconds": diagnostic_setup,
                    "diagnostic_definition": evaluator.metadata,
                    "default_plot_metric": "transformed_system_Frobenius_scaled_normwise_backward_error",
                    "diagnostics_control_stopping": False, "smoke_run": args.smoke}
        metadata["iteration_protocol"] = {
            "plot_abscissa": "actual Arnoldi/basis-generation actions",
            "ordinary_max_corrections": config["max_iterations"],
            "ordinary_max_arnoldi_steps": config["max_iterations"] + problem["index"],
            "sketched_max_total_steps": config["max_iterations"],
            "ordinary_user_overrides": ["deterministic_TT_round", "no_physical_residual_acceptance_check"],
            "adaptive_tolerance_policy": "fixed per-call tolerances; current manuscript Section 5 is a placeholder"}
        metadata["run_environment"] = environment_name
        if prior_settings is not None:
            archive_name = f"settings_before_resume_{run_stamp}.json"
            write_json(folder / archive_name, prior_settings)
            metadata["prior_settings_file"] = archive_name
        write_json(settings_path, metadata)
        records = []
        for method in args.methods:
            completed_path = folder / f"{method}.json"
            if args.resume and completed_path.is_file():
                saved = json.loads(completed_path.read_text(encoding="utf-8"))
                if saved.get("method") != method or "summary" not in saved:
                    raise ValueError(f"Invalid completed record: {completed_path}")
                records.append(saved)
                all_summaries.append({"case": name, "method": method, **saved["summary"]})
                write_json(out / "summary.json", all_summaries)
                print(f"  {method}: reuse completed record ({saved['summary'].get('status')})", flush=True)
                continue
            print(f"  {method}", flush=True)
            live_path = folder / f"{method}_live.jsonl"
            if args.resume and live_path.is_file():
                live_path.rename(folder / f"{method}_interrupted_{run_stamp}.jsonl")
            live_path.write_text("", encoding="utf-8")
            def observer(candidate, row):
                evaluator(candidate, row)
                with live_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(clean(row), ensure_ascii=False, allow_nan=False) + "\n")
                eta = row.get('backward_error')
                eta = math.nan if eta is None else eta
                print(f"    k={row.get('iteration', 0):3}  eta_F={eta:.3e}"
                      f"  t={row.get('algorithm_seconds', 0):.3f}s", flush=True)
            try:
                result = solve(problem, method, config, observer=observer)
            except Exception as exc:
                result = {"summary": {"status": "error", "error": repr(exc), "traceback": traceback.format_exc()},
                          "history": [], "solution": None}
                if live_path.is_file():
                    result["history"] = [json.loads(line) for line in live_path.read_text(encoding="utf-8").splitlines() if line]
            # A resource-limited run may return an earlier best candidate.
            # Diagnose that actual return separately from the iteration history.
            terminal = {"iteration": result["summary"].get("attempted_iterations", len(result["history"])),
                        "algorithm_seconds": result["summary"].get("algorithm_seconds", 0.0),
                        "returned_iteration": result["summary"].get("returned_iteration")}
            if result.get("solution") is not None:
                try:
                    evaluator(result["solution"], terminal)
                except Exception as exc:
                    terminal.update(backward_error=None, diagnostic_error=repr(exc))
                result["summary"]["final_backward_error"] = terminal.get("backward_error")
                result["summary"]["final_relative_solution_error"] = terminal.get("relative_solution_error")
                result["summary"]["final_diagnostic_seconds"] = terminal.get("diagnostic_seconds")
            record = {"method": method, "summary": result["summary"], "history": result["history"],
                      "terminal": terminal, "run_environment": environment_name,
                      "diagnostic_definition": evaluator.metadata}
            records.append(record)
            write_json(folder / f"{method}.json", record)
            write_csv(folder / f"{method}.csv", result["history"])
            if result.get("solution") is not None:
                torch.save({"cores": [g.detach().cpu() for g in result["solution"].cores],
                            "shape": problem["shape"]}, folder / f"{method}_solution.pt")
            all_summaries.append({"case": name, "method": method, **result["summary"]})
            write_json(out / "summary.json", all_summaries)
            print(f"    finished: {result['summary'].get('status', result['summary'].get('iteration_status'))}", flush=True)
            if result["summary"].get("error"):
                print(f"    {result['summary']['error']}", flush=True)
        plot_case(records, folder, name)
        write_json(folder / "results.json", records)
    print(f"\nSaved curves, histories, settings and solutions to:\n{out}", flush=True)
    return out


if __name__ == "__main__":
    main()
