"""Fresh-process, sequential paired runs; retain every pilot and failed run."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PACKAGE = Path(__file__).resolve().parent
METHODS = ("plain", "reuse_only", "restart_only", "restart_reuse")


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".partial")
    temporary.write_text(json.dumps(clean(data), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def worker(config_path, method, seed, out):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TT_THREADS"):
        os.environ[key] = "1"
    os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
    from experiments.five_case_comparison_20261023.backend import torch, core
    from experiments.five_case_comparison_20261023.cases.jordan import build
    from experiments.restart_reuse_comparison_20261029.metrics import Evaluator
    from experiments.restart_reuse_comparison_20261029.controlled_solver import solve
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    try:
        problem = build(**cfg["problem"])
        evaluator = Evaluator(problem)
        # Manufacturing reference is not supplied to either solver or evaluator.
        solver_problem = {k: v for k, v in problem.items() if k not in ("reference", "null_basis", "constant")}
        del problem
        solver_config = dict(cfg["solver"], seed=seed, sketch_seed=1000+seed,
                             auxiliary_seed=7001000+seed)
        trace_path = out/"trace.jsonl"
        def observer(x, row):
            metrics = evaluator(x, row)
            with trace_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(clean(dict(row, **metrics)), ensure_ascii=False, allow_nan=False)+"\n")
            print(f"{method} seed={seed} k={row.get('iteration')} t={row.get('algorithm_seconds', 0):.3f} "
                  f"eta={metrics['backward_error']:.3e} rho={metrics['transformed_relative_residual']:.3e}", flush=True)
            return metrics
        began = time.perf_counter()
        result = solve(solver_problem, method, solver_config, observer,
                       acceptance_evaluator=evaluator)
        wall = time.perf_counter()-began
        summary, history, solution = result["summary"], result["history"], result["solution"]
        final_metrics = evaluator(solution) if solution is not None else None
        summary.update(final_metrics=final_metrics, worker_wall_seconds=wall,
                       actual_accuracy_target_met=(final_metrics is not None and final_metrics["backward_error"] <= cfg["target"]),
                       method=method, seed=seed, target=cfg["target"])
        write_json(out/"result.json", dict(summary=summary, history=history,
                                         config=cfg, solver_config=solver_config,
                                         diagnostics=evaluator.metadata))
        fields = list(dict.fromkeys(k for row in history for k in row))
        with (out/"history.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in history:
                writer.writerow({k: json.dumps(clean(v)) if isinstance(v, (dict, list, tuple)) else clean(v)
                                 for k, v in row.items()})
        if solution is not None:
            torch.save(dict(cores=solution.cores, shape=solution.shape), out/"solution.pt")
        sources = {}
        for module in list(sys.modules.values()):
            file = getattr(module, "__file__", None)
            if file and str(file).endswith(".py"):
                path = Path(file).resolve()
                if path.is_file() and (path.is_relative_to(ROOT) or path.name == "tt_core.py"):
                    sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        write_json(out/"provenance.json", dict(status="complete", sources=sources,
                    python=sys.version, torch=torch.__version__, threads=torch.get_num_threads(),
                    global_matrix=False, dtype="float64"))
        print(json.dumps(clean(summary), ensure_ascii=False), flush=True)
    except Exception:
        write_json(out/"failure.json", dict(traceback=traceback.format_exc()))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--config")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out")
    parser.add_argument("--stage", default="pilot")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--d", type=int, default=4)
    parser.add_argument("--index", type=int, default=2)
    parser.add_argument("--gamma", type=float, default=.2)
    parser.add_argument("--maxit", type=int, default=160)
    parser.add_argument("--max-seconds", type=float, default=180.)
    parser.add_argument("--rank-cap", type=int, default=64)
    parser.add_argument("--restart-threshold", type=float, default=1e5)
    parser.add_argument("--cycle-length", type=int, default=60)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    if args.worker:
        worker(args.config, args.method, args.seed, args.out)
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else ROOT/"output/experiments/restart_reuse_comparison_20261029"/f"{args.stage}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(stage=args.stage, target=1e-8,
        problem=dict(n=args.n, d=args.d, seed=2026, reference_terms=3, null_component=.1,
                     jordan_index=args.index, jordan_strength=args.gamma, tail_min=.25, tail_max=.75),
        solver=dict(max_iterations=args.maxit, cycle_length=args.cycle_length,
                    tolerance=1e-12, actual_target=1e-8,
                    basis_round_tolerance=1e-12, update_round_tolerance=1e-12,
                    max_tt_rank=args.rank_cap, max_seconds=args.max_seconds,
                    sketch_rows=max(400, 8*math.ceil((args.maxit+1)/8)), auxiliary_rows=400,
                    sketch_block_rank=8, max_basis_bytes=512*1024**2,
                    sketch_workspace_bytes=32*1024**2, power_cache_bytes=64*1024**2,
                    restart_threshold=args.restart_threshold, max_restarts=20,
                    monitor_every=8, power_cache_probe_repeats=3),
        seeds=args.seeds, methods=args.methods,
        timing="algorithm time includes sketches, monitoring, cache setup/probes, restarts and final update; diagnostic-only recovery/evaluation excluded; worker wall time also reported")
    write_json(out/"config.json", cfg)
    snapshot = out/"source_snapshot"
    initial_hashes = {}
    for folder in (PACKAGE, ROOT/"experiments/five_case_comparison_20261023",
                   ROOT/"experiments/adaptive_ttstack_20261027",
                   ROOT/"experiments/neumann_papertruncation_20261024",
                   ROOT/"experiments/paper_figure5_python_sourceport_20261024",
                   ROOT/"experiments/sketch_scaling_20261018",
                   ROOT/"experiments/sketch_comparison_20261018",
                   ROOT/"experiments/ttstack_paper_sync_20261018",
                   ROOT/"experiments/preventive_stability_20261021",
                   ROOT/"experiments/rounding_comparison_20261016"):
        for source in folder.rglob("*.py"):
            if "vendor" in source.parts or "__pycache__" in source.parts:
                continue
            relative = source.relative_to(ROOT)
            destination = snapshot/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            initial_hashes[str(source.resolve())] = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(out/"initial_source_hashes.json", initial_hashes)
    jobs = [(m, s) for s in args.seeds for m in args.methods]
    random.Random(20261029).shuffle(jobs)
    write_json(out/"job_order.json", jobs)
    print(str(out), flush=True)
    statuses = []
    for method, seed in jobs:
        job = out/f"{method}_seed{seed}"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--config", str(out/"config.json"),
               "--method", method, "--seed", str(seed), "--out", str(job)]
        print(f"START {method} seed={seed}", flush=True)
        with (out/f"{method}_seed{seed}.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        record = dict(method=method, seed=seed, exit_code=process.returncode)
        if (job/"result.json").exists():
            record["summary"] = json.loads((job/"result.json").read_text(encoding="utf-8"))["summary"]
        statuses.append(record)
        write_json(out/"summary.json", dict(status="running", runs=statuses))
        s = record.get("summary", {})
        print(f"DONE {method} seed={seed} exit={process.returncode} "
              f"status={s.get('status')} k={s.get('iterations')} seconds={s.get('algorithm_seconds')} "
              f"eta={s.get('final_metrics', {}).get('backward_error')}", flush=True)
    write_json(out/"summary.json", dict(status="complete", runs=statuses))


if __name__ == "__main__":
    main()
