"""Paired, isolated overflow-queue comparison of fixed/adaptive KR and TTStack.

The parent uses only the standard library. A new immutable source snapshot,
one shared TT input, and one fresh sequential process per seed/arm make the
run reproducible. Workers never receive the manufactured reference vector.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
RELATIVE_RUNNER = Path("experiments/overflow_queue_sketch_20261028/run_comparison.py")
METHODS = ("kr_fixed", "otts_fixed", "kr_adaptive", "otts_adaptive")
METRICS = ("transformed_relative_residual", "backward_error_upper_bound",
           "transformed_residual_norm", "solution_norm")
DEPENDENCY_DIRS = (
    "overflow_queue_sketch_20261028", "adaptive_ttstack_20261027", "neumann_papertruncation_20261024",
    "neumann_pair_accuracy_20261026", "neumann_backward_pair_20261026",
    "neumann_dense_pair_20261026", "paper_figure5_python_sourceport_20261024",
    "sketch_scaling_20261018", "sketch_comparison_20261018",
    "ttstack_paper_sync_20261018", "jordan_index2_comparison_20261027",
)
DEFAULT_CONFIG = dict(
    n=12, d=6, seeds=[0, 1, 2], methods=list(METHODS), maxit=200,
    target=1e-8, rank_cap=64, round_eps=1e-12, update_round_eps=1e-12,
    model_tol=1e-12, ell=1, rows=400, initial_rows=128, block_rank=8,
    rank_candidates=[4, 8, 16], oversampling=2, quality_check_every=16,
    quality_rse_tol=.75, quality_patience=2, stta_seed=2027,
    pilot_repeats=3, max_seconds=180., workspace_mib=1024.,
    memory_reserve_mib=256., sketch_workspace_mib=64.,
    problem_seed=2026, reference_terms=3, null_component=.1,
    arrival_start=1.2, arrival_end=.7, service_rate=1., overflow_probability=1.,
    checkpoint_every=8, native_monitor_gap=10,
)


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(safe(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def csv_list(values, cast=str):
    return [cast(x) for value in values for x in value.split(",") if x]


def validate_config(config):
    cfg = dict(DEFAULT_CONFIG, **config)
    for key, minimum in dict(n=3, d=2, maxit=1, rank_cap=1, rows=1,
                             initial_rows=1, block_rank=1, oversampling=1,
                             quality_check_every=1, quality_patience=1,
                             stta_seed=0, pilot_repeats=1, problem_seed=0,
                             reference_terms=1, checkpoint_every=1,
                             native_monitor_gap=1).items():
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], int) or cfg[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if cfg["rank_cap"] > 1000 or cfg["ell"] != 1:
        raise ValueError("Require rank_cap <= 1000 and ell=1")
    if cfg["rows"] < cfg["maxit"] + 1 or cfg["initial_rows"] > cfg["rows"]:
        raise ValueError("Require rows >= maxit+1 and initial_rows <= rows")
    for key in ("target", "round_eps", "update_round_eps", "model_tol"):
        cfg[key] = float(cfg[key])
        if not math.isfinite(cfg[key]) or not 0 < cfg[key] < 1:
            raise ValueError(f"{key} must be in (0,1)")
    for key in ("max_seconds", "workspace_mib", "memory_reserve_mib",
                "sketch_workspace_mib", "arrival_start", "arrival_end",
                "service_rate", "overflow_probability", "quality_rse_tol"):
        cfg[key] = float(cfg[key])
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if cfg["workspace_mib"] > 1024 or cfg["memory_reserve_mib"] < 256:
        raise ValueError("Worker workspace is capped at 1 GiB; reserve is at least 256 MiB")
    cfg["null_component"] = float(cfg["null_component"])
    if not math.isfinite(cfg["null_component"]):
        raise ValueError("null_component must be finite")
    if cfg["overflow_probability"] > 1:
        raise ValueError("overflow_probability must not exceed 1")
    for key in ("seeds", "rank_candidates"):
        values = cfg[key]
        if not values or len(set(values)) != len(values) or any(
                isinstance(x, bool) or not isinstance(x, int) or x < (0 if key == "seeds" else 1)
                for x in values):
            raise ValueError(f"{key} must contain distinct valid integers")
        cfg[key] = list(values)
    if any(r > cfg["n"] ** cfg["d"] or cfg["rows"] % r or cfg["initial_rows"] % r
           for r in cfg["rank_candidates"] + [cfg["block_rank"]]):
        raise ValueError("Sketch row counts must be divisible by every candidate/block rank")
    if not cfg["methods"] or len(set(cfg["methods"])) != len(cfg["methods"]) or any(
            m not in METHODS for m in cfg["methods"]):
        raise ValueError("Select distinct supported sketch methods")
    cfg["methods"] = list(cfg["methods"])
    cfg["checkpoints"] = sorted({k for k in [1, 2, 4, 8] + list(
        range(8, cfg["maxit"] + 1, 8)) + [cfg["maxit"]] if k <= cfg["maxit"]})
    cfg.update(N=cfg["n"] ** cfg["d"], index=1, case="overflow_queue")
    return cfg


def planned_jobs(cfg):
    jobs = []
    for number, seed in enumerate(cfg["seeds"]):
        shift = number % len(cfg["methods"])
        order = cfg["methods"][shift:] + cfg["methods"][:shift]
        for position, method in enumerate(order):
            jobs.append(dict(seed=seed, method=method, position=position,
                             directory=f"seed_{seed:04d}/{method}"))
    return jobs


def child_env():
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    env["MKL_THREADING_LAYER"] = "SEQUENTIAL"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONHASHSEED"] = "0"
    return env


def snapshot_sources(runroot):
    source = runroot / "source"
    paths = {ROOT / RELATIVE_RUNNER}
    for directory in DEPENDENCY_DIRS:
        paths.update((ROOT / "experiments" / directory).glob("*.py"))
    # shared.py imports amen_source, which imports this pinned dependency even
    # though no AMEn solve participates in this benchmark.
    paths.update((ROOT / "experiments/neumann_external_comparison_20261024/vendor/amen/dependencies/opt_einsum").rglob("*.py"))
    required = ROOT / "experiments/adaptive_ttstack_20261027/solver.py"
    if not required.is_file():
        raise FileNotFoundError("The new solver.py must be completed before a run starts")
    for path in sorted(paths):
        # Check that the frozen files are syntactically complete before spawning.
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        target = source / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    hashes = {p.relative_to(source).as_posix(): sha(p) for p in sorted(source.rglob("*.py"))}
    write_json(runroot / "SOURCE_SHA256.json", hashes)
    return source, hashes


def tensor_digest(b, operator):
    h = hashlib.sha256()
    for label, cores in (("rhs", b.cores), ("operator", operator)):
        h.update(label.encode("ascii"))
        for g in cores:
            h.update(str(tuple(g.shape)).encode("ascii"))
            h.update(str(g.dtype).encode("ascii"))
            h.update(g.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def numeric_imports():
    os.environ.update({k: v for k, v in child_env().items()
                       if k.endswith("NUM_THREADS") or k == "MKL_THREADING_LAYER"})
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from experiments.neumann_papertruncation_20261024.shared import core, torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return core, torch


def memory_guard(cfg):
    import psutil
    reserve = int(cfg["memory_reserve_mib"] * 1024**2)
    cap = int(cfg["workspace_mib"] * 1024**2)

    def guard(phase, amount):
        available = int(psutil.virtual_memory().available)
        budget = min(cap, max(0, available - reserve))
        if int(amount) > budget:
            raise MemoryError(f"{phase}: needs {int(amount)/1024**2:.1f} MiB; budget {budget/1024**2:.1f} MiB")
    return guard


def estimate_monitor_bytes(x, b, operator):
    """Conservative budget for an untruncated two-application TT monitor."""
    shape = tuple(x.shape)
    d = len(shape)
    itemsize = max(g.element_size() for g in list(x.cores) + list(b.cores))
    xr = [int(x.cores[0].shape[0])] + [int(g.shape[2]) for g in x.cores]
    br = [int(b.cores[0].shape[0])] + [int(g.shape[2]) for g in b.cores]
    ar = [int(operator[0].shape[0])] + [int(g.shape[3]) for g in operator]
    ur = [a * r for a, r in zip(ar, xr)]
    zr = [1] + [br[i] + ur[i] for i in range(1, d)] + [1]
    vr = [a * r for a, r in zip(ar, zr)]

    def stats(ranks):
        sizes = [itemsize * ranks[i] * shape[i] * ranks[i+1] for i in range(d)]
        return sum(sizes), max(sizes), itemsize * max(ranks)**2
    bu, cu, _ = stats(ur)
    bz, cz, _ = stats(zr)
    bv, cv, rv = stats(vr)
    _, cx, rx = stats(xr)
    # The monitor creates A*x, b-A*x, then A*(b-A*x) in order.  During the
    # final QR norm only one working core, its QR input/output and the small R
    # factor are additionally live; the full vector-sized Q is never stored.
    # The per-worker guard still reserves 256 MiB of system memory separately.
    return int(max(2*bu+bz, bz+bv+3*cz,
                   bz+bv+3*cv+4*rv+16*1024**2,
                   bz+3*cx+4*rx+16*1024**2))


def stage_input(cfg, root):
    core, torch = numeric_imports()
    from threadpoolctl import threadpool_limits
    from experiments.overflow_queue_sketch_20261028.problem import build_problem
    out = root / "input"
    out.mkdir()
    started = time.perf_counter()
    guard = memory_guard(cfg)
    guard("local_problem_setup", 128*cfg["d"]*cfg["n"]**2 +
          128*cfg["d"]*cfg["n"]*cfg["reference_terms"]**2)
    with threadpool_limits(limits=1):
        problem = build_problem(cfg["n"], d=cfg["d"], seed=cfg["problem_seed"],
                                reference_terms=cfg["reference_terms"],
                                null_component=cfg["null_component"],
                                arrival_start=cfg["arrival_start"],
                                arrival_end=cfg["arrival_end"],
                                service_rate=cfg["service_rate"],
                                overflow_probability=cfg["overflow_probability"])
        identity = tensor_digest(problem["b"], problem["operator_cores"])
        torch.save(dict(b=problem["b"].cores, operator_cores=problem["operator_cores"]), out / "tt_inputs.pt")
        metadata = dict(problem["metadata"], input_sha256=identity,
                        tt_input_file_sha256=sha(out / "tt_inputs.pt"),
                        reference_passed_to_workers=False, global_matrix_formed=False,
                        global_vector_formed=False, zero_initial_guess=True,
                        transformed_rhs_nonzero=True,
                        primary_metric="transformed_relative_residual",
                        primary_metric_definition="||A(b-Ax)||_2/||Ab||_2",
                        assembly_seconds=time.perf_counter()-started)
        write_json(out / "problem.json", metadata)
    print(json.dumps(dict(event="staged", input_sha256=identity, N=cfg["N"])), flush=True)


def apply_mpo(operator, x, core, torch):
    """Exact generic MPO action without global assembly or truncation."""
    if len(operator) != x.d:
        raise ValueError("MPO and TT vector orders disagree")
    result = []
    for a, g in zip(operator, x.cores):
        if a.shape[2] != g.shape[1]:
            raise ValueError("MPO and TT physical dimensions disagree")
        result.append(torch.einsum("aijb,cjd->acibd", a, g).reshape(
            a.shape[0]*g.shape[0], a.shape[1], a.shape[3]*g.shape[2]))
    return core.TTN(result)


def evaluate_queue_tt(x, problem, core):
    """Actual transformed residual and certified upper bound for old eta_D."""
    if x.shape != problem["b"].shape:
        raise ValueError("Candidate and RHS shapes disagree")
    action = problem["action"]
    residual = core.add_tt(problem["b"], core.scale_left(action(x), -1.0))
    norm = float(core.norm_tt(action(residual)))
    xnorm = float(core.norm_tt(x))
    abnorm = float(problem["_abnorm"])
    lower = float(problem["metadata"]["operator_norm_lower_bound"])
    if lower <= 0 or abnorm <= 0:
        raise ValueError("Positive operator lower bound and transformed RHS norm required")
    return dict(transformed_relative_residual=norm/abnorm,
                backward_error_upper_bound=norm/(lower**2*xnorm+abnorm),
                transformed_residual_norm=norm, solution_norm=xnorm)


def run_worker(cfg, root, seed, method):
    out = root / f"seed_{seed:04d}" / method
    out.mkdir(parents=True, exist_ok=False)
    (out / "checkpoints").mkdir()
    config = dict(cfg, seed=seed, sketch_method=method, basis_cap=cfg["rank_cap"],
                  stop_tol=cfg["model_tol"], max_basis_bytes=int(cfg["workspace_mib"]*1024**2),
                  sketch_workspace_bytes=int(cfg["sketch_workspace_mib"]*1024**2))
    write_json(out / "config.json", config)
    process_started = time.perf_counter()
    rows, history, summary = [], [], {}
    last_id = None
    observer_seconds = 0.
    setup_seconds = None
    started = None
    x = None
    metadata = {}
    unchanged = None
    try:
        core, torch = numeric_imports()
        from threadpoolctl import threadpool_limits
        from experiments.adaptive_ttstack_20261027.solver import solve
        setup_started = time.perf_counter()
        metadata = read_json(root / "input/problem.json")
        if sha(root / "input/tt_inputs.pt") != metadata["tt_input_file_sha256"]:
            raise ValueError("Shared TT input file changed")
        stored = torch.load(root / "input/tt_inputs.pt", map_location="cpu", weights_only=True)
        b = core.TTN(stored["b"])
        operator = tuple(stored["operator_cores"])
        p = dict(shape=(cfg["n"],)*cfg["d"], index=1, b=b,
                 operator_cores=operator, metadata=metadata)
        p["action"] = lambda value: apply_mpo(operator, value, core, torch)
        guard = memory_guard(cfg)
        with threadpool_limits(limits=1):
            guard("transformed_rhs_norm", 64*1024**2 + 16*sum(g.numel()*g.element_size() for g in b.cores))
            p["_abnorm"] = core.norm_tt(p["action"](b))
        initial_hash = tensor_digest(b, operator)
        if initial_hash != metadata["input_sha256"]:
            raise ValueError("Staged mathematical input differs from its hash")
        setup_seconds = time.perf_counter() - setup_started

        def monitor(candidate, state):
            nonlocal last_id, observer_seconds
            began = time.perf_counter()
            try:
                guard("actual_transformed_TT_monitor", estimate_monitor_bytes(candidate, b, operator))
                values = evaluate_queue_tt(candidate, p, core)
                k = int(state.get("correction_dimension", state.get("iteration", 0)))
                eta = float(values[METRICS[0]])
                accepted = math.isfinite(eta) and eta <= cfg["target"]
                path = out / "checkpoints" / f"k{k:05d}_{len(rows):03d}.pt"
                torch.save(candidate.cores, path)
                row = safe(dict(state, **values, seed=seed, method=method,
                                iteration=k, k=k, target_met=accepted,
                                wall_seconds=time.perf_counter()-started,
                                solution_path=str(path), solution_rank=max(candidate.ranks)))
                rows.append(row)
                write_json(out / "trajectory.json", rows)
                last_id = id(candidate)
                print(json.dumps(dict(event="checkpoint", seed=seed, method=method,
                                      k=k, eta=eta, seconds=row["wall_seconds"],
                                      target_met=accepted)), flush=True)
                return accepted
            finally:
                observer_seconds += time.perf_counter()-began

        def hook(row):
            value = safe(row)
            history.append(value)
            with (out / "native.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+"\n")

        started = time.perf_counter()
        print(json.dumps(dict(event="started", seed=seed, method=method,
                              input_sha256=initial_hash)), flush=True)
        with threadpool_limits(limits=1):
            x, returned_history, summary = solve(p, config, out / "samples", hook=hook,
                                                guard=guard, monitor=monitor)
            if returned_history is not None:
                history = returned_history
            summary = dict(summary)
            if x is not None and id(x) != last_id:
                k = summary.get("returned_correction_dimension", summary.get("returned_iteration", summary.get("iterations", 0)))
                # A recovered older checkpoint retains its original time; do not
                # append a decreasing-k measurement after a failed later attempt.
                known = next((r for r in reversed(rows) if r["iteration"] == k), None)
                if known is None or not summary.get("returned_checkpoint_fallback"):
                    monitor(x, dict(correction_dimension=k, phase="returned_final",
                                    native_status=summary.get("status")))
        unchanged = tensor_digest(b, operator) == initial_hash
        if not unchanged:
            raise RuntimeError("Solver mutated the shared mathematical input")
    except Exception as exc:
        failure = "resource_limit" if isinstance(exc, MemoryError) else "error"
        summary = dict(summary, status=failure, error=f"{type(exc).__name__}: {exc}",
                       worker_exception=True)
        (out / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print(json.dumps(dict(event="worker_exception", seed=seed, method=method,
                              status=failure, error=summary["error"])), flush=True)
    finally:
        verified = rows[-1] if rows else None
        # This preserves only a real saved/verified TT candidate, including when
        # the solver failed after an earlier valid checkpoint.
        if verified is not None:
            verified["returned_final_endpoint"] = True
            try:
                shutil.copy2(verified["solution_path"], out / "solution.pt")
            except OSError as exc:
                summary.update(status="resource_limit", final_solution_copy_error=str(exc))
        if "b" in locals() and "initial_hash" in locals():
            unchanged = tensor_digest(b, operator) == initial_hash
        elapsed = time.perf_counter()-started if started is not None else None
        solver_report = dict(summary)
        summary.update(seed=seed, method=method, n=cfg["n"], d=cfg["d"], N=cfg["N"],
                       target=cfg["target"], target_met=bool(verified and verified["target_met"]),
                       returned_solution=verified is not None,
                       returned_correction_dimension=verified["iteration"] if verified else None,
                       metrics={k: verified[k] for k in METRICS} if verified else {},
                       algorithm_seconds=elapsed, representation_setup_seconds=setup_seconds,
                       total_seconds=(setup_seconds+elapsed) if setup_seconds is not None and elapsed is not None else None,
                       worker_seconds=time.perf_counter()-process_started,
                       observer_seconds=observer_seconds,
                       first_target_seconds=next((r["wall_seconds"] for r in rows if r["target_met"]), None),
                       first_target_checkpoint=next((r["iteration"] for r in rows if r["target_met"]), None),
                       last_verified_seconds=verified["wall_seconds"] if verified else None,
                       solution_path=(str(out / "solution.pt") if (out / "solution.pt").is_file()
                                      else verified["solution_path"]) if verified else None,
                       input_problem_sha256=metadata.get("input_sha256"), input_problem_unchanged=unchanged,
                       reference_passed_to_worker=False, reference_used_for_stopping=False,
                       global_matrix_formed=False, global_vector_formed=False,
                       threads=1, dtype="float64", solver_report=solver_report,
                       timing_definition="algorithm_seconds includes solver setup/pilot/growth/recovery/disk/cleanup and worker final verification/save; total_seconds adds representation setup; interpreter/import and common problem construction excluded")
        summary.setdefault("status", "worker_incomplete")
        write_json(out / "trajectory.json", rows)
        write_json(out / "history.json", history)
        write_json(out / "summary.json", summary)
        write_json(out / "completed.json", dict(completed=True, status=summary["status"], target_met=summary["target_met"]))
        print(json.dumps(dict(event="finished", seed=seed, method=method,
                              status=summary["status"], target_met=summary["target_met"],
                              seconds=elapsed)), flush=True)


def aggregate(root, cfg, process_results):
    summaries, trajectory = [], []
    process_by_key = {(x["seed"], x["method"]): x for x in process_results}
    for job in planned_jobs(cfg):
        out = root / job["directory"]
        process = process_by_key.get((job["seed"], job["method"]), {})
        if (out / "summary.json").is_file():
            summary = read_json(out / "summary.json")
        else:
            summary = dict(seed=job["seed"], method=job["method"],
                           status=process.get("status", "not_started"), target_met=False,
                           returned_solution=False, metrics={}, algorithm_seconds=None,
                           total_seconds=None, error="Worker did not write a complete summary")
        summary.update(process_returncode=process.get("returncode"), process_seconds=process.get("seconds"))
        summaries.append(summary)
        if (out / "trajectory.json").is_file():
            trajectory.extend(read_json(out / "trajectory.json"))
    hashes = read_json(root / "SOURCE_SHA256.json")
    source_unchanged = all((root / "source" / p).is_file() and sha(root / "source" / p) == h
                           for p, h in hashes.items())
    table, pairs, basis_audit = [], [], []
    for seed in cfg["seeds"]:
        vectors = {s["method"]: (s.get("adaptive_outer") or {}).get("basis_sha256", [])
                   for s in summaries if s["seed"] == seed}
        checks = []
        for i, first in enumerate(cfg["methods"]):
            for second in cfg["methods"][i+1:]:
                a, b = vectors.get(first, []), vectors.get(second, [])
                count = min(len(a), len(b))
                differences = [j+1 for j in range(count) if a[j] != b[j]]
                checks.append(dict(first=first, second=second, shared_directions=count,
                                   mismatch_directions=differences,
                                   prefix_identical=(not differences) if count else None))
        basis_audit.append(dict(seed=seed, directions={k: len(v) for k, v in vectors.items()},
                                pairwise=checks,
                                all_available_prefixes_identical=all(not c["mismatch_directions"] for c in checks),
                                every_arm_has_basis=all(vectors.get(m) for m in cfg["methods"])))
    for method in cfg["methods"]:
        group = [s for s in summaries if s["method"] == method]
        successful = [s for s in group if s["target_met"]]
        table.append(dict(method=method, requested=len(group), success=len(successful),
                          statuses={status: sum(s["status"] == status for s in group)
                                    for status in sorted({s["status"] for s in group})},
                          median_success_total_seconds=statistics.median(s["total_seconds"] for s in successful) if successful else None,
                          median_success_first_target_seconds=statistics.median(s["first_target_seconds"] for s in successful) if successful else None))
    for baseline, candidate in (("kr_fixed", "otts_fixed"), ("kr_fixed", "kr_adaptive"),
                                ("kr_fixed", "otts_adaptive"), ("kr_adaptive", "otts_adaptive"),
                                ("otts_fixed", "otts_adaptive")):
        if baseline not in cfg["methods"] or candidate not in cfg["methods"]:
            continue
        records = []
        for seed in cfg["seeds"]:
            a = next(s for s in summaries if s["seed"] == seed and s["method"] == baseline)
            b = next(s for s in summaries if s["seed"] == seed and s["method"] == candidate)
            eligible = a["target_met"] and b["target_met"] and a.get("input_problem_sha256") == b.get("input_problem_sha256")
            records.append(dict(seed=seed, eligible=eligible,
                                baseline_status=a["status"], candidate_status=b["status"],
                                total_speedup=a["total_seconds"]/b["total_seconds"] if eligible else None,
                                first_target_speedup=a["first_target_seconds"]/b["first_target_seconds"] if eligible else None))
        good = [r for r in records if r["eligible"]]
        pairs.append(dict(baseline=baseline, candidate=candidate, seeds=records,
                          successful_pairs=len(good), requested_pairs=len(records),
                          median_total_speedup=statistics.median(r["total_speedup"] for r in good) if good else None,
                          median_first_target_speedup=statistics.median(r["first_target_speedup"] for r in good) if good else None,
                          speedup_definition="baseline_time/candidate_time; only paired target successes"))
    write_json(root / "summary.json", summaries)
    write_json(root / "trajectory.json", trajectory)
    write_json(root / "aggregate.json", dict(methods=table, paired_speedups=pairs,
               basis_prefix_audit=basis_audit,
               basis_prefixes_identical=all(a["all_available_prefixes_identical"] for a in basis_audit),
               source_unchanged=source_unchanged, all_seeds_retained=True,
               failures_excluded_from_speed_ratios_only=True))
    write_json(root / "process_results.json", process_results)
    fields = ["seed", "method", "status", "target_met", "returned_correction_dimension",
              "algorithm_seconds", "representation_setup_seconds", "total_seconds",
              "first_target_seconds", "last_verified_seconds", "transformed_relative_residual",
              "backward_error_upper_bound", "error"]
    with (root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            flat = dict(row, **row.get("metrics", {}))
            writer.writerow({k: flat.get(k) for k in fields})
    write_json(root / "completed.json", dict(completed=True, jobs=len(summaries),
               all_jobs_started=len(process_results) == len(summaries),
               successes=sum(s["target_met"] for s in summaries), sources_unchanged=source_unchanged))
    return table


def launch(command, log, timeout):
    started = time.perf_counter()
    status = "process_completed"
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=str(ROOT), env=child_env(),
                                   stdout=stream, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            code = process.wait()
            status = "worker_timeout"
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if code and status == "process_completed":
        status = "worker_process_error"
    return dict(returncode=code, seconds=time.perf_counter()-started, status=status)


def parent(cfg, output):
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "rawlogs").mkdir()
    source, hashes = snapshot_sources(root)
    write_json(root / "config.json", cfg)
    jobs = planned_jobs(cfg)
    write_json(root / "manifest.json", dict(config=cfg, jobs=jobs,
               source_root=str(source), SOURCE_SHA256=hashes,
               paired_by="identical problem, outer seed, fixed STTA seed and acceptance target",
               order="cyclic rotation by seed-list position; no seed selection or early success filtering",
               process_isolation=True, parallel_workers=False, threads=1, dtype="float64",
               reference_used_by_workers=False, common_input_staged_once=True,
               metric="||A(b-Ax)||_2/||Ab||_2",
               secondary_metric="backward_error_upper_bound; lower bound on ||A||_2 used in denominator",
               interpreter=sys.executable, created=datetime.now().isoformat()))
    runner = source / RELATIVE_RUNNER
    base = [sys.executable, "-u", str(runner), "--config", str(root / "config.json"), "--run-root", str(root)]
    stage = launch(base + ["--stage"], root / "rawlogs/stage.log", 120.)
    write_json(root / "stage_process.json", stage)
    results = []
    if stage["returncode"]:
        aggregate(root, cfg, results)
        raise RuntimeError(f"Common input construction failed; see {root / 'rawlogs/stage.log'}")
    try:
        for job in jobs:
            print(json.dumps(dict(event="launch", **job)), flush=True)
            result = launch(base + ["--worker", "--seed", str(job["seed"]), "--method", job["method"]],
                            root / "rawlogs" / f"seed_{job['seed']:04d}_{job['method']}.log",
                            cfg["max_seconds"] + 120.)
            result.update(job)
            results.append(result)
            write_json(root / "process_results.json", results)
            print(json.dumps(dict(event="process_finished", **result)), flush=True)
    finally:
        table = aggregate(root, cfg, results)
        print(json.dumps(dict(event="aggregated", output=str(root), methods=table)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--d", type=int, default=6)
    parser.add_argument("--seeds", nargs="+", default=["0", "1", "2"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--rank-candidates", nargs="+", default=["4", "8", "16"])
    for key in ("maxit", "rank_cap", "rows", "initial_rows", "block_rank", "oversampling",
                "quality_check_every", "quality_patience", "stta_seed", "pilot_repeats",
                "problem_seed", "reference_terms"):
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=DEFAULT_CONFIG[key])
    for key in ("max_seconds", "target", "round_eps", "update_round_eps", "model_tol",
                "quality_rse_tol", "workspace_mib", "memory_reserve_mib", "sketch_workspace_mib",
                "null_component", "arrival_start", "arrival_end", "service_rate",
                "overflow_probability"):
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=DEFAULT_CONFIG[key])
    parser.add_argument("--output", type=Path, default=ROOT / "output/experiments/overflow_queue_sketch_20261028" /
                        datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    parser.add_argument("--dry-run", action="store_true", help="Print the frozen plan without importing numerical libraries or creating files")
    internal = parser.add_mutually_exclusive_group()
    internal.add_argument("--stage", action="store_true", help=argparse.SUPPRESS)
    internal.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--run-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker or args.stage:
        if args.config is None or args.run_root is None:
            parser.error("Internal worker/stage requires --config and --run-root")
        cfg = validate_config(read_json(args.config))
        if args.stage:
            stage_input(cfg, args.run_root.resolve())
        else:
            if args.seed not in cfg["seeds"] or args.method not in cfg["methods"]:
                parser.error("Worker seed/method is outside the frozen plan")
            run_worker(cfg, args.run_root.resolve(), args.seed, args.method)
        return
    values = {k: getattr(args, k) for k in DEFAULT_CONFIG if hasattr(args, k)}
    values.update(seeds=csv_list(args.seeds, int), methods=csv_list(args.methods),
                  rank_candidates=csv_list(args.rank_candidates, int))
    cfg = validate_config(values)
    if args.dry_run:
        print(json.dumps(dict(config=cfg, jobs=planned_jobs(cfg), output=str(args.output.resolve()),
                              numerical_imports=False, files_created=False), indent=2))
        return
    parent(cfg, args.output)


if __name__ == "__main__":
    main()
