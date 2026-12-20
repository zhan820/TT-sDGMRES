"""Self-contained notebook benchmark process controller and worker.

This module imports only Python's standard library until a worker starts.
The notebook writes its embedded sources into a new run/source directory.
Each algorithm then runs in a fresh process, with no TT runtime in DGMRES.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time

METHOD_LABELS = {"dgmres": "DGMRES (full vectors)",
                 "tt_dgmres": "TT-DGMRES (full MGS)",
                 "sdgmres": "TT-sDGMRES (ell=1)"}
CASE_REGISTRY = {
    "jordan": {
        "label": "Jordan-Neumann / variable Drazin index",
        "description": "A=B kron I+I kron L, B contains a scaled nilpotent Jordan block, broad active RHS, index(A)=a.",
        "builder_module": "experiments.jordan_index2_comparison_20261027.problem",
        "builder_name": "build_problem",
        "tt_action_module": "experiments.jordan_index2_comparison_20261027.problem",
        "tt_action_name": "structured_action",
        "dense_action_module": "experiments.jordan_index2_comparison_20261027.problem",
        "dense_action_name": "DenseAction",
        "index": 2,
    }
}
DEFAULT_CONFIG = dict(
    case="jordan", n=12, d=6, methods=["dgmres", "tt_dgmres", "sdgmres"],
    maxit=200, target=1e-8, round_eps=1e-12, update_round_eps=1e-12,
    rank_cap=64, rows=400, block_rank=8, seed=0, ell=1,
    model_tol=1e-12, max_seconds=600., workspace_mib=1536., basis_mib=3072.,
    memory_reserve_mib=512., basis_headroom_mib=128., sketch_workspace_mib=64.,
    checkpoint_every=8, checkpoints=None, native_monitor_gap=10,
    problem_seed=2026, reference_terms=3, null_component=.1, diffusion=1.,
    jordan_index=2, jordan_strength=.1, tail_min=.25, tail_max=.75,
    dense_basis_storage="disk",
)
METRICS = ("spectral_backward_error", "transformed_relative_residual",
           "transformed_residual_norm", "solution_norm",
           "generalized_nullspace_component", "relative_generalized_nullspace_component")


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
    text = json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False)
    temporary = path.with_suffix(path.suffix+".partial")
    temporary.write_text(text+"\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_config(config):
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config)
    if cfg["case"] not in CASE_REGISTRY:
        raise ValueError("Unknown case; add its builder and compatible actions to CASE_REGISTRY first")
    integers = {"n": 3, "d": 2, "maxit": 1, "rank_cap": 1,
                "rows": 1, "block_rank": 1, "seed": 0, "ell": 1,
                "checkpoint_every": 1, "native_monitor_gap": 1,
                "problem_seed": 0, "reference_terms": 2, "jordan_index": 1}
    for key, minimum in integers.items():
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if cfg["rank_cap"] > 1000:
        raise ValueError("The TT rank cap must not exceed the requested hard maximum 1000")
    if cfg["ell"] != 1:
        raise ValueError("This frozen randomized method implements ell=1 only")
    for key in ("target", "round_eps", "update_round_eps", "model_tol"):
        value = float(cfg[key])
        if not math.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"{key} must be finite and between 0 and 1")
        cfg[key] = value
    for key in ("max_seconds", "workspace_mib", "basis_mib", "sketch_workspace_mib", "diffusion"):
        value = float(cfg[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
        cfg[key] = value
    for key in ("memory_reserve_mib", "basis_headroom_mib"):
        value = float(cfg[key])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
        cfg[key] = value
    cfg["null_component"] = float(cfg["null_component"])
    if not math.isfinite(cfg["null_component"]):
        raise ValueError("null_component must be finite")
    methods = list(cfg["methods"])
    if not methods or len(set(methods)) != len(methods) or any(m not in METHOD_LABELS for m in methods):
        raise ValueError("Select one or more distinct implemented methods")
    cfg["methods"] = [m for m in METHOD_LABELS if m in methods]
    if "sdgmres" in methods:
        if cfg["rows"] < cfg["maxit"]+1 or cfg["rows"] % cfg["block_rank"]:
            raise ValueError("Sketch rows must be >= maxit+1 and divisible by block_rank")
        if cfg["block_rank"] > cfg["n"]**cfg["d"]:
            raise ValueError("TTStack block_rank must not exceed the tensor's total dimension")
    supplied = cfg["checkpoints"]
    if supplied is None:
        supplied = [1, 2, 4]+list(range(cfg["checkpoint_every"], cfg["maxit"]+1, cfg["checkpoint_every"]))
    if any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in supplied):
        raise ValueError("checkpoints must contain positive integers")
    cfg["checkpoints"] = sorted({k for k in supplied if k <= cfg["maxit"]} | {cfg["maxit"]})
    cfg["N"] = cfg["n"]**cfg["d"]
    cfg["index"] = cfg["jordan_index"]
    if cfg["index"] > cfg["n"]:
        raise ValueError("Jordan block must fit in the first physical mode")
    for key in ("jordan_strength", "tail_min", "tail_max"):
        cfg[key] = float(cfg[key])
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(key + " must be finite and positive")
    if cfg["tail_min"] > cfg["tail_max"]:
        raise ValueError("Positive tail bounds are reversed")
    if cfg["dense_basis_storage"] not in ("ram", "disk"):
        raise ValueError("dense_basis_storage must be ram or disk")
    return cfg


def build_commands(config, source_root, runroot, python_executable=None):
    """Write a fresh run protocol and return sequential child-process commands."""
    cfg = validate_config(config)
    source_root, runroot = Path(source_root).resolve(), Path(runroot).resolve()
    executable = str(python_executable or sys.executable)
    runner = source_root/"notebook_benchmark_runtime.py"
    if not runner.is_file():
        raise FileNotFoundError("Materialize the notebook's embedded runtime in source_root first")
    runroot.mkdir(parents=True, exist_ok=True)
    if (runroot/"config.json").exists() or (runroot/"input").exists():
        raise FileExistsError("Use a new run directory; existing measurements are never overwritten")
    write_json(runroot/"config.json", cfg)
    manifest = dict(case=cfg["case"], case_label=CASE_REGISTRY[cfg["case"]]["label"],
        n=cfg["n"], d=cfg["d"], N=cfg["N"], methods=cfg["methods"], target=cfg["target"], config=cfg,
        primary_metrics=[METRICS[0]], threads=1, dtype="float64", index=cfg["index"],
        backward_error_definition="||A^a(b-Ax)||_2/(||A||_2^(a+1) ||x||_2+||A^a b||_2)",
        dense_basis_storage=cfg["dense_basis_storage"],
        speed_interpretation="Dense basis file I/O is included; storage-constrained baseline, not pure arithmetic speedup",
        reference_used_for_stopping=False, global_matrix_formed=False,
        random_orthogonalization="ell=1 (fixed)", restarts=0, whitening=False,
        preconditioner=None, operator_power_cache=False, adaptive_truncation=False,
        random_recovery="fixed two-sided STTA, target rank=rank_cap, oversampling=20, seed=sketch_seed+1",
        timing="one fresh sequential process per method; solve clock includes recovery, actual backward-error evaluation, solution checkpoints and earlier logs; construction and input setup reported separately",
        source_root=str(source_root), process_isolation=True)
    manifest["source_sha256"] = {str(p.relative_to(source_root)).replace("\\", "/"): file_sha(p)
        for p in sorted(source_root.rglob("*.py"))}
    write_json(runroot/"manifest.json", manifest)
    base = ["--config", str(runroot/"config.json"), "--source-root", str(source_root), "--run-root", str(runroot)]
    commands = [dict(name="构造公共算例", method=None,
                     cmd=[executable, "-u", str(runner), "stage"]+base, out=str(runroot/"input"))]
    for method in cfg["methods"]:
        commands.append(dict(name=METHOD_LABELS[method], method=method,
            cmd=[executable, "-u", str(runner), "worker"]+base+["--method", method], out=str(runroot/method)))
    return commands


def _import_callable(case, prefix):
    spec = CASE_REGISTRY[case]
    return getattr(importlib.import_module(spec[prefix+"_module"]), spec[prefix+"_name"])


def stage_input(cfg, root):
    """Build one shared RHS, keeping the manufactured solution outside workers."""
    import numpy as np
    import psutil
    from threadpoolctl import threadpool_limits
    from experiments.neumann_papertruncation_20261024.shared import core, torch
    from experiments.neumann_dense_pair_20261026.dense_problem import tt_to_dense
    out = root/"input"
    out.mkdir()
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        # MPO blocks and the DCT basis use local n-by-n arrays.  Even with
        # no global matrix, very large physical modes need a setup check.
        estimated_local_bytes = (128*cfg["d"]*cfg["n"]**2
            +128*cfg["d"]*cfg["n"]*max(1, cfg["reference_terms"])**2)
        setup_available = int(psutil.virtual_memory().available)
        setup_budget = min(int(cfg["workspace_mib"]*1024**2),
            max(0, setup_available-int(cfg["memory_reserve_mib"]*1024**2)))
        if estimated_local_bytes > setup_budget:
            raise MemoryError(f"Local MPO/DCT construction needs an estimated {estimated_local_bytes/1024**2:.1f} MiB; the configured available setup budget is {setup_budget/1024**2:.1f} MiB")
        builder = _import_callable(cfg["case"], "builder")
        p = builder(cfg["n"], d=cfg["d"], seed=cfg["problem_seed"],
                    reference_terms=cfg["reference_terms"], null_component=cfg["null_component"],
                    diffusion=cfg["diffusion"], jordan_index=cfg["jordan_index"],
                    jordan_strength=cfg["jordan_strength"],
                    tail_min=cfg["tail_min"], tail_max=cfg["tail_max"])
        digest = hashlib.sha256()
        for key in ("b", "q", "reference"):
            for g in p[key].cores:
                digest.update(g.numpy().tobytes())
        for g in p["operator_cores"]:
            digest.update(g.numpy().tobytes())
        # Only b and operator cores cross the input boundary; q and x_star do not.
        torch.save(dict(b=p["b"].cores, operator_cores=p["operator_cores"]), out/"tt_inputs.pt")
        metadata = dict(p["metadata"], input_sha256=digest.hexdigest(),
            tt_input_file_sha256=file_sha(out/"tt_inputs.pt"), reference_passed_to_workers=False,
            global_matrix_formed=False, primary_metric=METRICS[0],
            local_setup_estimated_bytes=estimated_local_bytes, local_setup_budget_bytes=setup_budget)
        if "dgmres" in cfg["methods"]:
            # Avoid expanding n**d when even a handful of full vectors cannot fit.
            # This is an explicit resource skip, not a convergence failure.
            needed = 8*cfg["N"]*8
            available = int(psutil.virtual_memory().available)
            reserve = int(cfg["memory_reserve_mib"]*1024**2)
            dense_allowed = needed <= max(0, available-reserve)
            metadata.update(dense_preflight_required_bytes=needed,
                dense_preflight_available_bytes=available,
                dense_preflight_reserve_bytes=reserve, dense_allowed=dense_allowed)
            if dense_allowed:
                b = tt_to_dense(p["b"])
                np.save(out/"b.npy", b, allow_pickle=False)
                metadata.update(dense_rhs_array_sha256=hashlib.sha256(memoryview(b).cast("B")).hexdigest(),
                                rhs_file_sha256=file_sha(out/"b.npy"))
            else:
                metadata["dense_skip_reason"] = "Not enough available memory for the dense RHS and eight full vectors plus the configured reserve"
        metadata["assembly_seconds"] = time.perf_counter()-started
        write_json(out/"problem.json", metadata)
        write_json(root/"problem.json", metadata)
    print(json.dumps(dict(event="prepared", case=cfg["case"], n=cfg["n"], d=cfg["d"], N=cfg["N"],
        seconds=metadata["assembly_seconds"], dense_allowed=metadata.get("dense_allowed"),
        input_sha256=metadata["input_sha256"])), flush=True)


def _ratio(a, b):
    return float(a/b) if b > 0 else (0. if a == 0 else math.inf)


def estimate_transformed_monitor_bytes(x, b, operator_cores, index):
    """Conservative per-phase memory estimate of an untruncated TT metric."""
    shape = tuple(map(int, x.shape))
    d = len(shape)
    itemsize = max(g.element_size() for g in list(x.cores)+list(b.cores))
    xr = [1] + [int(g.shape[2]) for g in x.cores]
    br = [1] + [int(g.shape[2]) for g in b.cores]
    ar = [1] + [int(g.shape[3]) for g in operator_cores]
    def stats(ranks):
        sizes = [itemsize*ranks[i]*shape[i]*ranks[i+1] for i in range(d)]
        return sum(sizes), max(sizes), itemsize*max(ranks)**2
    ur = [u*v for u,v in zip(ar,xr)]
    rr = [1]+[br[i]+ur[i] for i in range(1,d)]+[1]
    bu, _, _ = stats(ur)
    base, _, _ = stats(rr)
    phases = [2*bu+base]
    for _ in range(index):
        nxt = [u*v for u,v in zip(ar,rr)]
        previous, _, _ = stats(rr)
        value, largest, square = stats(nxt)
        phases.append(base+previous+value+6*largest+4*square)
        rr = nxt
    _, largest_x, square_x = stats(xr)
    phases.append(base+6*largest_x+4*square_x)
    return int(max(phases)+64*1024**2)


def run_worker(cfg, root, method):
    import gc
    import numpy as np
    import psutil
    from threadpoolctl import threadpool_limits
    out = root/method
    out.mkdir()
    checkpoint_dir = out/"checkpoints"
    checkpoint_dir.mkdir()
    metadata = read_json(root/"input"/"problem.json")
    config = dict(cfg, basis_cap=cfg["rank_cap"], stop_tol=cfg["model_tol"],
        max_basis_bytes=int(cfg["basis_mib"]*1024**2),
        memory_reserve_bytes=int(cfg["memory_reserve_mib"]*1024**2),
        sketch_workspace_bytes=int(cfg["sketch_workspace_mib"]*1024**2),
        dgks_reorthogonalize=True, action_workspace_vectors=4.)
    reserve = config["memory_reserve_bytes"]
    if method == "dgmres" and not metadata.get("dense_allowed", False):
        summary = dict(method=method, status="resource_limit", error=metadata.get("dense_skip_reason"),
            returned_solution=False, metrics={}, target_met=False, algorithm_seconds=0.,
            returned_correction_dimension=0, n=cfg["n"], d=cfg["d"], N=cfg["N"], config=config,
            representation_setup_seconds=0., torch_loaded=False,
            resource_skip_before_solve=True, input_problem_sha256=metadata["input_sha256"])
        write_json(out/"summary.json", [summary]); write_json(out/"trajectory.json", [])
        write_json(out/"completed.json", dict(completed=True, skipped=True, target_met=False))
        print(json.dumps(dict(event="skipped", **summary)), flush=True)
        return
    setup_started = time.perf_counter()
    is_dense = method == "dgmres"
    if is_dense:
        from scipy.linalg.blas import dnrm2
        from experiments.jordan_index2_comparison_20261027.dense_solver import solve
        assert "torch" not in sys.modules, "The ordinary DGMRES process must stay NumPy-only"
        b = np.load(root/"input"/"b.npy", allow_pickle=False)
        if b.ndim != 1 or b.dtype != np.float64 or not b.flags.c_contiguous or b.size != cfg["N"]:
            raise TypeError("Dense RHS must be a contiguous complete float64 vector matching the configured n**d dimension")
        if tuple(metadata["shape"]) != (cfg["n"],)*cfg["d"]:
            raise ValueError("Staged input shape differs from the configured n and d")
        b.flags.writeable = False
        input_hash = hashlib.sha256(memoryview(b).cast("B")).hexdigest()
        if input_hash != metadata["dense_rhs_array_sha256"]:
            raise ValueError("Staged dense RHS changed")
        action = _import_callable(cfg["case"], "dense_action")((cfg["n"],)*cfg["d"], metadata["parameters"])
        transformed_b = b
        for _ in range(cfg["index"]):
            transformed_b = action(transformed_b)
        abnorm = float(dnrm2(transformed_b))
        del transformed_b
        solver_input = dict(b=b, action=action, index=cfg["index"],
                            operator_norm=metadata["operator_spectral_norm"],
                            abnorm=abnorm, shape=tuple(metadata["shape"]))
        config["dense_basis_directory"] = str(out/"arnoldi_basis")
        norm_A = float(metadata["operator_spectral_norm"])

        from experiments.jordan_index2_comparison_20261027.metrics import evaluate_dense
        def evaluate(x):
            return evaluate_dense(x, solver_input)

        def save(x, path):
            np.save(path, x, allow_pickle=False)

        available = int(psutil.virtual_memory().available)
        headroom = int(cfg["basis_headroom_mib"]*1024**2)
        if cfg["dense_basis_storage"] == "ram":
            config["max_basis_bytes"] = min(config["max_basis_bytes"], max(0, available-reserve-headroom))
        else:
            config["max_basis_bytes"] = 8*cfg["N"]*(cfg["maxit"]+cfg["index"]+2)
    else:
        from experiments.neumann_papertruncation_20261024.shared import core, torch
        from experiments.jordan_index2_comparison_20261027.metrics import evaluate_tt
        if file_sha(root/"input"/"tt_inputs.pt") != metadata["tt_input_file_sha256"]:
            raise ValueError("Staged TT input changed")
        stored = torch.load(root/"input"/"tt_inputs.pt", map_location="cpu", weights_only=True)
        operator_view = dict(metadata=metadata, index=cfg["index"], shape=(cfg["n"],)*cfg["d"],
                             operator_cores=tuple(stored["operator_cores"]))
        action_function = _import_callable(cfg["case"], "tt_action")
        action = lambda x: action_function(operator_view, x)
        b = core.TTN(stored["b"])
        transformed_b = b
        for _ in range(cfg["index"]):
            transformed_b = action(transformed_b)
        solver_input = dict(operator_view, b=b, action=action, _abnorm=core.norm_tt(transformed_b))
        del transformed_b
        input_hash = hashlib.sha256(b"".join(g.numpy().tobytes() for g in b.cores)).hexdigest()
        if method == "tt_dgmres":
            from experiments.jordan_index2_comparison_20261027.full_solver import solve
        else:
            from experiments.jordan_index2_comparison_20261027.sketched_solver import solve

        def evaluate(x):
            return evaluate_tt(x, solver_input)

        def save(x, path):
            torch.save(x.cores, path)

        available = int(psutil.virtual_memory().available)
        config["max_basis_bytes"] = min(config["max_basis_bytes"], max(0, available-reserve))
    setup_seconds = time.perf_counter()-setup_started
    write_json(out/"manifest.json", dict(method=method, config=config, input_problem_sha256=metadata["input_sha256"],
        representation_setup_seconds=setup_seconds, threads=1,
        ordinary_tt_update_epsilon=cfg["update_round_eps"] if method=="tt_dgmres" else None,
        random_update_epsilon=cfg["round_eps"] if method=="sdgmres" else None,
        source_manifest="../manifest.json", reference_used=False))
    rows, history = [], []
    observer_seconds = 0.
    last_id = None

    def guard(phase, amount):
        free = int(psutil.virtual_memory().available)
        allowed = max(0, free-reserve)
        if not is_dense:
            allowed = min(allowed, int(cfg["workspace_mib"]*1024**2))
        if amount > allowed:
            raise MemoryError(f"{phase}: needs {amount/1024**2:.1f} MiB, available budget {allowed/1024**2:.1f} MiB")

    gc.collect()
    started = time.perf_counter()

    def monitor(x, state):
        nonlocal last_id, observer_seconds
        began = time.perf_counter()
        if is_dense:
            guard("actual_backward_monitor", 3*b.nbytes)
        else:
            amount = estimate_transformed_monitor_bytes(x, b, stored["operator_cores"], cfg["index"])
            guard("actual_backward_TT_monitor", amount)
        metrics = evaluate(x)
        k = int(state.get("correction_dimension", state.get("iteration", 0)))
        accepted = math.isfinite(metrics[METRICS[0]]) and metrics[METRICS[0]] <= cfg["target"]
        path = checkpoint_dir/(f"k{k:05d}_{len(rows):03d}"+(".npy" if is_dense else ".pt"))
        save(x, path)
        row = safe(dict(state, **metrics, method=method, iteration=k, k=k,
            target_met=accepted, backward_target_met=accepted, solution_path=str(path),
            solution_rank=None if is_dense else max(x.ranks), wall_seconds=time.perf_counter()-started))
        rows.append(row)
        write_json(out/"trajectory.json", rows)
        print(json.dumps(dict(event="checkpoint", method=method, k=k,
            eta=metrics[METRICS[0]], seconds=row["wall_seconds"], target_met=accepted)), flush=True)
        observer_seconds += time.perf_counter()-began
        last_id = id(x)
        return accepted

    def hook(row):
        item = safe(row)
        with (out/"native.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item, ensure_ascii=False)+"\n")
        k = int(row.get("correction_dimension", row.get("iteration", 0)))
        if k % 10 == 0:
            print(json.dumps(dict(event="native_progress", method=method, **item), ensure_ascii=False), flush=True)

    print(json.dumps(dict(event="start", method=method, config=config, N=cfg["N"],
        representation_setup_seconds=setup_seconds, torch_loaded="torch" in sys.modules)), flush=True)
    with threadpool_limits(limits=1):
        final_monitor_error = None
        try:
            if method == "sdgmres":
                x, history, summary = solve(solver_input, config, out/"samples", hook=hook, guard=guard, monitor=monitor)
            else:
                x, history, summary = solve(solver_input, config, hook=hook, guard=guard, monitor=monitor)
        except MemoryError as exc:
            # Some failures happen outside the solver's guarded iteration body.
            # Only checkpoints already evaluated and saved can be returned.
            x = None
            final_monitor_error = f"MemoryError: {exc}"
            summary = dict(status="resource_limit", error=final_monitor_error,
                           returned_solution=False, solver_memory_error_escaped=True)
            history = []
            native_path = out/"native.jsonl"
            if native_path.is_file():
                for line in native_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        history.append(json.loads(line))
        native_returned_k = summary.get("returned_correction_dimension",
            summary.get("correction_dimension", summary.get("returned_iteration")))
        native_returned_iteration = summary.get("returned_iteration")
        if x is not None and id(x) != last_id:
            k = summary.get("returned_correction_dimension", summary.get("returned_iteration", summary.get("iterations", 0)))
            try:
                monitor(x, dict(correction_dimension=k, returned_iteration=summary.get("returned_iteration", k),
                                phase="returned_final", native_status=summary["status"]))
            except MemoryError as exc:
                final_monitor_error = f"MemoryError: {exc}"
                summary.update(status="resource_limit", final_monitor_error=final_monitor_error,
                               error=summary.get("error") or final_monitor_error)
                x = None
                gc.collect()
        elapsed = time.perf_counter()-started
        # Keep the timestamp of the actual verification. Failed work after an
        # earlier checkpoint belongs in algorithm_seconds, not its plotted time.
        verified = rows[-1] if rows and Path(rows[-1]["solution_path"]).is_file() else None
        current_is_verified = x is not None and id(x) == last_id and verified is not None
        checkpoint_fallback = bool(verified is not None and (
            not current_is_verified or final_monitor_error is not None
            or (native_returned_k is not None and int(native_returned_k) != verified["iteration"])))
        if verified is not None:
            verified.update(returned_final_endpoint=True)
            write_json(out/"trajectory.json", rows)
        metrics = {key: verified[key] for key in METRICS} if verified is not None else {}
        if is_dense:
            unchanged = hashlib.sha256(memoryview(b).cast("B")).hexdigest() == input_hash
            assert "torch" not in sys.modules
        else:
            unchanged = hashlib.sha256(b"".join(g.numpy().tobytes() for g in b.cores)).hexdigest() == input_hash
        summary.update(method=method, n=cfg["n"], d=cfg["d"], N=cfg["N"], config=config,
            algorithm_seconds=elapsed, metrics=metrics, target=cfg["target"],
            target_met=bool(verified is not None and verified["target_met"]),
            returned_solution=verified is not None, observer_seconds=observer_seconds,
            returned_checkpoint_fallback=bool(summary.get("returned_checkpoint_fallback") or checkpoint_fallback),
            native_returned_correction_dimension=native_returned_k,
            native_returned_iteration=native_returned_iteration,
            returned_correction_dimension=verified["iteration"] if verified is not None else None,
            returned_iteration=verified.get("returned_iteration", verified["iteration"]) if verified is not None else None,
            returned_solution_verified_seconds=verified["wall_seconds"] if verified is not None else None,
            final_monitor_error=final_monitor_error,
            monitor_memory_estimator="Index-aware exact core dimensions, QR scratch and margin",
            representation_setup_seconds=setup_seconds, input_problem_sha256=metadata["input_sha256"],
            input_problem_unchanged=unchanged, reference_used_for_stopping=False,
            reference_used_for_benchmark_stopping=False, reference_used_for_directions=False,
            torch_loaded="torch" in sys.modules,
            first_target_checkpoint=next((r["iteration"] for r in rows if r["target_met"]), None),
            first_target_seconds=next((r["wall_seconds"] for r in rows if r["target_met"]), None),
            solution_path=verified["solution_path"] if verified is not None else None)
        write_json(out/"summary.json", [summary])
        write_json(out/(method+".json"), dict(summary=summary, history=history))
        write_json(out/"completed.json", dict(completed=True, target_met=summary["target_met"], input_problem_unchanged=unchanged))
        print(json.dumps(safe(dict(event="finished", **summary)), ensure_ascii=False), flush=True)
        if not unchanged:
            raise RuntimeError("Solver mutated the shared input")


def collect_results(config, runroot, cancelled=False):
    """Collect only measured coordinates; interrupted workers remain explicit."""
    cfg = validate_config(config)
    root = Path(runroot).resolve()
    summaries, rows = [], []
    all_finished = True
    identities = set()
    for method in cfg["methods"]:
        out = root/method
        points = read_json(out/"trajectory.json") if (out/"trajectory.json").is_file() else []
        previous = None
        for point in points:
            if point.get("method") != method:
                raise ValueError("Method label differs from source worker")
            k, elapsed, eta = point["iteration"], point["wall_seconds"], point[METRICS[0]]
            if not isinstance(k, int) or k < 0 or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("Invalid measured coordinates")
            if not isinstance(eta, (int, float)) or not math.isfinite(eta) or eta < 0:
                raise ValueError("Invalid actual backward error")
            if previous and (k < previous[0] or elapsed < previous[1]):
                raise ValueError("A continuous worker's iteration and time must be nondecreasing")
            if point.get("correction_dimension") is not None and point["correction_dimension"] != k:
                raise ValueError("Iteration must be the returned correction dimension")
            if bool(point["target_met"]) != (eta <= cfg["target"]):
                raise ValueError("Target flag disagrees with measured backward error")
            previous = (k, elapsed)
        rows.extend(points)
        if (out/"summary.json").is_file() and (out/"completed.json").is_file():
            summary = read_json(out/"summary.json")[0]
            worker_completed = read_json(out/"completed.json")
            if summary.get("input_problem_unchanged") is False or worker_completed.get("input_problem_unchanged") is False:
                raise ValueError("A worker modified its input; the comparison is invalid")
            if worker_completed.get("sources_unchanged") is False:
                raise ValueError("A worker's numerical source changed; the comparison is invalid")
            if summary["method"] != method:
                raise ValueError("Summary method mismatch")
            eta = summary.get("metrics", {}).get(METRICS[0])
            accepted = isinstance(eta, (int, float)) and math.isfinite(eta) and 0 <= eta <= cfg["target"]
            if bool(summary["target_met"]) != accepted:
                raise ValueError("Summary acceptance disagrees with actual backward error")
            if summary.get("input_problem_sha256"):
                identities.add(summary["input_problem_sha256"])
        else:
            all_finished = False
            summary = dict(method=method, status="cancelled" if cancelled else "worker_incomplete",
                target_met=False, returned_solution=False, metrics={}, algorithm_seconds=None,
                last_saved_checkpoint=points[-1] if points else None)
        summaries.append(summary)
    if len(identities) > 1:
        raise ValueError("The workers did not use the same manufactured input")
    manifest = read_json(root/"manifest.json")
    source_root = Path(manifest["source_root"])
    sources_unchanged = all((source_root/name).is_file() and file_sha(source_root/name)==expected
                            for name, expected in manifest.get("source_sha256", {}).items())
    if not sources_unchanged:
        raise ValueError("Embedded numerical sources changed during the run; comparison rejected")
    completion = dict(completed=all_finished and not cancelled, cancelled=bool(cancelled),
        records=len(summaries), trajectory_points=len(rows), sources_unchanged=sources_unchanged,
        all_methods_achieved=all(s["target_met"] for s in summaries), input_identity_count=len(identities))
    write_json(root/"summary.json", summaries)
    write_json(root/"trajectory.json", rows)
    write_json(root/"completed.json", completion)
    return dict(summary=summaries, trajectory=rows, completed=completion, manifest=manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["stage", "worker"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--method", choices=list(METHOD_LABELS))
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    sys.path.insert(0, str(args.source_root.resolve()))
    config = validate_config(read_json(args.config))
    if args.action == "stage":
        stage_input(config, args.run_root.resolve())
    else:
        if args.method is None or args.method not in config["methods"]:
            parser.error("Select an enabled worker method")
        run_worker(config, args.run_root.resolve(), args.method)


if __name__ == "__main__":
    main()
