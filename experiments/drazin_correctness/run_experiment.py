"""Experiment 1: Drazin-solution correctness; float64, NVIDIA T4 by default.

This is a correctness experiment, not a timing comparison at large scale.
The CPU entry point is deliberately limited to the smoke configuration.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
from pathlib import Path
import sys
import time
import traceback
import zipfile

import torch

HERE = Path(__file__).resolve().parent
METHODS = ("dgmres", "tt_dgmres", "tt_sdgmres")
SOURCE_NAMES = ("tt_ops.py", "solvers.py", "problems.py", "run_experiment.py", "plot_results.py")
PROFILES = {"small": ((4, 4, 4), (4, 4, 4, 4)), "larger": ((4, 4, 4, 4, 4),)}


def jsonable(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def source_hashes():
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in SOURCE_NAMES}


def environment(device="cuda", require_t4=True):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    meta = {"python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__, "cuda_version": torch.version.cuda,
            "dtype": "float64", "requested_device": device,
            "cpu_threads": torch.get_num_threads()}
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select the T4 GPU runtime in Colab; no CPU fallback is used.")
        name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        meta.update(gpu_name=name, gpu_memory_bytes=props.total_memory,
                    gpu_capability=list(torch.cuda.get_device_capability(0)))
        if require_t4 and "T4" not in name.upper().split():
            raise RuntimeError(f"This experiment requests an NVIDIA T4; actual GPU is {name!r}. Stopped without switching devices.")
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        meta["gpu_name"] = None
    return meta


def configurations(smoke=False, sketched_seeds=(0, 1, 2), profile="larger"):
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; choose one of {tuple(PROFILES)}.")
    sizes = ((4, 4, 4),) if smoke else PROFILES[profile]
    indices = (1,) if smoke else (1, 2, 3, 4)
    amplitudes = (1.0,) if smoke else (0.0, 0.1, 1.0, 10.0)
    for dims, index, amplitude in itertools.product(sizes, indices, amplitudes):
        for method in METHODS:
            seeds = sketched_seeds if method == "tt_sdgmres" else (0,)
            if smoke:
                seeds = (0,)
            for seed in seeds:
                yield {"dims": list(dims), "index": index, "zero_amplitude": amplitude,
                       "problem_seed": 1729, "method": method, "seed": seed}


def solver_config(case):
    n = math.prod(case["dims"])
    return {"m": 20, "window": 2, "eps_basis": 1e-12, "eps_solution": 1e-12,
            "tol": 1e-8, "max_cycles": 10, "sketch_rows": 32 if n <= 64 else 64,
            "sketch_rank": 4 if n <= 64 else 8, "seed": case["seed"]}


def run_key(case):
    raw = json.dumps(case, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def transformed_residual(A, b, x, index):
    numerator, denominator = b - A @ x, b
    for _ in range(index):
        numerator, denominator = A @ numerator, A @ denominator
    den = float(torch.linalg.vector_norm(denominator))
    return float(torch.linalg.vector_norm(numerator)) / den if den else float("nan")


def write_csv(path, rows):
    if not rows:
        return
    columns = ["run_key", "N", "dims", "index", "zero_amplitude", "method", "seed",
               "status", "solver_converged", "residual_success", "solution_success",
               "true_relative_residual", "relative_solution_error", "relative_null_pollution",
               "iterations", "cycles", "wall_seconds", "peak_cuda_allocated_bytes",
               "max_tt_rank", "peak_basis_bytes", "projection_count", "round_calls",
               "matvec_calls", "sketch_rows", "sketch_rank", "input_tt_relative_error",
               "operator_mpo_relative_error", "exception"]
    temp = Path(path).with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def snapshot_sources(output):
    target = Path(output) / "source"
    target.mkdir(exist_ok=True)
    for name in (*SOURCE_NAMES, "README.md"):
        data = (HERE / name).read_bytes()
        saved = target / name
        if saved.exists() and saved.read_bytes() != data:
            raise RuntimeError(f"Existing archived source differs: {saved}. No source was overwritten.")
        if not saved.exists():
            saved.write_bytes(data)


def archive_results(output):
    output = Path(output)
    archive = output.parent / (output.name + ".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in sorted(output.rglob("*")):
            if file.is_file() and not file.name.endswith(".tmp"):
                zf.write(file, file.relative_to(output.parent))
    return archive


def make_summary(output, rows):
    import statistics
    records = []
    for method in METHODS:
        for index in (1, 2, 3, 4):
            subset = [r for r in rows if r["method"] == method and r["index"] == index]
            good = [r for r in subset if r["status"] == "completed"]
            if not subset:
                continue
            records.append({"method": method, "index": index, "runs": len(subset),
                            "completed": len(good),
                            "residual_successes": sum(r.get("residual_success", False) for r in good),
                            "solution_successes": sum(r.get("solution_success", False) for r in good),
                            "max_relative_solution_error": max((r["relative_solution_error"] for r in good), default=None),
                            "max_true_relative_residual": max((r["true_relative_residual"] for r in good), default=None),
                            "median_wall_seconds": statistics.median([r["wall_seconds"] for r in good]) if good else None})
    write_json(Path(output) / "summary.json", records)
    if not any(r["status"] == "completed" for r in rows):
        return
    from plot_results import draw
    draw(Path(output))


def run(output=None, device="cuda", smoke=False, sketched_seeds=(0, 1, 2), profile="larger"):
    from problems import make_problem, oracle_diagnostics
    from solvers import solve
    from tt_ops import dense_to_tt, dense_to_mpo, to_dense, mpo_to_dense

    if not smoke and not device.startswith("cuda"):
        raise RuntimeError("Formal experiment requires the requested T4 GPU. CPU execution is limited to --smoke.")
    env = environment(device, require_t4=device.startswith("cuda"))
    default_output = ("results_gpu_smoke_n1024" if profile == "larger" else "results_smoke") if smoke else ("results_t4_n1024" if profile == "larger" else "results_t4")
    output = Path(output or HERE / default_output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "histories").mkdir(exist_ok=True)
    (output / "solutions").mkdir(exist_ok=True)
    cases = list(configurations(smoke, tuple(sketched_seeds), profile))
    manifest = {"experiment": "Drazin solution correctness", "smoke": smoke, "profile": profile,
                "cases": cases, "solver_configs": {run_key(c): solver_config(c) for c in cases},
                "sources": source_hashes(), "input_conversion_tolerance": 1e-14,
                "solution_success_threshold": 1e-6,
                "rounding": "deterministic QR-SVD TT-round for both TT methods",
                "residual_definition": "norm(A^a (b-Ax)) / norm(A^a b)",
                "null_pollution_definition": "norm(P_zero x) / norm(x_reference)",
                "timing_scope": "solve call including its diagnostics; input/MPO preparation excluded",
                "note": "Small correctness cases; timings are not large-scale performance evidence."}
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old != manifest:
            raise RuntimeError("Existing result manifest differs from this source/configuration. No results were overwritten.")
    else:
        write_json(manifest_path, manifest)
    snapshot_sources(output)
    write_json(output / "environment.json", env)
    log = output / "results.jsonl"
    rows = []
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    seen = {r["run_key"] for r in rows}
    print(json.dumps({"event": "start", "planned_runs": len(cases), "already_recorded": len(seen),
                      "gpu": env["gpu_name"], "output": str(output)}, ensure_ascii=False), flush=True)
    cache = {}
    for number, case in enumerate(cases, 1):
        key = run_key(case)
        if key in seen:
            continue
        cfg = solver_config(case)
        row = dict(case, run_key=key, N=math.prod(case["dims"]), status="error")
        row["dims"] = "x".join(map(str, case["dims"]))
        try:
            problem = make_problem(dims=tuple(case["dims"]), index=case["index"],
                                   zero_amplitude=case["zero_amplitude"], seed=case["problem_seed"], device=device)
            A, b, xref = (problem[name].to(device=device, dtype=torch.float64)
                          for name in ("A_dense", "b_dense", "x_reference"))
            cache_key = (tuple(case["dims"]), case["index"])
            if cache_key not in cache:
                mpo = dense_to_mpo(A, tuple(case["dims"]), eps=1e-14)
                mpo_error = float(torch.linalg.vector_norm(mpo_to_dense(mpo) - A) / torch.linalg.vector_norm(A))
                if mpo_error > 1e-12:
                    raise RuntimeError(f"MPO input conversion error {mpo_error:.3e} exceeds 1e-12.")
                cache[cache_key] = (mpo, mpo_error)
            mpo, mpo_error = cache[cache_key]
            btt = dense_to_tt(b, tuple(case["dims"]), eps=1e-14)
            b_error = float(torch.linalg.vector_norm(to_dense(btt).reshape(-1) - b) / torch.linalg.vector_norm(b))
            row["input_tt_relative_error"] = b_error
            row["operator_mpo_relative_error"] = mpo_error
            if b_error > 1e-12:
                raise RuntimeError(f"TT right-hand-side conversion error {b_error:.3e} exceeds 1e-12.")
            write_json(output / "histories" / (key + "_problem.json"),
                       {"metadata": problem.get("metadata", {}), "oracle_checks": oracle_diagnostics(problem)})
            if device.startswith("cuda"):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = solve(case["method"], A, mpo, b, btt, case["index"], cfg)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            x = result["solution_dense"].reshape(-1)
            import numpy as np
            np.save(output / "solutions" / (key + ".npy"), x.detach().cpu().numpy(), allow_pickle=False)
            relative = float(torch.linalg.vector_norm(x - xref) / torch.linalg.vector_norm(xref))
            residual = transformed_residual(A, b, x, case["index"])
            pollution = float(torch.linalg.vector_norm(problem["zero_projector"] @ x) / torch.linalg.vector_norm(xref))
            metrics = result.get("metrics", {})
            row.update({"status": "completed", "solver_converged": bool(result["converged"]),
                        "residual_success": bool(math.isfinite(residual) and residual <= cfg["tol"]),
                        "solution_success": bool(math.isfinite(relative) and relative <= 1e-6),
                        "true_relative_residual": residual, "relative_solution_error": relative,
                        "relative_null_pollution": pollution, "iterations": result["iterations"],
                        "cycles": result["cycles"], "wall_seconds": elapsed,
                        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device.startswith("cuda") else None})
            for name in ("max_tt_rank", "peak_basis_bytes", "projection_count", "round_calls", "matvec_calls",
                         "sketch_rows", "sketch_rank"):
                row[name] = metrics.get(name)
            write_json(output / "histories" / (key + ".json"),
                       {"case": case, "config": cfg, "history": result.get("history", []),
                        "model_history": result.get("model_history", []), "metrics": metrics})
        except Exception as exc:
            row["exception"] = f"{type(exc).__name__}: {exc}"
            (output / "histories" / (key + "_traceback.txt")).write_text(traceback.format_exc(), encoding="utf-8")
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(jsonable(row), ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        rows.append(row)
        seen.add(key)
        write_csv(output / "results.csv", rows)
        print(json.dumps({"event": "result", "progress": f"{number}/{len(cases)}", **row}, ensure_ascii=False), flush=True)
    write_csv(output / "results.csv", rows)
    make_summary(output, rows)
    archive = archive_results(output)
    print(json.dumps({"event": "finished", "runs": len(rows), "completed": sum(r["status"] == "completed" for r in rows),
                      "residual_successes": sum(r.get("residual_success", False) for r in rows),
                      "solution_successes": sum(r.get("solution_success", False) for r in rows),
                      "archive": str(archive)}, ensure_ascii=False), flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="larger")
    args = parser.parse_args()
    run(args.output, args.device, args.smoke, tuple(map(int, args.seeds.split(","))), args.profile)
