"""Paired experiments for triggered stabilization starting from ell=1.

All physical residual/error and dense-basis diagnostics run after timed solves.
"""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import gc
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in ("pure_rr_convergence_20261019", "sketch_scaling_20261018"):
    sys.path.insert(0, str(ROOT / "experiments" / folder))
import solver as original_solver  # runtime/MKL configuration before NumPy.
import stability_solver
from problems import setup_problem
from bounded_sketches import make_bounded_sketch
import numpy as np
import scipy.linalg as la
import torch
from threadpoolctl import threadpool_limits

OUT = ROOT / "output/experiments/preventive_stability_20261021"
CASES = [dict(name="N8x4", n=8, d=4, seed=103, family="neumann"),
         dict(name="J2_10x4", n=10, d=4, seed=109, family="jordan_neumann"),
         dict(name="J3_8x4", n=8, d=4, seed=113, family="jordan3_neumann")]
SEEDS = [(107, 20261018), (131, 20261019), (163, 20261020),
         (187, 20261021), (211, 20261022), (241, 20261023),
         (271, 20261024), (307, 20261025), (347, 20261026)]


def finite(value):
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    if isinstance(value, np.ndarray):
        return finite(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def dense(vector):
    z = vector.cores[0][0]
    for core in vector.cores[1:]:
        z = torch.tensordot(z, core, dims=([-1], [0]))
    return z[..., 0].reshape(-1).detach().cpu().numpy()


def basis_diagnostics(basis, every=5):
    """Householder QR of actual normalized TT columns, then prefix SVDs.

    Avoid Gram matrices, which would square the condition number. Values near
    inverse machine precision are diagnostic estimates, not certified digits.
    """
    if not basis:
        return []
    matrix = np.column_stack([dense(v) for v in basis])
    column_norms = np.linalg.norm(matrix, axis=0)
    normalized = matrix / column_norms
    r = la.qr(normalized, mode="r", check_finite=False)[0][:len(basis)]
    points = sorted(set([1, len(basis)] + list(range(every, len(basis)+1, every))))
    results = []
    for k in points:
        singular = la.svdvals(r[:k, :k], check_finite=False)
        condition = singular[0] / singular[-1] if singular[-1] > 0 else float("inf")
        results.append(dict(k=k, condition_2=float(condition),
                            sigma_max=float(singular[0]), sigma_min=float(singular[-1]),
                            min_column_norm=float(column_norms[:k].min()),
                            max_column_norm=float(column_norms[:k].max()),
                            near_precision_floor=bool(condition > 1e14)))
    return results


def clean_cycles(result):
    """Remove in-memory tensors only after measuring each stored cycle."""
    cleaned = []
    for cycle in result.get("cycles", []):
        basis = cycle.get("basis", [])
        item = {k: v for k, v in cycle.items()
                if k not in ("basis", "base_solution", "solution", "B", "basis_sketch")}
        item["physical_basis_history"] = basis_diagnostics(basis)
        cleaned.append(item)
    return cleaned


def record_run(case, seeds, method, config, output):
    p = setup_problem(case["n"], case["d"], case["seed"], case["family"])
    gc.collect()
    started = time.perf_counter()
    outer = make_bounded_sketch("otts_r8", p["shape"], config["rows"], seeds[0],
                                max_workspace_bytes=256*1024**2)
    outer_setup = time.perf_counter() - started
    auxiliary, auxiliary_setup = None, 0.0
    if method != "ell1":
        started = time.perf_counter()
        auxiliary = make_bounded_sketch("otts_r8", p["shape"], config["auxiliary_rows"],
                                        seeds[0]+7000003, max_workspace_bytes=256*1024**2)
        auxiliary_setup = time.perf_counter()-started
    result = stability_solver.solve(p, outer, seed=seeds[1], method=method,
                                    auxiliary_sketch=auxiliary, **config["solver"])
    data = dict(case=case, problem=p["metadata"], method=method,
                sketch_seed=seeds[0], round_seed=seeds[1],
                auxiliary_seed=None if auxiliary is None else seeds[0]+7000003,
                outer_setup_seconds=outer_setup, auxiliary_setup_seconds=auxiliary_setup,
                summary=result["summary"], history=result["history"],
                events=result.get("events", []), cycles=clean_cycles(result), reconstructions=[])
    for reconstruction in result["reconstructions"]:
        item = {k: v for k, v in reconstruction.items() if k != "solution"}
        x = reconstruction.get("solution")
        if x is not None:
            item["diagnostics"] = original_solver.common.diagnose(p, x)
        data["reconstructions"].append(item)
    s = data["summary"]
    rec = data["reconstructions"][0]
    data["total_seconds"] = (outer_setup+auxiliary_setup+s["iteration_seconds"]
                             +rec["reconstruction_seconds"])
    conditions = [h["condition_2"] for c in data["cycles"] for h in c["physical_basis_history"]]
    data["max_physical_basis_condition"] = max(conditions) if conditions else None
    last = data["cycles"][-1]["physical_basis_history"] if data["cycles"] else []
    data["final_cycle_physical_basis_condition"] = last[-1]["condition_2"] if last else None
    assert s["physical_residual_checks_in_solver"] == 0
    assert s["local_round_stats"].get("deterministic_rounding_fallbacks", 0) == 0
    data["invariants_passed"] = True
    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(finite(data), ensure_ascii=False, allow_nan=False)+"\n")
    diag = rec.get("diagnostics", {})
    print(f"{case['name']} seed={seeds[0]} {method}: k={s['iterations']} "
          f"{s['iteration_status']} rec={rec['reconstruction_status']} "
          f"time={data['total_seconds']:.3f}s "
          f"cond={data['final_cycle_physical_basis_condition']:.3g} "
          f"actual={diag.get('transformed_rel_residual')}", flush=True)
    gc.collect()


def summarize(output):
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    rows = []
    for data in records:
        s, rec = data["summary"], data["reconstructions"][0]
        diag = rec.get("diagnostics", {})
        events = data["events"]
        rows.append(dict(case=data["case"]["name"], seed=data["sketch_seed"],
                         method=data["method"], iterations=s["iterations"],
                         status=s["iteration_status"], reconstruction=rec["reconstruction_status"],
                         seconds=data["total_seconds"],
                         sketch_residual=s["sketched_relative_residual"],
                         actual_residual=diag.get("transformed_rel_residual"),
                         forward_error=diag.get("drazin_forward_error"),
                         null_leakage=diag.get("nullleak"),
                         final_condition=data["final_cycle_physical_basis_condition"],
                         peak_condition=data["max_physical_basis_condition"],
                         restarts=s.get("completed_restarts", 0),
                         white_activations=s.get("whitening_activations", 0),
                         rescue=s.get("selective_rescue_activated", False),
                         peak_rank=s["peak_basis_rank"]))
    if rows:
        with output.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="pilot")
    parser.add_argument("--methods", nargs="+", default=["ell1", "whiten", "restart", "whiten_restart", "rescue"])
    parser.add_argument("--seed-indices", nargs="+", type=int, default=[0])
    parser.add_argument("--cases", nargs="+", default=[c["name"] for c in CASES])
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--maxit", type=int, default=200)
    parser.add_argument("--white-threshold", type=float, default=1e4)
    parser.add_argument("--restart-threshold", type=float, default=1e8)
    parser.add_argument("--early-restart", action="store_true")
    parser.add_argument("--max-restarts", type=int, default=2)
    parser.add_argument("--white-wait", type=int, default=10)
    parser.add_argument("--guard-innovation", type=float, default=.1)
    parser.add_argument("--canonicalize-restart", action="store_true")
    parser.add_argument("--check-every", type=int, default=5)
    parser.add_argument("--select-threshold", type=float, default=100.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    config = dict(cases=[c for c in CASES if c["name"] in args.cases],
                  seeds=[SEEDS[i] for i in args.seed_indices], methods=args.methods,
                  rows=480, auxiliary_rows=480,
                  solver=dict(maxit=args.maxit, tol=1e-9, round_eps=1e-11,
                              check_every=args.check_every, white_threshold=args.white_threshold,
                              select_threshold=args.select_threshold,
                              restart_threshold=args.restart_threshold,
                              stagnation_window=10, stagnation_ratio=.9,
                              white_wait=args.white_wait, max_restarts=args.max_restarts, fallback_budget=4,
                              restart_requires_stagnation=not args.early_restart,
                              guard_innovation=args.guard_innovation, guard_budgets=(4,8),
                              restart_canonicalize=args.canonicalize_restart,
                              max_seconds=120.0, max_basis_bytes=512*1024**2),
                  stopping="direct sketched transformed residual only; fixed denominator across cycles",
                  diagnostics="post-run only; normalized physical TT basis QR/SVD, actual residual and forward error",
                  normalization="physical TT norm for every variant",
                  rounding="original adaptive randomized Khatri-Rao; no STTA or deterministic fallback",
                  thresholds="experimental choices; no claimed TTStack OSE certificate",
                  timing="outer/aux setup + solver + final reconstruction; excludes post-run diagnostics")
    sources = [Path(__file__), Path(stability_solver.__file__), Path(original_solver.__file__),
               ROOT/"experiments/sketch_select_orth_20261019/orthogonalization.py",
               ROOT/"experiments/pure_rr_convergence_20261019/problems.py",
               ROOT/"experiments/sketch_comparison_20261018/problem_solver.py",
               ROOT/"experiments/rounding_comparison_20261016/random_round.py",
               ROOT/"experiments/sketch_scaling_20261018/bounded_sketches.py",
               ROOT/"experiments/ttstack_paper_sync_20261018/fused_sketch.py"]
    config["source_hashes"] = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
    protocol = args.output_dir/(args.stage+"_protocol.json")
    if protocol.exists():
        assert json.loads(protocol.read_text(encoding="utf-8")) == json.loads(json.dumps(config))
    else:
        protocol.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        for src in sources:
            dest = args.output_dir/(args.stage+"_sources")/src.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dest)
    output = args.output_dir/(args.stage+".jsonl")
    done = {(r["case"]["name"], r["sketch_seed"], r["method"]) for r in
            map(json.loads, output.read_text(encoding="utf-8").splitlines())} if output.exists() else set()
    jobs = [(case, seeds, mode) for case in config["cases"] for seeds in config["seeds"] for mode in config["methods"]]
    random.Random(2026101925).shuffle(jobs)
    with threadpool_limits(limits=1):
        warm = setup_problem(4, 3, 102, "neumann")
        original_solver.solve(warm, make_bounded_sketch("otts_r8", warm["shape"], 32, 11),
                              seed=1, maxit=3, tol=1e-25, round_eps=1e-11)
        for case, seeds, mode in jobs:
            if (case["name"], seeds[0], mode) not in done:
                record_run(case, seeds, mode, config, output)
        summarize(output)


if __name__ == "__main__":
    main()
