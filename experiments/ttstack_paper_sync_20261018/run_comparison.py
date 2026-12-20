"""Paired 2x2 OTTS / fused contraction comparison; unchanged KRP rounding."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import gc
import hashlib
import json
import random
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/sketch_comparison_20261018"))
sys.path.insert(0, str(ROOT / "experiments/sketch_scaling_20261018"))
from problem_solver import setup_problem, solve, diagnose
from bounded_sketches import make_bounded_sketch
import numpy as np
import torch
from threadpoolctl import threadpool_limits, threadpool_info

OUT = ROOT / "output/experiments/ttstack_paper_sync_20261018"
ARMS = {
    "gaussian_assembled": ("ttstack_r8", "assembled"),
    "orthogonal_assembled": ("otts_r8", "assembled"),
    "gaussian_fused": ("ttstack_r8", "fused"),
    "orthogonal_fused": ("otts_r8", "fused"),
}
CASES = [dict(name="N10x4", n=10, d=4, seed=102, family="neumann"),
         dict(name="N12x5", n=12, d=5, seed=105, family="neumann"),
         dict(name="N16x5", n=16, d=5, seed=106, family="neumann")]
SETTINGS = dict(maxit=160, tol=1e-9, round_eps=1e-11, window=4,
                seed=20261018, rounding="randomized", max_seconds=180.0,
                max_basis_bytes=512 * 1024**2)
ROWS, WORKSPACE = 384, 256 * 1024**2


def append(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def run_one(out, case, seed, arm, stage="solver", settings=None):
    method, contraction = ARMS[arm]
    settings = SETTINGS if settings is None else settings
    problem = setup_problem(case["n"], case["d"], case["seed"], case["family"])
    row = dict(key=f"{case['name']}_{seed}_{arm}", case=case["name"], case_config=case,
               seed=seed, arm=arm, method=method, image_contraction=contraction,
               settings=settings, N=int(np.prod(problem["shape"])),
               started=time.strftime("%Y-%m-%d %H:%M:%S"))
    gc.collect()
    start = time.perf_counter()
    try:
        sketch = make_bounded_sketch(method, problem["shape"], ROWS, seed,
                                     max_workspace_bytes=WORKSPACE)
        setup_seconds = time.perf_counter() - start
        # Same warm-up scope for all arms; excludes initialization, which is timed.
        sketch.apply(problem["b"])
        if contraction == "fused":
            from fused_sketch import apply_operator_chain
            apply_operator_chain(sketch, problem["operator_cores"], problem["b"], problem["index"] + 1)
        result = solve(problem, sketch, image_contraction=contraction, **settings)
        row.update(status="completed", setup_seconds=setup_seconds,
                   total_seconds=setup_seconds + result["summary"]["total_seconds"],
                   summary=result["summary"], history=result["history"],
                   sketch_metadata=sketch.metadata)
        # Evaluation only, never a solver convergence test or an acceptance retry.
        row["diagnostics"] = diagnose(problem, result["solution"])
        z = row["diagnostics"]
        row["accuracy_met"] = bool(z["transformed_rel_residual"] <= 1e-5
                                   and z["drazin_forward_error"] <= 1e-3)
        del result, sketch
    except Exception as exc:
        row.update(status="error", error=repr(exc), traceback=traceback.format_exc(),
                   failed_wall_seconds=time.perf_counter() - start, accuracy_met=False)
    append(out / f"{stage}.jsonl", row)
    summary = row.get("summary", {})
    print(f"{stage} {row['key']}: {row['status']}/{summary.get('status')} "
          f"k={summary.get('iterations')} t={row.get('total_seconds',row.get('failed_wall_seconds',0)):.3f}s "
          f"accuracy={row['accuracy_met']}", flush=True)
    gc.collect()
    return row


def protocol(out):
    p = dict(cases=CASES, arms=ARMS, rows=ROWS, block_rank=8, blocks=48,
             settings=SETTINGS, workspace_bytes=WORKSPACE,
             seeds={"N10x4": [107, 131, 163], "N12x5": [107, 131, 163], "N16x5": [107]},
             case_arms={"N10x4": list(ARMS), "N12x5": list(ARMS),
                        "N16x5": ["gaussian_assembled", "orthogonal_fused"]},
             dtype="float64", device="CPU", torch_threads=1, blas=threadpool_info(),
             design="2x2 three paired seeds at small/medium sizes; one exploratory baseline-vs-both pair at largest prior size",
             timing="sketch setup + complete solver incl final reconstruction; excludes problem generation, warmup, post-run diagnostics",
             stopping="only sketched LS residual; no physical residual checks in solver",
             inner_rounding="original KRP adaptive 8/8/16, safety .5; unchanged independent RNG",
             orthogonalization="original true-TT-inner-product window MGS, window4",
             quality="post-run transformed residual<=1e-5 and known Drazin forward error<=1e-3, same as previous benchmark",
             source="TTSTAK.pdf Definition3.4 p5 and Fig4/section5.2.2 p16; generalized exact chain contraction for A^(a+1)")
    sources = [Path(__file__), Path(__file__).with_name("fused_sketch.py"),
               ROOT / "experiments/sketch_comparison_20261018/problem_solver.py",
               ROOT / "experiments/sketch_comparison_20261018/sketches.py",
               ROOT / "experiments/sketch_scaling_20261018/bounded_sketches.py",
               ROOT / "experiments/rounding_comparison_20261016/random_round.py"]
    p["source_hashes"] = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
    dest = out / "protocol.json"
    if dest.exists():
        previous = json.loads(dest.read_text(encoding="utf-8"))
        for key in ("cases", "settings", "rows", "seeds", "case_arms", "source_hashes"):
            if previous[key] != p[key]:
                raise ValueError(f"Protocol changed: {key}; use a fresh output directory")
        return previous
    dest.write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def formal(out, selected):
    p = protocol(out)
    raw = out / "solver.jsonl"
    done = {json.loads(line)["key"] for line in raw.read_text(encoding="utf-8").splitlines()} if raw.exists() else set()
    jobs = [(c, s) for c in CASES if not selected or c["name"] in selected for s in p["seeds"][c["name"]]]
    random.Random(2026101803).shuffle(jobs)
    for case, seed in jobs:
        arms = p["case_arms"][case["name"]].copy()
        random.Random(case["seed"] + seed).shuffle(arms)
        for arm in arms:
            if f"{case['name']}_{seed}_{arm}" not in done:
                run_one(out, case, seed, arm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "formal"])
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if args.stage == "pilot":
            c = dict(name="pilot", n=5, d=4, seed=102, family="neumann")
            for arm in ARMS:
                run_one(args.out, c, 11, arm, "pilot", dict(SETTINGS, maxit=30))
        else:
            formal(args.out, args.cases)


if __name__ == "__main__":
    main()
