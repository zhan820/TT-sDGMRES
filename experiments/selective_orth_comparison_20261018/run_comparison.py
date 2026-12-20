"""Paired CPU benchmark of original ell=1 and budgeted selective TT MGS."""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import gc
import hashlib
import json
import platform
import random
import shutil
import sys
import time
import traceback
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
for directory in ("sketch_comparison_20261018", "sketch_scaling_20261018", "ttstack_paper_sync_20261018"):
    sys.path.insert(0, str(ROOT / "experiments" / directory))
import problem_solver as solver
from bounded_sketches import make_bounded_sketch
from orthogonalization import Orthogonalizer
import numpy as np
import torch
from threadpoolctl import threadpool_info, threadpool_limits

OUT = ROOT / "output/experiments/selective_orth_comparison_20261018"
CASES = [dict(name="N10x4", n=10, d=4, seed=102, family="neumann"),
         dict(name="N12x5", n=12, d=5, seed=105, family="neumann"),
         dict(name="J10x4", n=10, d=4, seed=109, family="jordan_neumann")]
PAIRS = [(107, 20261018), (131, 20261019), (163, 20261020)]
SETTINGS = dict(maxit=160, tol=1e-9, round_eps=1e-11, window=1,
                rounding="randomized", max_seconds=240.0,
                max_basis_bytes=512 * 1024**2, image_contraction="fused")


def write_record(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def run_one(out, case, seeds, mode, stage="solver", settings=None):
    settings = SETTINGS if settings is None else settings
    sketch_seed, round_seed = seeds
    key = f"{case['name']}_{sketch_seed}_{round_seed}_{mode}"
    row = dict(key=key, case=case, sketch_seed=sketch_seed, round_seed=round_seed,
               mode=mode, settings=settings, threshold=0.1)
    started = time.perf_counter()
    try:
        problem = solver.setup_problem(case["n"], case["d"], case["seed"], case["family"])
        gc.collect()
        tick = time.perf_counter()
        sketch = make_bounded_sketch("otts_r8", problem["shape"], 384, sketch_seed,
                                     max_workspace_bytes=256 * 1024**2)
        setup = time.perf_counter() - tick
        orth = Orthogonalizer(solver, mode, threshold=0.1)
        with patch.object(solver, "_next_basis", orth):
            result = solver.solve(problem, sketch, seed=round_seed, **settings)
        summary = result["summary"]
        row.update(status="completed", summary=summary, history=result["history"],
                   setup_seconds=setup, total_seconds=setup + summary["total_seconds"],
                   orth_steps=orth.steps,
                   basis_generation_seconds=sum(s["seconds"] for s in orth.steps),
                   screening_seconds=sum(s.get("screen_seconds", 0.0) for s in orth.steps),
                   correction_count=sum(s["corrections"] for s in orth.steps),
                   corrections_per_step=sum(s["corrections"] for s in orth.steps) / max(len(orth.steps), 1),
                   problem_metadata=problem["metadata"])
        # Diagnostics never feed back into the solver, timing, or threshold.
        row["diagnostics"] = solver.diagnose(problem, result["solution"])
        z = row["diagnostics"]
        row["accuracy_met"] = (z["transformed_rel_residual"] <= 1e-5
                               and z["drazin_forward_error"] <= 1e-3)
        if mode == "selective":
            assert all(step["corrections"] <= 4 for step in orth.steps)
            assert all(step["screen_dots"] == step["k"] - 1
                       for step in orth.steps if step["next_norm"] > 0)
        assert summary["physical_residual_checks_in_solver"] == 0
        assert summary["round_stats"]["sum_calls"] == row["correction_count"]
        assert summary["round_stats"]["single_calls"] == len(orth.steps)
        assert summary["round_stats"]["deterministic_rounding_fallbacks"] == 0
        row["invariants_passed"] = True
        # Save small diagnostic summaries; do not keep basis TT tensors in JSON.
        row["older_correction_steps"] = sum(bool(s["old_corrected"]) for s in orth.steps)
        row["repair_steps"] = sum(s["repair_index"] is not None for s in orth.steps)
    except Exception as exc:
        row.update(status="error", error=repr(exc), traceback=traceback.format_exc(),
                   wall_to_error=time.perf_counter() - started)
    write_record(out / f"{stage}.jsonl", row)
    s = row.get("summary", {})
    print(f"{key}: {row['status']}/{s.get('status')} k={s.get('iterations')} "
          f"time={row.get('total_seconds',0):.3f} orth={row.get('basis_generation_seconds',0):.3f} "
          f"corr/step={row.get('corrections_per_step',0):.2f} "
          f"forward={row.get('diagnostics',{}).get('drazin_forward_error')}", flush=True)
    gc.collect()
    return row


def protocol(out):
    sources = [Path(__file__), Path(__file__).with_name("orthogonalization.py"),
               ROOT / "experiments/sketch_comparison_20261018/problem_solver.py",
               ROOT / "experiments/sketch_scaling_20261018/bounded_sketches.py",
               ROOT / "experiments/sketch_comparison_20261018/sketches.py",
               ROOT / "experiments/ttstack_paper_sync_20261018/fused_sketch.py",
               ROOT / "experiments/rounding_comparison_20261016/random_round.py",
               Path(solver.core.__file__)]
    p = dict(cases=CASES, seed_pairs=PAIRS, settings=SETTINGS, threshold=0.1,
             sketch="orthogonal TTStack R=8, P=48, s=384; unrounded fused S A^(a+1) v",
             inner_round="unchanged adaptive KRP, initial=8 increment=8 validation=16 safety=0.5",
             selective="latest1 + top2 old exact TT correlations >0.1 + atmost1 selected repair",
             timing="setup + entire solver + final reconstruction; excludes problem generation, warmup, diagnostics",
             orth_timing="entire next_basis call incl initial Av rounding, screening, corrections, norm, normalization",
             prefix="first20 LS steps: excludes final reconstruction and includes19 next_basis calls",
             randomness="same initial sketch and round seeds per pair; extra rounding consumes additional draws, so later streams diverge",
             scheduling="sequential runs, shuffled pairs and arm order; three paired seeds per case",
             stopping="only direct sketch LS residual; no physical residual test in solver",
             diagnostics="post-run transformed residual and known Drazin forward error only",
             hardware=dict(platform=platform.platform(), processor=platform.processor(), cpu_count=os.cpu_count(),
                           torch=torch.__version__, numpy=np.__version__, python=sys.version,
                           torch_threads=torch.get_num_threads(), blas=threadpool_info()),
             source_hashes={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources})
    dest = out / "protocol.json"
    if dest.exists():
        previous = json.loads(dest.read_text(encoding="utf-8"))
        for key in ("cases", "seed_pairs", "settings", "threshold", "source_hashes"):
            if previous[key] != p[key]:
                raise RuntimeError(f"Protocol mismatch {key}; choose a fresh output path")
    else:
        dest.write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")
        archive = out / "executed_sources"
        archive.mkdir(exist_ok=True)
        for f in sources:
            shutil.copy2(f, archive / f.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "formal"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cases", nargs="*")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        # Equal process-level warmup, excluded from every recorded run.
        warm = solver.setup_problem(4, 3, 102)
        for mode in ("ell1", "selective"):
            sketch = make_bounded_sketch("otts_r8", warm["shape"], 384, 107)
            with patch.object(solver, "_next_basis", Orthogonalizer(solver, mode)):
                solver.solve(warm, sketch, maxit=4, tol=1e-20, round_eps=1e-11,
                             window=1, seed=20261018, image_contraction="fused")
        if args.stage == "pilot":
            case = dict(name="pilot", n=6, d=4, seed=102, family="neumann")
            for mode in ("ell1", "selective"):
                run_one(args.out, case, PAIRS[0], mode, "pilot", dict(SETTINGS, maxit=30))
        else:
            protocol(args.out)
            path = args.out / "solver.jsonl"
            done = {json.loads(line)["key"] for line in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
            jobs = [(case, seeds) for case in CASES if not args.cases or case["name"] in args.cases for seeds in PAIRS]
            random.Random(2026101807).shuffle(jobs)
            for case, seeds in jobs:
                modes = ["ell1", "selective"]
                random.Random(case["seed"] + seeds[0]).shuffle(modes)
                for mode in modes:
                    key = f"{case['name']}_{seeds[0]}_{seeds[1]}_{mode}"
                    if key not in done:
                        run_one(args.out, case, seeds, mode)


if __name__ == "__main__":
    main()
