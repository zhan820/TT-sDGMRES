"""Preregistered multi-case pure-RR convergence and reconstruction ablations."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/sketch_scaling_20261018"))
from solver import solve, common
from problems import setup_problem
from bounded_sketches import make_bounded_sketch
import torch
from threadpoolctl import threadpool_limits, threadpool_info

OUT = ROOT / "output/experiments/pure_rr_convergence_20261019"
CASES = [dict(name="N8x4", n=8, d=4, seed=103, family="neumann"),
         dict(name="N10x5", n=10, d=5, seed=110, family="neumann"),
         dict(name="N12x5", n=12, d=5, seed=105, family="neumann"),
         dict(name="J2_6x4", n=6, d=4, seed=111, family="jordan_neumann"),
         dict(name="J2_10x4", n=10, d=4, seed=109, family="jordan_neumann"),
         dict(name="J2_8x5", n=8, d=5, seed=112, family="jordan_neumann"),
         dict(name="J3_8x4", n=8, d=4, seed=113, family="jordan3_neumann")]
SEEDS = [(107, 20261018), (131, 20261019), (163, 20261020)]
REGIMES = {"standard": dict(tol=1e-6, round_eps=1e-8),
           "strict": dict(tol=1e-9, round_eps=1e-11)}


def append(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")


def run_one(case, seeds, regime, stage, basis_style="pure_rr", maxit=240, rows=480):
    settings = dict(REGIMES[regime], maxit=maxit, max_seconds=180.0, basis_style=basis_style,
                    final_modes=("whole", "sequential") if stage == "ablation" else ("whole",))
    key = f"{case['name']}_{regime}_{seeds[0]}_{seeds[1]}_{basis_style}"
    data = dict(key=key, case=case, sketch_seed=seeds[0], round_seed=seeds[1], regime=regime,
                settings=settings, rows=rows, orth_window=1, stta_calls=0)
    try:
        p = setup_problem(case["n"], case["d"], case["seed"], case["family"])
        data["problem_metadata"] = p["metadata"]
        gc.collect()
        tick = time.perf_counter()
        sketch = make_bounded_sketch("otts_r8", p["shape"], rows, seeds[0],
                                     max_workspace_bytes=256*1024**2)
        data["setup_seconds"] = time.perf_counter()-tick
        result = solve(p, sketch, seed=seeds[1], **settings)
        data.update(status="recorded", summary=result["summary"], history=result["history"], reconstructions=[])
        for item in result["reconstructions"]:
            solution = item.pop("solution")
            if solution is not None:
                try:
                    item["diagnostics"] = common.diagnose(p, solution)
                    item["true_residual_within_10tol"] = item["diagnostics"]["transformed_rel_residual"] <= 10*settings["tol"]
                    item["forward_error_within_1e3"] = item["diagnostics"]["drazin_forward_error"] <= 1e-3
                except Exception as exc:
                    item["diagnostic_error"] = repr(exc)
            item["total_seconds"] = data["setup_seconds"]+result["summary"]["iteration_seconds"]+item["reconstruction_seconds"]
            data["reconstructions"].append(item)
        local = result["summary"]["local_round_stats"]
        assert local["deterministic_rounding_fallbacks"] == 0
        if basis_style == "pure_rr":
            assert local["single_calls"] == 0
        assert result["summary"]["physical_residual_checks_in_solver"] == 0
        for item in data["reconstructions"]:
            assert item["final_round_stats"]["deterministic_rounding_fallbacks"] == 0
            if item["final_mode"] == "whole" and result["history"]:
                assert item["final_round_stats"]["sum_calls"] == 1
        data["invariants_passed"] = True
    except Exception as exc:
        data.update(status="runner_error", error=repr(exc), traceback=traceback.format_exc())
    append(OUT/f"{stage}.jsonl", data)
    s = data.get("summary", {})
    recs = "; ".join(f"{r['final_mode']}:{r['reconstruction_status']}"
                     f"/err={r.get('diagnostics',{}).get('drazin_forward_error')}"
                     for r in data.get("reconstructions", []))
    print(f"{key}: {s.get('iteration_status',data['status'])} k={s.get('iterations')} "
          f"r={s.get('sketched_relative_residual')} {recs}", flush=True)
    gc.collect()


def protocol():
    files = [Path(__file__), Path(__file__).with_name("solver.py"), Path(__file__).with_name("problems.py"),
             ROOT/"experiments/sketch_comparison_20261018/problem_solver.py",
             ROOT/"experiments/rounding_comparison_20261016/random_round.py",
             ROOT/"experiments/sketch_scaling_20261018/bounded_sketches.py",
             ROOT/"experiments/sketch_comparison_20261018/sketches.py",
             ROOT/"experiments/ttstack_paper_sync_20261018/fused_sketch.py", Path(common.core.__file__)]
    p = dict(cases=CASES, seed_pairs=SEEDS, regimes=REGIMES,
             broad=dict(maxit=240, rows=480, block_rank=8, blocks=60, basis_style="pure_rr", final="whole", expected=42),
             ablation=dict(case="J2_10x4", maxit=160, rows=384, regime="strict", expected_basis_runs=6,
                           basis_styles=["pure_rr","two_round"], final_modes=["whole","sequential"],
                           note="Each basis generated once, identical basis/LS coefficients for both final modes"),
             stopping="Only direct small sketch LS residual, no physical-residual verification or restart in iteration",
             diagnostics="All post-run: transformed relative residual, known Drazin forward error, nullspace leakage",
             diagnostic_markers="10*tol transformed residual and 1e-3 forward error are reporting markers only; raw errors always retained",
             rounding="unchanged KRP adaptive initial8 increment8 validation16 safety0.5; no deterministic fallback",
             outer="orthogonal TTStack + exact fused unrounded S A^(a+1) v",
             changes_from_20261016="Reuses pureRR local/final compression strategy; current outer OTTS/fused, exact initial g, no per-step range projection, only sketch stopping. Not a literal repeat of legacy solver with certification.",
             randomness="same paired initial seeds; local and final independent; final alternatives reset to same initial final seed",
             limits="per basis run soft180seconds and512MiB retained basis, workspace256MiB; failures and nonconvergence retained",
             hardware=dict(platform=platform.platform(), python=sys.version, torch=torch.__version__,
                           threads=torch.get_num_threads(), pools=threadpool_info()),
             source_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    dest=OUT/"protocol.json"
    if dest.exists():
        old=json.loads(dest.read_text(encoding="utf-8"))
        for k in ("cases","seed_pairs","regimes","broad","ablation","source_hashes"):
            if old[k]!=json.loads(json.dumps(p[k])):
                raise RuntimeError(f"Protocol changed {k}; use fresh output directory")
    else:
        dest.write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding="utf-8")
        archive=OUT/"executed_sources"
        archive.mkdir(exist_ok=True)
        for f in files:
            shutil.copy2(f,archive/f.name)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot","broad","ablation"])
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        warm=setup_problem(4,3,102,"neumann")
        solve(warm,make_bounded_sketch("otts_r8",warm["shape"],32,11),seed=1,
              maxit=3,tol=1e-25,round_eps=1e-11)
        if args.stage=="pilot":
            for family in ("neumann","jordan_neumann","jordan3_neumann"):
                run_one(dict(name="pilot_"+family,n=4,d=3,seed=102,family=family),SEEDS[0],"strict","pilot",maxit=20,rows=64)
            return
        protocol()
        path=OUT/f"{args.stage}.jsonl"
        done={json.loads(line)["key"] for line in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
        if args.stage=="broad":
            jobs=[(c,s,r,"pure_rr",240,480) for c in CASES for s in SEEDS for r in REGIMES]
        else:
            case=next(c for c in CASES if c["name"]=="J2_10x4")
            jobs=[(case,s,"strict",style,160,384) for s in SEEDS for style in ("pure_rr","two_round")]
        random.Random(2026101901).shuffle(jobs)
        for c,s,r,style,m,rows in jobs:
            key=f"{c['name']}_{r}_{s[0]}_{s[1]}_{style}"
            if key not in done:
                run_one(c,s,r,args.stage,style,m,rows)


if __name__=="__main__":
    main()
