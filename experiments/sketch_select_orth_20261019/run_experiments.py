"""Paired adoption checks; all physical diagnostics are outside the solver."""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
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

from adopted_solver import solve, original_solver, make_bounded_sketch, ROOT
from problems import setup_problem
import numpy as np
import torch
from threadpoolctl import threadpool_limits

OUT = ROOT / "output/experiments/sketch_select_orth_20261019"
CASES = [dict(name="N8x4", n=8, d=4, seed=103, family="neumann"),
         dict(name="J2_10x4", n=10, d=4, seed=109, family="jordan_neumann"),
         dict(name="J3_8x4", n=8, d=4, seed=113, family="jordan3_neumann")]
SEEDS = [(107, 20261018), (131, 20261019), (163, 20261020)]


class ObserveEll1:
    """Record the unmodified baseline basis without additional arithmetic."""
    def __init__(self):
        self.basis = []
        self.steps = []

    def initialize(self, g, timer):
        # This norm is already computed by the shared solver; observing it
        # here adds one initial norm, explicitly timed for this pilot only.
        norm = float(timer.call("baseline_initial_norm", original_solver.common.core.ttn_norm, g))
        v = g.scaled(1.0/norm)
        self.basis = [v]
        return v

    def __call__(self, av, basis, rounder, eps, style, timer):
        answer = original_solver.next_basis(av, basis, rounder, eps, style, timer)
        self.basis = list(basis) + ([] if answer[0] is None else [answer[0]])
        return answer


def finite(value):
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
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


def record_run(case, seeds, mode, config, output):
    p = setup_problem(case["n"], case["d"], case["seed"], case["family"])
    gc.collect()
    started = time.perf_counter()
    outer = make_bounded_sketch("otts_r8", p["shape"], config["rows"], seeds[0],
                                max_workspace_bytes=256*1024**2)
    outer_setup = time.perf_counter() - started
    kwargs = dict(seed=seeds[1], maxit=config["maxit"], tol=config["tol"],
                  round_eps=config["round_eps"], max_seconds=config["max_seconds"])
    if mode == "ell1":
        orth = ObserveEll1()
        result = original_solver.solve(p, outer, orthogonalizer=orth, **kwargs)
        auxiliary_setup = 0.0
    else:
        result = solve(p, outer, selection_budget=int(mode[3:]),
                       auxiliary_seed=seeds[0]+7000003,
                       auxiliary_rows=config["auxiliary_rows"], **kwargs)
        orth = result.pop("orthogonalizer")
        auxiliary_setup = result["auxiliary_setup_seconds"]
    data = dict(case=case, mode=mode, sketch_seed=seeds[0], round_seed=seeds[1],
                auxiliary_seed=None if mode=="ell1" else seeds[0]+7000003,
                outer_setup_seconds=outer_setup, auxiliary_setup_seconds=auxiliary_setup,
                summary=result["summary"], history=result["history"],
                orth_steps=orth.steps, reconstructions=[])
    for item in result["reconstructions"]:
        x = item.pop("solution")
        if x is not None:
            item["diagnostics"] = original_solver.common.diagnose(p, x)
        data["reconstructions"].append(item)
    # Small-case post-run measurements, excluded from the solve timings.
    used = orth.basis[:len(result["history"])]
    if used and np.prod(p["shape"]) <= 5000:
        columns=[]
        for v in used:
            z=v.cores[0][0]
            for core in v.cores[1:]:
                z=torch.tensordot(z,core,dims=([-1],[0]))
            columns.append(z[...,0].reshape(-1).numpy())
        matrix=np.column_stack(columns)
        data["offline_basis_condition"]=float(np.linalg.cond(matrix))
        normalized=matrix/np.linalg.norm(matrix,axis=0)
        data["offline_column_normalized_basis_condition"]=float(np.linalg.cond(normalized))
    s=data["summary"]
    rec=data["reconstructions"][0]
    data["total_seconds"]=(outer_setup+auxiliary_setup+s["iteration_seconds"]
                           +rec["reconstruction_seconds"])
    assert s["physical_residual_checks_in_solver"] == 0
    assert s["local_round_stats"]["deterministic_rounding_fallbacks"] == 0
    if mode != "ell1":
        assert s["counts"].get("inner", 0) == 0
        assert all(len(step.get("selected_indices", [])) <= int(mode[3:])
                   for step in orth.steps)
    data["invariants_passed"]=True
    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(finite(data),ensure_ascii=False,allow_nan=False)+"\n")
    diag=rec.get("diagnostics",{})
    print(f"{case['name']} seed={seeds[0]} {mode}: k={s['iterations']} "
          f"{s['iteration_status']} rec={rec['reconstruction_status']} "
          f"time={data['total_seconds']:.3f}s "
          f"actual={diag.get('transformed_rel_residual')} "
          f"forward={diag.get('drazin_forward_error')}", flush=True)
    gc.collect()


def summarize(output):
    records=[json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    rows=[]
    for r in records:
        s=r["summary"]; rec=r["reconstructions"][0]; d=rec.get("diagnostics",{})
        rows.append(dict(case=r["case"]["name"],seed=r["sketch_seed"],method=r["mode"],
                         iterations=s["iterations"],status=s["iteration_status"],
                         reconstruction=rec["reconstruction_status"],seconds=r["total_seconds"],
                         sketch_residual=s["sketched_relative_residual"],
                         actual_residual=d.get("transformed_rel_residual"),
                         forward_error=d.get("drazin_forward_error"),
                         null_leakage=d.get("nullleak"),peak_rank=s["peak_basis_rank"],
                         auxiliary_sketch_seconds=s["timings"].get("selection_sketch",0),
                         small_selection_seconds=s["timings"].get("selection_small",0)))
    with output.with_suffix(".csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    output.with_name(output.stem+"_summary.json").write_text(
        json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=("pilot","confirmation","q4_confirmation"),default="pilot")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args=parser.parse_args()
    output_dir=args.output_dir
    output_dir.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        sources=[Path(__file__),Path(__file__).with_name("adopted_solver.py"),
                 Path(__file__).with_name("orthogonalization.py"),Path(original_solver.__file__),
                 ROOT/"experiments/pure_rr_convergence_20261019/problems.py",
                 ROOT/"experiments/sketch_comparison_20261018/problem_solver.py",
                 ROOT/"experiments/rounding_comparison_20261016/random_round.py",
                 ROOT/"experiments/sketch_scaling_20261018/bounded_sketches.py",
                 ROOT/"experiments/ttstack_paper_sync_20261018/fused_sketch.py"]
        chosen_seeds=(SEEDS[:1] if args.stage=="pilot" else
                      SEEDS[1:] if args.stage=="q4_confirmation" else SEEDS)
        config=dict(cases=CASES,seeds=chosen_seeds,
                    methods=["ssa4"] if args.stage=="q4_confirmation" else ["ell1","ssa2","ssa4"],
                    maxit=200,rows=480,auxiliary_rows=480,
                    tol=1e-9,round_eps=1e-11,max_seconds=120.0,
                    selection="paper pinv: full sketch LS then keep top coefficients; no subset refit",
                    normalization="ssa: actual post-round auxiliary sketch norm; ell1: TT norm",
                    auxiliary="independent OTTS R8 seed=outer_seed+7000003; rows are a pilot choice, not an OSE certificate",
                    stopping="only direct outer sketched transformed residual",
                    rounding="unchanged adaptive Khatri-Rao, one selected sum per extension and one final sum",
                    diagnostics="post-run only; included failures are not successful solution timings",
                    source_hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources})
        protocol=output_dir/(args.stage+"_protocol.json")
        if protocol.exists():
            assert json.loads(protocol.read_text(encoding="utf-8"))==json.loads(json.dumps(config))
        else:
            protocol.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
            archive=output_dir/(args.stage+"_sources")
            for src in sources:
                dest=archive/src.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(src,dest)
        output=output_dir/(args.stage+".jsonl")
        done={(r["case"]["name"],r["sketch_seed"],r["mode"]) for r in
              map(json.loads,output.read_text(encoding="utf-8").splitlines())} if output.exists() else set()
        jobs=[(case,seeds,mode) for case in CASES for seeds in config["seeds"] for mode in config["methods"]]
        random.Random(2026101917).shuffle(jobs)
        # Warm up the same backend without consuming any recorded random streams.
        warm=setup_problem(4,3,102,"neumann")
        original_solver.solve(warm,make_bounded_sketch("otts_r8",warm["shape"],32,11),
                              seed=1,maxit=3,tol=1e-25,round_eps=1e-11)
        for case,seeds,mode in jobs:
            if (case["name"],seeds[0],mode) not in done:
                record_run(case,seeds,mode,config,output)
        summarize(output)


if __name__=="__main__":
    main()
