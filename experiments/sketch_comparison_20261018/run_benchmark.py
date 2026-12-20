"""Reproducible CPU comparison; no full physical tensor in timed algorithms.

The only dense expansion is the small, independent quality oracle (SVD of
the frozen residual space), never a sketch application or solver operation.
Every completed/failed run is appended immediately, and resume skips its key.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import csv
import gc
import json
import math
import platform
import random
import statistics
import sys
import time
import traceback
from pathlib import Path

from problem_solver import setup_problem, build_basis, solve, diagnose, core
from sketches import make_sketch
import numpy as np
import scipy
import torch
from threadpoolctl import threadpool_limits, threadpool_info

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "output/experiments/sketch_comparison_20261018"
METHODS = ["kr", "ttstack_r2", "ttstack_r4", "ttstack_r8", "ttstack_r16", "sequential"]
MAIN_METHODS = ["kr", "ttstack_r4", "ttstack_r8", "sequential"]
SEEDS = [17, 29, 43, 59, 71]
CASES = [
    dict(name="N8x3", n=8, d=3, family="neumann", seed=101),
    dict(name="N10x4", n=10, d=4, family="neumann", seed=102),
    dict(name="J8x4", n=8, d=4, family="jordan_neumann", seed=104),
]
SOLVER_SETTINGS = dict(maxit=96, tol=1e-9, round_eps=1e-11, window=4,
                       seed=20261018, rounding="randomized", max_seconds=120.0)


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    return x


def append(out, name, row):
    with (out / (name + ".jsonl")).open("a", encoding="utf-8") as f:
        f.write(json.dumps(clean(row), ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()


def records(out, name):
    path = out / (name + ".jsonl")
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def protocol(out):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "protocol_final.json"
    if path.exists():
        return
    data = dict(
        started_local=time.strftime("%Y-%m-%d %H:%M:%S"),
        python=sys.version, executable=sys.executable,
        platform=platform.platform(), processor=platform.processor(),
        torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__,
        torch_threads=torch.get_num_threads(), blas=threadpool_info(),
        dtype="float64", device="CPU", methods=METHODS, solver_methods=MAIN_METHODS,
        seeds=SEEDS, cases=CASES, solver_settings=SOLVER_SETTINGS,
        main_rows=256, main_parameter_selection="Frozen after independent pilot seed 11, before held-out solver seeds. Tight pilot motivated tol=1e-9, round_eps=1e-11, window=4; the difficult J10x5 pilot is preserved and the formal index-2 case is J8x4.",
        micro_shapes=[dict(n=8, d=4, rank=4), dict(n=10, d=5, rank=8), dict(n=12, d=6, rank=16)],
        rows_grid=[64, 128, 256], timing_batch_seconds=0.2,
        geometry_rank_relative_cutoff=1e-8,
        geometry_quality_target="empirical max |sigma(SQ)^2-1| <= 0.5 on all five seeds",
        solve_accuracy_evaluation="post-run only: transformed_rel_residual <= 1e-5 and Drazin forward error <= 1e-3",
        solver_stop="sketched relative least-squares residual <=1e-9 only; no physical residual checks",
        timing="setup + solver is end-to-end; problem construction and post-run diagnostics excluded",
        basis="same problem and randomized adaptive Round RNG for all outer sketches; x0=0; unrestarted",
        distinction="sequential = Gaussian TT endpoint P=1,R=s; TTStack P=s/R; KR P=s,R=1",
        sources=["https://arxiv.org/html/2603.11009v3", "https://papers.neurips.cc/paper_files/paper/2022/hash/fe91414cdc6348bcb5710e81bcb72c08-Abstract-Conference.html"],
    )
    path.write_text(json.dumps(clean(data), ensure_ascii=False, indent=2), encoding="utf-8")


def random_tt(n, d, rank, seed):
    rng = torch.Generator().manual_seed(seed)
    ranks = [1] + [min(rank, n ** k, n ** (d-k)) for k in range(1, d)] + [1]
    cores = []
    for k in range(d):
        g = torch.randn(ranks[k], n, ranks[k+1], generator=rng, dtype=torch.float64)
        if k + 1 < d:
            g = torch.linalg.qr(g.reshape(ranks[k]*n, ranks[k+1]), mode="reduced")[0].reshape_as(g)
        cores.append(g)
    x = core.TTN(cores)
    return x.scaled(1.0 / core.ttn_norm(x))


def measure_apply(sketch, x, seconds=0.2):
    for _ in range(2):
        sketch.apply(x)
    # Calibration is excluded. All measured methods get >=10 applications
    # and approximately the same total batch duration.
    tick = time.perf_counter()
    for _ in range(3):
        y = sketch.apply(x)
    dt = (time.perf_counter() - tick) / 3
    repetitions = min(10000, max(10, math.ceil(seconds / max(dt, 1e-6))))
    gc.collect()
    gc.disable()
    try:
        tick = time.perf_counter()
        for _ in range(repetitions):
            y = sketch.apply(x)
        elapsed = time.perf_counter() - tick
    finally:
        gc.enable()
    return dict(apply_seconds=elapsed / repetitions, repetitions=repetitions,
                timed_batch_seconds=elapsed, sample_norm2=float(y @ y))


def micro(out):
    done = {r["key"] for r in records(out, "micro")}
    for n, d, rank in [(8, 4, 4), (10, 5, 8), (12, 6, 16)]:
        x = random_tt(n, d, rank, 991 + n)
        for seed in SEEDS:
            jobs = [(s, method) for s in [64, 128, 256] for method in METHODS]
            random.Random(seed + n).shuffle(jobs)
            for rows, method in jobs:
                key = f"{n}x{d}r{rank}_{rows}_{method}_{seed}"
                if key in done:
                    continue
                row = dict(key=key, n=n, d=d, N=n**d, rank=rank, rows=rows, method=method, seed=seed)
                try:
                    tick = time.perf_counter()
                    sketch = make_sketch(method, x.shape, rows, seed)
                    row["setup_seconds"] = time.perf_counter() - tick
                    row.update(measure_apply(sketch, x))
                    row.update(sketch_metadata=sketch.metadata, storage_bytes=sketch.storage_bytes, status="ok")
                    del sketch
                except Exception as e:
                    row.update(status="error", error=repr(e), traceback=traceback.format_exc())
                append(out, "micro", row)
            print(f"micro n={n}, d={d}, rank={rank}, seed={seed}: complete", flush=True)


def get_problem(case):
    return setup_problem(case["n"], case["d"], case["seed"], family=case["family"])


def geometry(out):
    done = {r["key"] for r in records(out, "geometry")}
    for case in CASES:
        problem = get_problem(case)
        frozen = build_basis(problem, 24, round_eps=1e-8, window=2, seed=20261018)
        columns = [frozen["g"]] + frozen["images"]
        norms = np.array([core.ttn_norm(v) for v in columns])
        scaled = [v.scaled(1.0/float(norm)) for v, norm in zip(columns, norms)]
        # Independent dense oracle on these small/medium cases; Q is never
        # passed to a sketch. SQ is obtained by linearity from TT sketches.
        dense = np.column_stack([v.dense().reshape(-1).numpy() for v in scaled])
        _, singulars, vt = np.linalg.svd(dense, full_matrices=False)
        rank = int(np.sum(singulars > singulars[0] * 1e-8))
        whitening = vt[:rank].T / singulars[:rank]
        del dense
        info = dict(case=case, N=math.prod(problem["shape"]), index=problem["index"],
                    original_columns=len(columns), retained_rank=rank,
                    retained_condition=float(singulars[0]/singulars[rank-1]),
                    singular_values=singulars.tolist(), cutoff=1e-8,
                    frozen_build_seconds=frozen["build_seconds"], status=frozen["status"],
                    note="dense SVD oracle is untimed, independent of S; no dense array is used by sketches or solver")
        (out / ("space_" + case["name"] + ".json")).write_text(json.dumps(clean(info), indent=2), encoding="utf-8")
        for seed in SEEDS:
            jobs = [(s, method) for s in [64, 128, 256] for method in METHODS]
            random.Random(seed + case["seed"]).shuffle(jobs)
            for rows, method in jobs:
                key = f"{case['name']}_{rows}_{method}_{seed}"
                if key in done:
                    continue
                row = dict(key=key, case=case["name"], N=info["N"], index=problem["index"],
                           rows=rows, method=method, seed=seed, retained_rank=rank)
                try:
                    tick = time.perf_counter()
                    sketch = make_sketch(method, problem["shape"], rows, seed)
                    setup = time.perf_counter() - tick
                    tick = time.perf_counter()
                    sc = np.column_stack([sketch.apply(v).numpy() for v in scaled])
                    sketch_seconds = time.perf_counter() - tick
                    sv = np.linalg.svd(sc @ whitening, compute_uv=False)
                    delta = max(abs(sv[0]**2-1), abs(sv[-1]**2-1))
                    row.update(setup_seconds=setup, batch_apply_seconds=sketch_seconds,
                               total_seconds=setup+sketch_seconds, storage_bytes=sketch.storage_bytes,
                               sigma_min=float(sv[-1]), sigma_max=float(sv[0]), delta=float(delta),
                               empirical_quality_met=bool(delta<=0.5), status="ok")
                    del sketch
                except Exception as e:
                    row.update(status="error", error=repr(e), traceback=traceback.format_exc())
                append(out, "geometry", row)
            print(f"geometry {case['name']}, space-rank={rank}, seed={seed}: complete", flush=True)


def solver_runs(out, pilot=False):
    name = "pilot" if pilot else "solver"
    done = {r["key"] for r in records(out, name)}
    seeds = [11] if pilot else SEEDS
    settings = dict(SOLVER_SETTINGS)
    for case in CASES:
        problem = get_problem(case)
        for seed in seeds:
            methods = list(MAIN_METHODS)
            random.Random(seed + case["seed"]).shuffle(methods)
            for method in methods:
                rows = 256
                key = f"{case['name']}_{rows}_{method}_{seed}"
                if key in done:
                    continue
                row = dict(key=key, case=case["name"], method=method, seed=seed, rows=rows,
                           problem=problem["metadata"], settings=settings)
                tick = time.perf_counter()
                try:
                    setup_tick = time.perf_counter()
                    sketch = make_sketch(method, problem["shape"], rows, seed)
                    setup = time.perf_counter() - setup_tick
                    # Warm up only the sketch contraction, excluded from solve.
                    sketch.apply(problem["b"])
                    result = solve(problem, sketch, **settings)
                    row.update(setup_seconds=setup, summary=result["summary"], history=result["history"],
                               total_seconds=setup+result["summary"]["total_seconds"],
                               storage_bytes=sketch.storage_bytes, sketch_metadata=sketch.metadata,
                               status="completed")
                    # Explicitly outside both solver and setup+solver timers.
                    diag = diagnose(problem, result["solution"])
                    row["diagnostics"] = diag
                    row["accuracy_met"] = bool(diag["transformed_rel_residual"]<=1e-5 and
                                               diag["drazin_forward_error"]<=1e-3)
                    del result, sketch
                except Exception as e:
                    row.update(status="error", error=repr(e), traceback=traceback.format_exc(),
                               failed_wall_seconds=time.perf_counter()-tick, accuracy_met=False)
                append(out, name, row)
                s = row.get("summary", {})
                z = row.get("diagnostics", {})
                print(f"{name} {case['name']} {method} seed={seed}: {row['status']} "
                      f"k={s.get('iterations')} time={row.get('total_seconds', row.get('failed_wall_seconds', 0)):.3f}s "
                      f"res={z.get('transformed_rel_residual')} err={z.get('drazin_forward_error')}", flush=True)


def quantiles(values):
    v = np.array(values, dtype=float)
    if not len(v):
        return dict(count=0)
    return dict(count=len(v), median=float(np.median(v)), q25=float(np.quantile(v,.25)),
                q75=float(np.quantile(v,.75)), min=float(v.min()), max=float(v.max()))


def summarize(out):
    all_summary = {}
    for name, groups, fields in [
        ("micro", ["n","d","rank","rows","method"], ["setup_seconds","apply_seconds","storage_bytes"]),
        ("geometry", ["case","rows","method"], ["setup_seconds","batch_apply_seconds","total_seconds","sigma_min","sigma_max","delta","storage_bytes"]),
        ("solver", ["case","rows","method"], ["total_seconds","setup_seconds","storage_bytes"]),
    ]:
        data = records(out,name)
        buckets = {}
        for r in data:
            key = tuple(r[k] for k in groups)
            buckets.setdefault(key,[]).append(r)
        summaries=[]
        flat=[]
        for key, values in buckets.items():
            result=dict(zip(groups,key))
            result.update(runs=len(values), errors=sum(r["status"]=="error" for r in values))
            for field in fields:
                result[field] = quantiles([r[field] for r in values if field in r])
            if name=="geometry":
                result["quality_met_runs"] = sum(r.get("empirical_quality_met",False) for r in values)
            if name=="solver":
                result["accuracy_met_runs"] = sum(r.get("accuracy_met",False) for r in values)
                result["sketch_stop_runs"] = sum(r.get("summary",{}).get("status")=="sketch_tolerance_met" for r in values)
                for f in ["iterations","peak_basis_rank","peak_unrounded_image_rank","sketched_relative_residual"]:
                    result[f]=quantiles([r["summary"][f] for r in values if "summary" in r])
                for f in ["transformed_rel_residual","drazin_forward_error","nullleak"]:
                    result[f]=quantiles([r["diagnostics"][f] for r in values if "diagnostics" in r])
                for f in ["sketch","round","matvec","ls","reconstruction","inner","norm"]:
                    result["time_"+f]=quantiles([r["summary"]["timings"][f] for r in values if "summary" in r])
            if name in ("micro", "solver"):
                timefield = "apply_seconds" if name=="micro" else "total_seconds"
                ratios=[]
                for row in values:
                    candidates=[b for b in data if b["method"]=="kr" and b["seed"]==row["seed"]
                                and all(b[k]==row[k] for k in groups if k!="method")]
                    if len(candidates)==1 and timefield in row and timefield in candidates[0]:
                        ratios.append(row[timefield]/candidates[0][timefield])
                result["paired_kr_time_ratio"]=quantiles(ratios)
            summaries.append(result)
            fr={k:v for k,v in result.items() if not isinstance(v,dict)}
            for k,v in result.items():
                if isinstance(v,dict):
                    fr.update({f"{k}_{kk}":vv for kk,vv in v.items()})
            flat.append(fr)
        all_summary[name]=summaries
        if flat:
            cols=list(dict.fromkeys(k for row in flat for k in row))
            with (out/(name+"_summary.csv")).open("w",encoding="utf-8-sig",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=cols)
                writer.writeheader(); writer.writerows(flat)
    (out/"summary.json").write_text(json.dumps(clean(all_summary),ensure_ascii=False,indent=2),encoding="utf-8")
    print("Summaries saved.",flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=["pilot","micro","geometry","solver","summary","all"])
    ap.add_argument("--out",type=Path,default=DEFAULT_OUT)
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        protocol(args.out)
        if args.stage=="pilot": solver_runs(args.out,pilot=True)
        if args.stage in ("micro","all"): micro(args.out)
        if args.stage in ("geometry","all"): geometry(args.out)
        if args.stage in ("solver","all"): solver_runs(args.out)
        if args.stage in ("summary","all"): summarize(args.out)


if __name__=="__main__":
    main()
