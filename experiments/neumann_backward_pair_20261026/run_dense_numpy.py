"""Standalone NumPy/SciPy ordinary-DGMRES worker, without any TT runtime.

Input staging contains only b.npy and scalar Neumann metadata. Full vectors
and matrix-free actions are used in RAM; basis storage is never a memmap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import psutil
from scipy.linalg.blas import dnrm2
from threadpoolctl import threadpool_limits
from experiments.neumann_dense_pair_20261026.dense_solver import solve
from experiments.neumann_dense_pair_20261026.dense_problem import NeumannAction

assert "torch" not in sys.modules, "Standalone ordinary DGMRES must not import Torch"


def finite(value):
    if isinstance(value, dict):
        return {str(k):finite(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [finite(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write(path, value):
    path.write_text(json.dumps(finite(value),ensure_ascii=False,indent=2),encoding="utf-8")


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(array):
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def ratio(numerator, denominator):
    return float(numerator/denominator) if denominator > 0 else (0. if numerator == 0 else math.inf)


def evaluate_numpy(x, data):
    residual = data["b"]-data["action"](x)
    transformed = data["action"](residual)
    numerator = float(dnrm2(transformed))
    xnorm = float(dnrm2(x))
    return dict(spectral_backward_error=ratio(numerator,data["operator_norm"]**2*xnorm+data["abnorm"]),
                transformed_relative_residual=ratio(numerator,data["abnorm"]),
                transformed_residual_norm=numerator,solution_norm=xnorm)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rhs",type=Path,required=True)
    ap.add_argument("--metadata",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--maxit",type=int,default=200)
    ap.add_argument("--target",type=float,default=1e-8)
    ap.add_argument("--max-seconds","--maxseconds",dest="max_seconds",type=float,default=600.)
    ap.add_argument("--basis-mib",type=float,default=3072.)
    ap.add_argument("--memory-reserve-mib",type=float,default=512.)
    ap.add_argument("--basis-headroom-mib",type=float,default=128.)
    ap.add_argument("--native-tol",type=float,default=1e-9)
    ap.add_argument("--checkpoints",type=int,nargs="+",default=[1,2,4,8,16,24,32,48,64,72,80,88,96,104,112,120,128,160,200])
    args = ap.parse_args()
    args.rhs, args.metadata, args.out = args.rhs.resolve(), args.metadata.resolve(), args.out.resolve()
    if args.out.exists():
        raise FileExistsError("Use a fresh worker output directory")
    if not (0 < args.target < 1 and args.basis_mib > 0 and args.memory_reserve_mib >= 0
            and args.basis_headroom_mib >= 0):
        raise ValueError("Invalid target or RAM budget")
    args.out.mkdir(parents=True)
    checkpoints = args.out/"checkpoints"
    checkpoints.mkdir()
    setup_start = time.perf_counter()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8-sig"))
    shape = tuple(int(n) for n in metadata["shape"])
    b = np.load(args.rhs,allow_pickle=False)
    if b.ndim != 1 or b.dtype != np.float64 or not b.flags.c_contiguous or b.size != math.prod(shape):
        raise TypeError("Staged RHS must be a contiguous complete float64 vector matching metadata.shape")
    b.flags.writeable = False
    rhs_sha, rhs_file_sha = array_sha(b), file_sha(args.rhs)
    expected_sha = metadata.get("dense_rhs_array_sha256")
    expected_file_sha = metadata.get("rhs_file_sha256")
    if expected_sha is not None and rhs_sha != expected_sha:
        raise ValueError("Staged RHS array hash differs from supplied metadata")
    if expected_file_sha is not None and rhs_file_sha != expected_file_sha:
        raise ValueError("Staged RHS file hash differs from supplied metadata")
    action = NeumannAction(shape,float(metadata["parameters"]["diffusion"]))
    with threadpool_limits(limits=1):
        abnorm = float(dnrm2(action(b)))
    data = dict(b=b, action=action, abnorm=abnorm,
                operator_norm=float(metadata["operator_spectral_norm"]))
    representation_setup = time.perf_counter()-setup_start
    reserve = int(args.memory_reserve_mib*1024**2)
    headroom = int(args.basis_headroom_mib*1024**2)
    available = int(psutil.virtual_memory().available)
    budget = int(min(args.basis_mib*1024**2,max(0,available-reserve-headroom)))
    config = dict(maxit=args.maxit,stop_tol=args.native_tol,max_seconds=args.max_seconds,
        max_basis_bytes=budget,memory_reserve_bytes=reserve,
        action_workspace_vectors=4.,checkpoints=args.checkpoints,
        native_monitor_gap=10,dgks_reorthogonalize=True)
    dependencies = [Path(__file__).resolve(),
        ROOT/"experiments/neumann_dense_pair_20261026/dense_solver.py",
        ROOT/"experiments/neumann_dense_pair_20261026/dense_problem.py"]
    hashes = {str(p.relative_to(ROOT)).replace("\\","/"):file_sha(p) for p in dependencies}
    for relative in hashes:
        destination = args.out/"source_snapshot"/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/relative,destination)
    write(args.out/"manifest.json",dict(methods=["dgmres"],n=shape[0],d=len(shape),N=b.size,
        shape=list(shape),target=args.target,config=config,
        method="ordinary complete-vector DGMRES, index1, full MGS/DGKS, matrix-free A",
        rhs=str(args.rhs),metadata=str(args.metadata),dense_rhs_sha256=rhs_sha,
        rhs_file_sha256=rhs_file_sha,
        staged_from_run=metadata.get("source_run"),source_tt_input_sha256=metadata.get("source_tt_input_sha256"),
        representation="complete float64 NumPy vectors; no TT runtime; no basis memmap",
        representation_setup_seconds=representation_setup,
        available_bytes_after_representation_setup=available,
        requested_basis_mib=args.basis_mib,basis_headroom_bytes=headroom,
        basis_budget_policy="min(requested_basis_bytes, available_after_setup-reserve-headroom)",
        dynamic_reserve_bytes=reserve,reference_used_for_benchmark_stopping=False,
        target_definition="actual eta_D=||A(b-Ax)||/(||A||_2^2||x||+||Ab||) <= target",
        metric_keys=["spectral_backward_error","transformed_relative_residual","transformed_residual_norm","solution_norm"],
        native_model_is_only_monitor_trigger=True,torch_loaded="torch" in sys.modules,
        threads=1,source_sha256=hashes,
        timing="all Arnoldi work, monitors, checkpoint vector saves and logging included; staged input/Abnorm setup separately reported",
        checkpoint_timestamp="after actual evaluation and NPY save, before JSON/console logging; final endpoint is updated after solve return"))
    rows, native_history = [], []
    observer_seconds = 0.
    last_id = None
    start = time.perf_counter()

    def monitor(x,state):
        nonlocal observer_seconds,last_id
        at = time.perf_counter()
        needed = 3*b.nbytes
        free = int(psutil.virtual_memory().available)
        if needed > max(0,free-reserve):
            raise MemoryError(f"dense_backward_monitor: needs {needed/1024**2:.1f} MiB additional with reserve {reserve/1024**2:.1f} MiB, available {free/1024**2:.1f} MiB")
        metrics = evaluate_numpy(x,data)
        k = int(state.get("correction_dimension",state.get("iteration",0)))
        accepted = metrics["spectral_backward_error"] <= args.target
        path = checkpoints/f"k{k:05d}_{len(rows):03d}.npy"
        np.save(path,x,allow_pickle=False)
        row = finite(dict(state,**metrics,method="dgmres",k=k,iteration=k,
            target_met=accepted,backward_target_met=accepted,
            wall_seconds=time.perf_counter()-start,
            solution_path=str(path),solution_rank=None))
        rows.append(row)
        write(args.out/"trajectory.json",rows)
        print(json.dumps(dict(event="checkpoint",method="dgmres",k=k,
            eta=metrics["spectral_backward_error"],target_met=accepted,
            seconds=row["wall_seconds"])),flush=True)
        last_id = id(x)
        observer_seconds += time.perf_counter()-at
        return accepted

    def hook(row):
        native_history.append(finite(row))
        with (args.out/"native.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(finite(row))+"\n")
        if int(row.get("correction_dimension",0))%10 == 0:
            print(json.dumps(finite(dict(event="native_progress",method="dgmres",**row))),flush=True)

    print(json.dumps(dict(event="start",method="dgmres",n=shape[0],d=len(shape),
        N=b.size,torch_loaded="torch" in sys.modules,config=config)),flush=True)
    x, history, summary = solve(dict(b=b,action=action,index=1),config,hook=hook,monitor=monitor)
    if x is not None and id(x) != last_id:
        monitor(x,dict(correction_dimension=summary.get("returned_correction_dimension",0),
                       phase="returned_final",final=True))
    elapsed = time.perf_counter()-start
    if rows and x is not None:
        rows[-1]["wall_seconds"] = elapsed
        rows[-1]["returned_final_endpoint"] = True
        write(args.out/"trajectory.json",rows)
    metrics = ({key:rows[-1][key] for key in ("spectral_backward_error","transformed_relative_residual",
                "transformed_residual_norm","solution_norm")} if rows and x is not None else {})
    unchanged = array_sha(b)==rhs_sha and file_sha(args.rhs)==rhs_file_sha
    assert "torch" not in sys.modules, "Worker unexpectedly imported Torch"
    summary.update(method="dgmres",n=shape[0],d=len(shape),N=b.size,
        algorithm_seconds=elapsed,elapsed_seconds=elapsed,metrics=metrics,
        target_met=bool(rows and x is not None and rows[-1]["target_met"]),
        target=args.target,observer_seconds=observer_seconds,
        representation_setup_seconds=representation_setup,
        representation_setup=representation_setup,
        dense_rhs_sha256=rhs_sha,dense_rhs_unchanged=unchanged,
        torch_loaded=False,reference_used_for_benchmark_stopping=False,
        reference_used_for_directions=False,returned_solution=x is not None,
        solution_path=rows[-1]["solution_path"] if rows and x is not None else None,
        first_target_checkpoint=next((r["k"] for r in rows if r["target_met"]),None),
        first_target_seconds=next((r["wall_seconds"] for r in rows if r["target_met"]),None))
    write(args.out/"summary.json",[summary])
    write(args.out/"dgmres.json",dict(summary=summary,history=history))
    write(args.out/"completed.json",dict(completed=True,records=1,sources_unchanged=all(
        file_sha(ROOT/relative)==expected for relative,expected in hashes.items()),
        dense_rhs_unchanged=unchanged,torch_loaded=False))
    print(json.dumps(finite(dict(event="finished",**summary))),flush=True)


if __name__ == "__main__":
    main()
