"""Measure exponential-sum right-preconditioned Neumann TT-sDGMRES."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import time
import sys

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "experiments/neumann_papertruncation_20261024"
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(ROOT))

from shared import ROOT, SOURCE, core, torch, np, amen_source, write_json
import psutil
import scipy
from threadpoolctl import threadpool_limits
from problem import build_problem, spd_system, evaluate
from experiments.neumann_expsum_20261025.solver import solve as solve_sdgmres
from neumann_kernels import structured_action, structured_amen

HERE = Path(__file__).resolve().parent

class BudgetStop(RuntimeError):
    pass

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def finite(value):
    if isinstance(value, dict):
        return {str(k): finite(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return [finite(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value

def input_digest(problem):
    digest = hashlib.sha256()
    for name in ("b", "q", "reference"):
        for g in problem[name].cores:
            digest.update(g.numpy().tobytes())
    for g in problem["operator_cores"]:
        digest.update(g.numpy().tobytes())
    return digest.hexdigest()

def solve_amen(problem, config, hook, guard):
    began = time.perf_counter()
    operator, rhs, constraint = spd_system(problem)
    preparation_seconds = time.perf_counter()-began
    last_candidate = None
    observed = []
    def report(row, cs):
        nonlocal last_candidate
        last_candidate = core.TTN(cs)
        observed.append(row)
        hook(dict(sweep=row["sweep"], iteration=row["sweep"],
                  iteration_kind="AMEn sweep", native_local_residual=row["native_local_residual"],
                  max_rank=row["max_rank"], elapsed_seconds=time.perf_counter()-began))
    def amen_guard(sweep, k, phase, x, z, envs):
        if time.perf_counter()-began >= config["max_seconds"]:
            raise BudgetStop("time_limit")
        l,n,r = map(int,x[k].shape)
        bond=max(int(operator[k].shape[0]),int(operator[k].shape[3]))
        m=l*n*r
        # Local dense physical contractions, restarted GMRES(40), SVD/QR.
        estimate=8*(6*n*(l*r+max(l,r)**2)*bond+48*m+8*m+4*max(l,r)**2)
        guard("amen_"+phase,estimate)
    status, failure = "sweep_limit", None
    generator=torch.Generator().manual_seed(config["seed"]+10000)
    try:
        with structured_amen(problem, operator):
            cs, history=amen_source.solve(operator, rhs.cores,
                tol=config["target"], nswp=config["max_sweeps"], hook=report,
                generator=generator, guard=amen_guard)
        x=core.TTN(cs)
        if history and history[-1]["final_native_sweep"]:
            status="native_local_tolerance"
    except (BudgetStop,MemoryError,RuntimeError,ValueError) as error:
        x=last_candidate
        history=observed
        status=(str(error) if isinstance(error,BudgetStop) else
                "resource_limit" if isinstance(error,MemoryError) else "error")
        failure=f"{type(error).__name__}: {error}"
    summary=dict(status=status, algorithm_seconds=time.perf_counter()-began,
        preparation_seconds=preparation_seconds, iterations=len(history),
        iteration_kind="AMEn sweep", constraint=constraint, failure=failure,
        native_local_residual=history[-1].get("native_local_residual") if history else None,
        initial_guess="source default Gaussian rank-two right-orthogonal TT",
        local_preconditioner=None)
    return x, history, summary

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n",type=int,nargs="+",default=[128,256,512,1024])
    ap.add_argument("--d",type=int,default=5)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--maxit",type=int,default=20)
    ap.add_argument("--sketch-rows",type=int)
    ap.add_argument("--max-sweeps",type=int,default=200)
    ap.add_argument("--max-seconds",type=float,default=900.)
    ap.add_argument("--workspace-mib",type=int,default=1536)
    ap.add_argument("--methods",nargs="+",choices=["sdgmres","amen"],default=["sdgmres"])
    ap.add_argument("--exponential-q",type=int,choices=[8,12],default=8)
    ap.add_argument("--preconditioner-summation",choices=["source_stta","deterministic"],default="source_stta")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new output directory")
    args.out.mkdir(parents=True)
    config=dict(maxit=args.maxit,rows=args.sketch_rows or 2*args.maxit,block_rank=8,
        stop_tol=1e-9,round_eps=1e-10,basis_cap=30,stta_rank=30,
        stta_oversampling=20,seed=args.seed,max_seconds=args.max_seconds,
        workspace_mib=args.workspace_mib,max_sweeps=args.max_sweeps,target=1e-8,
        sketch_workspace_bytes=64*1024**2,exponential_q=args.exponential_q,
        preconditioner_summation=args.preconditioner_summation,preconditioner_eps=1e-12)
    dependencies=[HERE/"run.py",HERE/"solver.py",HERE/"preconditioner.py",
        OLD/"shared.py",OLD/"problem.py",OLD/"neumann_kernels.py",OLD/"sparse_fused.py",
        SOURCE/"source_tt.py",SOURCE/"source_algorithms.py",
        SOURCE/"amen_source.py",
        ROOT/"experiments/sketch_scaling_20261018/bounded_sketches.py",
        ROOT/"experiments/sketch_comparison_20261018/sketches.py",
        ROOT/"experiments/ttstack_paper_sync_20261018/fused_sketch.py"]
    source_hashes={str(p.relative_to(ROOT)).replace("\\","/"):sha(p) for p in dependencies}
    for rel in source_hashes:
        dst=args.out/"source_snapshot"/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,dst)
    write_json(args.out/"manifest.json",dict(grid=args.n,d=args.d,methods=args.methods,
        config=config,seed=args.seed,problem_seed=2026,reference_terms=3,
        null_component=.1,diffusion=1.,dtype="float64",threads=1,
        target_definition="rho_G=norm((A+q*qT)x-(b-q*(qT*b)))/norm(b-q*(qT*b)) <= 1e-8",
        dgmres_definition="A-weighted right-preconditioned variant: v1 proportional to B(Ab); basis generated by A B; LS columns S A^2 Z, Z_i=B(v_i); ell=1; final actual Z samples",
        sketch="existing orthogonal TTStack; block rank 8; two-sided Gaussian TT STTA is separate",
        truncation="source TT-round after ell=1 projection, cap30; fixed two-sided STTA rank30+20 final recovery and TT-round",
        preconditioner=dict(kind="positive exponential sum of Neumann heat operators on range(A)",
            terms=2*args.exponential_q+1,q=args.exponential_q,
            scaling="tau=2/(beta_max*lambda_min_positive) for q8; tau=4/(beta_max*lambda_min_positive) for q12",
            zero_mode="explicit frequency-space projection, Bq=0",
            evaluation="local DCT-II heat factors; no dense exponentials",
            summation=args.preconditioner_summation,compression_tolerance=1e-12),
        restarts=0,whitening=False,operator_power_cache=False,
        physical_kernels="Both use exact Neumann structure: sparse-CSR fused TTStack operator application; banded A action; AMEn banded and rank-one projector environment/local products",
        sample_storage="source STTA samples spooled to owned disk cache; write/read/recovery charged to solve",
        amen="source-aligned amen_solve2 fallback port; scipy GMRES(40),2 cycles,200 sweeps",
        amen_implementation_differences=amen_source.IMPLEMENTATION_DIFFERENCES,
        timing="Includes preconditioner setup and applications, sketches, sample IO and reconstruction; also reports setup-excluded time; final diagnostics and shared assembly excluded",
        diagnostic_policy="post-solve only; actual TT contractions; reference never enters either solver",
        platform=platform.platform(),torch=torch.__version__,scipy=scipy.__version__,
        numpy=np.__version__,source_sha256=source_hashes))
    records=[]
    with threadpool_limits(limits=1):
        for n in args.n:
            print(json.dumps(dict(stage="assembly",n=n,d=args.d)),flush=True)
            began=time.perf_counter()
            problem=build_problem(n,d=args.d)
            problem["action"]=lambda x: structured_action(problem,x)
            assembly_seconds=time.perf_counter()-began
            digest=input_digest(problem)
            write_json(args.out/f"n{n}_problem.json",dict(problem["metadata"],
                input_sha256=digest,assembly_seconds=assembly_seconds))
            torch.save({k:problem[k].cores for k in ("b","q","reference")},
                       args.out/f"n{n}_inputs.pt")
            for method in args.methods:
                gc.collect()
                log=args.out/f"n{n}_{method}_live.jsonl"
                def hook(row):
                    row=finite(row)
                    with log.open("a",encoding="utf-8") as f:
                        f.write(json.dumps(row,ensure_ascii=False)+"\n")
                    print(json.dumps(dict(n=n,method=method,**row)),flush=True)
                def guard(phase,estimated_additional_bytes):
                    allowed=min(args.workspace_mib*1024**2,.8*psutil.virtual_memory().available)
                    if estimated_additional_bytes > allowed:
                        raise MemoryError(f"{phase}: predicted additional workspace {estimated_additional_bytes/1024**2:.1f} MiB exceeds budget {allowed/1024**2:.1f} MiB")
                print(json.dumps(dict(stage="solve",n=n,method=method)),flush=True)
                call_started=time.perf_counter()
                if method=="sdgmres":
                    x,history,summary=solve_sdgmres(problem,config,args.out/f"n{n}_sample_cache",hook,guard)
                else:
                    x,history,summary=solve_amen(problem,config,hook,guard)
                wall_seconds=time.perf_counter()-call_started
                diagnostic_started=time.perf_counter()
                metrics={}
                if x is not None:
                    metrics=evaluate(x,problem)
                    torch.save(x.cores,args.out/f"n{n}_{method}_solution.pt")
                summary.update(metrics,n=n,d=args.d,method=method,returned_solution=x is not None,
                    final_rank=None if x is None else max(x.ranks),
                    diagnostic_seconds=time.perf_counter()-diagnostic_started,
                    assembly_seconds=assembly_seconds,measured_call_wall_seconds=wall_seconds,
                    input_problem_unchanged=input_digest(problem)==digest)
                rho=metrics.get("constrained_relative_residual")
                err=metrics.get("actual_relative_drazin_error")
                summary["target_met"]=None if rho is None else rho<=config["target"]
                summary["solution_target_met"]=None if err is None else err<=config["target"]
                summary=finite(summary)
                write_json(args.out/f"n{n}_{method}.json",dict(summary=summary,history=finite(history)))
                records.append(summary)
                write_json(args.out/"summary.json",records)
                print(json.dumps(dict(stage="finished",**summary),ensure_ascii=False),flush=True)
                if not summary["input_problem_unchanged"]:
                    raise RuntimeError("Solver mutated shared input problem")
                del x,history
                gc.collect()
            del problem
            gc.collect()
    write_json(args.out/"completed.json",dict(completed=True,records=len(records),
        sources_unchanged=all(sha(ROOT/rel)==h for rel,h in source_hashes.items())))

if __name__=="__main__":
    main()
