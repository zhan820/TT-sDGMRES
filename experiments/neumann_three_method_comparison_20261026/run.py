"""Matched Neumann comparison: TT-DCA, full TT-DGMRES, ell=1 TT-sDGMRES."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/"experiments/neumann_papertruncation_20261024"
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(OLD))
from shared import core,torch,np,SOURCE,write_json
from problem import build_problem,evaluate
from neumann_kernels import structured_action
from experiments.neumann_dca_comparison_20261025.dca_solver import solve as solve_dca
from experiments.neumann_papertruncation_20261024.solver import solve as solve_sketched
from experiments.neumann_three_method_comparison_20261026.baseline import solve as solve_baseline
from threadpoolctl import threadpool_limits
import psutil

HERE=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    if isinstance(value,dict):
        return {str(k):finite(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return [finite(v) for v in value]
    if isinstance(value,(np.integer,np.floating)):
        value=value.item()
    if isinstance(value,float) and not math.isfinite(value):
        return None
    return value


def input_digest(problem):
    h=hashlib.sha256()
    for name in ("b","q","reference"):
        for g in problem[name].cores:
            h.update(g.numpy().tobytes())
    for g in problem["operator_cores"]:
        h.update(g.numpy().tobytes())
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n",type=int,nargs="+",default=[128,256,512,1024])
    ap.add_argument("--d",type=int,default=5)
    ap.add_argument("--methods",nargs="+",choices=["dca","tt_dgmres","sdgmres"],
                    default=["dca","tt_dgmres","sdgmres"])
    ap.add_argument("--dca-maxit",type=int,default=50000)
    ap.add_argument("--krylov-maxit",type=int,default=200)
    ap.add_argument("--sketch-rows",type=int,default=400)
    ap.add_argument("--max-seconds",type=float,default=1800.)
    ap.add_argument("--workspace-mib",type=int,default=1536)
    ap.add_argument("--basis-mib",type=int,default=768)
    ap.add_argument("--round-eps",type=float,default=1e-10)
    ap.add_argument("--rank-cap",type=int,default=30)
    ap.add_argument("--dca-check-every",type=int,default=20)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new output directory; preserve all old measurements")
    args.out.mkdir(parents=True)
    cap=min(1000,args.rank_cap)
    cfg=dict(maxit=args.krylov_maxit,rows=args.sketch_rows,block_rank=8,seed=args.seed,
        round_eps=args.round_eps,rank_cap=cap,basis_cap=cap,stop_tol=1e-9,target=1e-8,
        max_seconds=args.max_seconds,workspace_mib=args.workspace_mib,
        basis_mib=args.basis_mib,max_basis_bytes=args.basis_mib*1024**2,
        sketch_workspace_bytes=64*1024**2,check_every=args.dca_check_every)
    dca_cfg=dict(cfg,maxit=args.dca_maxit)
    dependencies=[HERE/"run.py",HERE/"baseline.py",OLD/"shared.py",OLD/"problem.py",
        OLD/"neumann_kernels.py",OLD/"solver.py",OLD/"sparse_fused.py",
        ROOT/"experiments/neumann_dca_comparison_20261025/dca_solver.py",
        SOURCE/"source_tt.py",SOURCE/"source_algorithms.py",SOURCE/"amen_source.py",
        ROOT/"experiments/sketch_scaling_20261018/bounded_sketches.py",
        ROOT/"experiments/sketch_comparison_20261018/sketches.py",
        ROOT/"experiments/ttstack_paper_sync_20261018/fused_sketch.py"]
    hashes={str(p.relative_to(ROOT)).replace("\\","/"):sha(p) for p in dependencies}
    for relative in hashes:
        dest=args.out/"source_snapshot"/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/relative,dest)
    paper=ROOT/"tmp/dca_paper_20261025.pdf"
    shutil.copy2(paper,args.out/"DCA_original_paper.pdf")
    write_json(args.out/"manifest.json",dict(grid=args.n,d=args.d,methods=args.methods,
        config=cfg,dca_config=dca_cfg,dtype="float64",threads=1,
        problem_seed=2026,reference_terms=3,null_component=.1,
        problem="original singular inconsistent Neumann A,b, index1, x0=0; no SPD reformulation",
        target_definition="rho_G=||(A+qqT)x-(b-q(qTb))||/||b-q(qTb)|| <= 1e-8",
        solution_metric="||x-A^D b||/||A^D b||; reference is used only after solve",
        backward_error="||A(b-Ax)||/(||A||_2^2 ||x||+||Ab||)",
        dca="original Algorithm4.1 a1; exact nonzero spectral interval; short recurrence; ordinary TT-round",
        tt_dgmres="full MGS; manuscript Hessenberg-product small least-squares model; sequential ordinary TT-round final update",
        sdgmres="ell1; fixed orthogonal TTStack; explicit SA^2 V least-squares; ordinary local TT-round; fixed STTA final recovery",
        preconditioner=None,restarts=0,whitening=False,operator_power_cache=False,
        adaptive_truncation=False,rank_cap_note="cap can override requested eps; 30 matches current comparison, CLI permits at most1000",
        native_stops=dict(dca="actual A-transformed relative residual checked every configured updates",
            tt_dgmres="Hessenberg-product model relative residual",sdgmres="sketched A-transformed relative residual"),
        timing="includes native checks, TT operations, logs and final reconstruction; excludes shared assembly, external final diagnostics and saving output solution",
        comparison_note="iteration counts have different meanings; runtime and final actual precision are primary; no equal-accuracy speedups for failed targets",
        source_sha256=hashes,dca_paper_sha256=sha(paper),platform=platform.platform(),
        torch=torch.__version__,numpy=np.__version__))
    records=[]
    with threadpool_limits(limits=1):
        for n in args.n:
            print(json.dumps(dict(stage="assembly",n=n,d=args.d)),flush=True)
            at=time.perf_counter()
            problem=build_problem(n,d=args.d)
            problem["action"]=lambda x:structured_action(problem,x)
            assembly=time.perf_counter()-at
            digest=input_digest(problem)
            write_json(args.out/f"n{n}_problem.json",dict(problem["metadata"],input_sha256=digest,
                assembly_seconds=assembly))
            torch.save({name:problem[name].cores for name in ("b","q","reference")},
                       args.out/f"n{n}_inputs.pt")
            for method in args.methods:
                gc.collect()
                log=args.out/f"n{n}_{method}_live.jsonl"
                def hook(row):
                    row=finite(row)
                    with log.open("a",encoding="utf-8") as stream:
                        stream.write(json.dumps(row,ensure_ascii=False)+"\n")
                    print(json.dumps(dict(n=n,method=method,**row),ensure_ascii=False),flush=True)
                def guard(phase,estimated_bytes):
                    allowed=min(args.workspace_mib*1024**2,.8*psutil.virtual_memory().available)
                    if estimated_bytes>allowed:
                        raise MemoryError(f"{phase}: predicted additional workspace {estimated_bytes/1024**2:.1f} MiB exceeds budget {allowed/1024**2:.1f} MiB")
                print(json.dumps(dict(stage="solve",n=n,method=method)),flush=True)
                at=time.perf_counter()
                if method=="dca":
                    x,history,summary=solve_dca(problem,dca_cfg,hook=hook,guard=guard)
                elif method=="tt_dgmres":
                    x,history,summary=solve_baseline(problem,cfg,hook=hook,guard=guard)
                else:
                    x,history,summary=solve_sketched(problem,cfg,args.out/f"n{n}_sample_cache",hook,guard)
                call_seconds=time.perf_counter()-at
                at=time.perf_counter()
                metrics={}
                if x is not None:
                    metrics=evaluate(x,problem)
                    torch.save(x.cores,args.out/f"n{n}_{method}_solution.pt")
                summary.update(metrics,n=n,d=args.d,method=method,returned_solution=x is not None,
                    final_rank=None if x is None else max(x.ranks),assembly_seconds=assembly,
                    diagnostic_seconds=time.perf_counter()-at,measured_call_wall_seconds=call_seconds,
                    input_problem_unchanged=input_digest(problem)==digest)
                rho=metrics.get("constrained_relative_residual")
                err=metrics.get("actual_relative_drazin_error")
                summary["target_met"]=None if rho is None else rho<=cfg["target"]
                summary["solution_target_met"]=None if err is None else err<=cfg["target"]
                summary=finite(summary)
                write_json(args.out/f"n{n}_{method}.json",dict(summary=summary,history=finite(history)))
                records.append(summary)
                write_json(args.out/"summary.json",records)
                print(json.dumps(dict(stage="finished",**summary),ensure_ascii=False),flush=True)
                if not summary["input_problem_unchanged"]:
                    raise RuntimeError("Solver changed shared original input")
                del x,history
                gc.collect()
            del problem
            gc.collect()
    write_json(args.out/"completed.json",dict(completed=True,records=len(records),
        sources_unchanged=all(sha(ROOT/rel)==h for rel,h in hashes.items())))


if __name__=="__main__":
    main()
