"""Run the original Drazin-Chebyshev recurrence adapted to TT arithmetic."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT/"experiments/neumann_papertruncation_20261024"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OLD))
from shared import core, torch, np, SOURCE, write_json
from problem import build_problem, evaluate
from neumann_kernels import structured_action
from experiments.neumann_dca_comparison_20261025.dca_solver import solve
import psutil
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    if isinstance(value, dict):
        return {str(k):finite(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return [finite(v) for v in value]
    if isinstance(value, (np.integer,np.floating)):
        value = value.item()
    if isinstance(value,float) and not math.isfinite(value):
        return None
    return value


def input_digest(problem):
    h = hashlib.sha256()
    for name in ("b","q","reference"):
        for g in problem[name].cores:
            h.update(g.numpy().tobytes())
    for g in problem["operator_cores"]:
        h.update(g.numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n",type=int,nargs="+",default=[128,256,512,1024])
    ap.add_argument("--d",type=int,default=5)
    ap.add_argument("--maxit",type=int,default=50000)
    ap.add_argument("--max-seconds",type=float,default=1800.)
    ap.add_argument("--round-eps",type=float,default=1e-10)
    ap.add_argument("--rank-cap",type=int,default=30)
    ap.add_argument("--check-every",type=int,default=20)
    ap.add_argument("--workspace-mib",type=int,default=1536)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new output directory")
    args.out.mkdir(parents=True)
    config=dict(maxit=args.maxit,max_seconds=args.max_seconds,
        round_eps=args.round_eps,rank_cap=args.rank_cap,basis_cap=args.rank_cap,
        check_every=args.check_every,stop_tol=1e-9,target=1e-8,
        workspace_mib=args.workspace_mib,index=1)
    dependencies=[HERE/"run.py",HERE/"dca_solver.py",OLD/"shared.py",OLD/"problem.py",
        OLD/"neumann_kernels.py",SOURCE/"source_tt.py",SOURCE/"source_algorithms.py",
        SOURCE/"amen_source.py"]
    source_hashes={str(p.relative_to(ROOT)).replace("\\","/"):sha(p) for p in dependencies}
    for rel in source_hashes:
        dest=args.out/"source_snapshot"/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,dest)
    paper=ROOT/"tmp/dca_paper_20261025.pdf"
    shutil.copy2(paper,args.out/"DCA_original_paper.pdf")
    write_json(args.out/"manifest.json",dict(grid=args.n,d=args.d,methods=["dca"],
        config=config,problem_seed=2026,reference_terms=3,null_component=.1,diffusion=1.,
        dtype="float64",threads=1,preconditioner=None,
        method="Sidi-Kanevsky Drazin-Chebyshev Acceleration, Algorithm4.1, a=1",
        paper=dict(title="Orthogonal polynomials and semi-iterative methods for the Drazin-inverse solution of singular linear systems",
            authors=["Avram Sidi","Yuliya Kanevsky"],year=2003,doi="10.1007/s002110100379",
            algorithm="4.1",printed_page=575,pdf_sha256=sha(paper)),
        problem_definition="original inconsistent Neumann A,b; x0=0; no SPD reformulation or known-nullspace projection",
        spectral_information="exact smallest positive and largest eigenvalue formulas for the original path-Neumann operator; no reference used",
        primary_comparison="previous unpreconditioned TT-sDGMRES ell1, maxit200, rows400, eps1e-10, cap30",
        supplementary_comparison="previous exponential-preconditioned TT-sDGMRES, separately labeled",
        target_definition="rho_G=norm((A+q*qT)x-(b-q*(qT*b)))/norm(b-q*(qT*b)) <= 1e-8",
        diagnostic_policy="rho_G, reference error and null component only after solve; DCA internal stop uses actual A-transformed relative residual at configured checks",
        timing="includes recurrence, TT-round, all native convergence checks and logging; excludes shared assembly, final independent diagnostics and saving returned solution",
        truncation="ordinary deterministic source TT-round after recurrence expressions and solution updates; configured rank cap, no STTA",
        native_stops_differ="DCA true transformed residual checks; TT-sDGMRES sketched transformed residual; common final rho_G target",
        platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,
        source_sha256=source_hashes))
    records=[]
    with threadpool_limits(limits=1):
        for n in args.n:
            print(json.dumps(dict(stage="assembly",n=n,d=args.d)),flush=True)
            began=time.perf_counter()
            problem=build_problem(n,d=args.d)
            problem["action"]=lambda x:structured_action(problem,x)
            assembly=time.perf_counter()-began
            digest=input_digest(problem)
            write_json(args.out/f"n{n}_problem.json",dict(problem["metadata"],
                input_sha256=digest,assembly_seconds=assembly))
            torch.save({name:problem[name].cores for name in ("b","q","reference")},
                args.out/f"n{n}_inputs.pt")
            log=args.out/f"n{n}_dca_live.jsonl"
            def hook(row):
                row=finite(row)
                with log.open("a",encoding="utf-8") as f:
                    f.write(json.dumps(row,ensure_ascii=False)+"\n")
                print(json.dumps(dict(n=n,method="dca",**row),ensure_ascii=False),flush=True)
            def guard(phase,estimated_bytes):
                budget=min(args.workspace_mib*1024**2,.8*psutil.virtual_memory().available)
                if estimated_bytes>budget:
                    raise MemoryError(f"{phase}: predicted additional workspace {estimated_bytes/1024**2:.1f} MiB exceeds budget {budget/1024**2:.1f} MiB")
            print(json.dumps(dict(stage="solve",n=n,method="dca")),flush=True)
            started=time.perf_counter()
            x,history,summary=solve(problem,config,hook=hook,guard=guard)
            call_seconds=time.perf_counter()-started
            diagnose=time.perf_counter()
            metrics={}
            if x is not None:
                metrics=evaluate(x,problem)
                torch.save(x.cores,args.out/f"n{n}_dca_solution.pt")
            summary.update(metrics,n=n,d=args.d,method="dca",returned_solution=x is not None,
                final_rank=None if x is None else max(x.ranks),assembly_seconds=assembly,
                diagnostic_seconds=time.perf_counter()-diagnose,measured_call_wall_seconds=call_seconds,
                input_problem_unchanged=input_digest(problem)==digest)
            rho=metrics.get("constrained_relative_residual")
            err=metrics.get("actual_relative_drazin_error")
            summary["target_met"]=None if rho is None else rho<=config["target"]
            summary["solution_target_met"]=None if err is None else err<=config["target"]
            summary=finite(summary)
            write_json(args.out/f"n{n}_dca.json",dict(summary=summary,history=finite(history)))
            records.append(summary)
            write_json(args.out/"summary.json",records)
            print(json.dumps(dict(stage="finished",**summary),ensure_ascii=False),flush=True)
            if not summary["input_problem_unchanged"]:
                raise RuntimeError("DCA mutated shared input problem")
            del x,history,problem
            gc.collect()
    write_json(args.out/"completed.json",dict(completed=True,records=len(records),
        sources_unchanged=all(sha(ROOT/rel)==h for rel,h in source_hashes.items())))


if __name__=="__main__":
    main()
