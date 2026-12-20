"""Ordinary full-vector DGMRES versus ell=1 randomized TT-DGMRES.

Both actual transformed backward error and manufactured-solution error must
reach the target. No full system matrix is built. Ordinary DGMRES genuinely
stores full vectors and an in-memory full-vector Arnoldi basis.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neumann_papertruncation_20261024.shared import core, torch, np
from experiments.neumann_papertruncation_20261024.problem import build_problem, evaluate
from experiments.neumann_papertruncation_20261024.neumann_kernels import structured_action
from experiments.neumann_pair_accuracy_20261026.run import finite, write, sha, input_digest, NoReference
from experiments.neumann_pair_accuracy_20261026.sketched_solver import solve as solve_random
from experiments.neumann_dense_pair_20261026.dense_solver import solve as solve_dense
from experiments.neumann_dense_pair_20261026.dense_problem import build_dense_view, evaluate_dense
from threadpoolctl import threadpool_limits
import psutil


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n",type=int,default=12)
    ap.add_argument("--d",type=int,default=6)
    ap.add_argument("--maxit",type=int,default=200)
    ap.add_argument("--rows",type=int,default=400)
    ap.add_argument("--rank-cap",type=int,default=64)
    ap.add_argument("--round-eps",type=float,default=1e-12)
    ap.add_argument("--model-tol",type=float,default=1e-12)
    ap.add_argument("--target",type=float,default=1e-8)
    ap.add_argument("--max-seconds",type=float,default=600.)
    ap.add_argument("--workspace-mib",type=int,default=1536)
    ap.add_argument("--basis-mib",type=int,default=3072)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--checkpoints",type=int,nargs="+",
                    default=[1,2,4,8,16,24,32,48,64,80,96,112,128,160,200])
    ap.add_argument("--methods",nargs="+",choices=["dgmres","sdgmres"],default=["dgmres","sdgmres"])
    ap.add_argument("--label",default="Neumann 12^6 ordinary DGMRES versus randomized TT-DGMRES")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.rows<args.maxit or args.rows%8:
        raise ValueError("Fixed sketch rows must be divisible by 8 and >= maxit")
    if args.out.exists():
        raise FileExistsError("Use a fresh output directory")
    args.out.mkdir(parents=True)
    config=dict(maxit=args.maxit,rows=args.rows,block_rank=8,seed=args.seed,
        rank_cap=min(args.rank_cap,1000),basis_cap=min(args.rank_cap,1000),
        round_eps=args.round_eps,update_round_eps=args.round_eps,
        stop_tol=args.model_tol,target=args.target,max_seconds=args.max_seconds,
        workspace_mib=args.workspace_mib,max_basis_bytes=args.basis_mib*1024**2,
        sketch_workspace_bytes=64*1024**2,checkpoints=sorted(set(args.checkpoints+[args.maxit])),
        native_monitor_gap=10)
    dependencies=["experiments/neumann_dense_pair_20261026/"+name
                  for name in ("run.py","dense_solver.py","dense_problem.py")]
    dependencies += ["experiments/neumann_pair_accuracy_20261026/"+name
                     for name in ("run.py","full_solver.py","sketched_solver.py")]
    dependencies += ["experiments/neumann_papertruncation_20261024/"+name
                     for name in ("shared.py","problem.py","neumann_kernels.py","sparse_fused.py")]
    dependencies += ["experiments/paper_figure5_python_sourceport_20261024/"+name
                     for name in ("source_tt.py","source_algorithms.py","amen_source.py")]
    dependencies += ["experiments/sketch_scaling_20261018/bounded_sketches.py",
        "experiments/sketch_comparison_20261018/sketches.py",
        "experiments/ttstack_paper_sync_20261018/fused_sketch.py"]
    hashes={relative:sha(ROOT/relative) for relative in dependencies}
    for relative in dependencies:
        dest=args.out/"source_snapshot"/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/relative,dest)
    manifest=dict(label=args.label,n=args.n,d=args.d,N=args.n**args.d,
        methods=args.methods,config=config,target=args.target,threads=1,dtype="float64",
        source_sha256=hashes,platform=platform.platform(),
        primary_metrics=["spectral_backward_error","actual_relative_drazin_error"],
        backward_error_definition="||A(b-Ax)||/(||A||_2^2 ||x||+||Ab||)",
        solution_error_definition="||x-A^D b||/||A^D b||",
        stopping="external benchmark observer: BOTH actual metrics <= target; native model only triggers a check",
        reference_use="manufactured input and benchmark observer only; never directions or weights",
        timing="cumulative measured wall including checkpoint recovery, metrics, prior logs and solution saving; timestamp precedes own JSON/log emission; input construction excluded and reported separately",
        comparison_scope="single seed and continuous monitored solve per method; no statistical speed claim",
        preconditioner=None,restarts=0,whitening=False,operator_power_cache=False,
        adaptive_truncation=False,random_orthogonalization="ell=1",
        baseline_orthogonalization="full-vector MGS with DGKS conditional second pass",
        baseline_representation="ordinary float64 length-N arrays and in-memory full Arnoldi basis; NO TT",
        random_representation="TT cores; ordinary local TT-round and fixed STTA recovery",
        global_matrix_formed=False,dense_global_vectors_in_baseline=True,
        dense_basis_storage="RAM only, no deliberate disk spill or memory-mapped basis",
        resource_policy="dynamic full-vector basis allocation, budget and available-memory guard; resource stop is not mathematical nonconvergence")
    write(args.out/"manifest.json",manifest)
    rows=[]
    summaries=[]
    with threadpool_limits(limits=1):
        at=time.perf_counter()
        p=build_problem(args.n,d=args.d)
        p["action"]=lambda x:structured_action(p,x)
        assembly_seconds=time.perf_counter()-at
        digest=input_digest(p)
        write(args.out/"problem.json",dict(p["metadata"],input_sha256=digest,assembly_seconds=assembly_seconds))
        torch.save({name:p[name].cores for name in ("b","q","reference")},args.out/"tt_inputs.pt")
        solver_tt=NoReference({k:v for k,v in p.items() if k not in ("q","reference")})
        for method in args.methods:
            gc.collect()
            dense=None
            dense_input_sha256=None
            method_config=dict(config)
            representation_setup_seconds=0.
            if method=="dgmres":
                method_config["dgks_reorthogonalize"]=True
                method_config["orthogonalization"]="full_MGS_DGKS"
                at=time.perf_counter()
                dense=build_dense_view(p)
                dense_input_sha256=hashlib.sha256(dense["b"].tobytes()).hexdigest()
                dense["b"].flags.writeable=False
                representation_setup_seconds=time.perf_counter()-at
                available=int(psutil.virtual_memory().available)
                # Leave room for observer and stencil temporaries plus a desktop reserve.
                method_config["max_basis_bytes"]=min(config["max_basis_bytes"],max(0,available-768*1024**2))
                method_config["memory_reserve_bytes"]=512*1024**2
                if method_config["max_basis_bytes"]<3*dense["b"].nbytes:
                    raise MemoryError("Too little RAM for even the first ordinary DGMRES steps")
                solver_input=NoReference({key:dense[key] for key in ("b","action","index")})
            else:
                method_config["orthogonalization"]="ell=1"
                solver_input=solver_tt
            checkpoint_dir=args.out/(method+"_checkpoints")
            checkpoint_dir.mkdir()
            observer_seconds=0.
            last_candidate_id=None
            method_rows=[]
            start=time.perf_counter()

            def guard(phase,amount):
                available=int(psutil.virtual_memory().available)
                if method=="dgmres":
                    allowed=max(0,available-512*1024**2)
                else:
                    allowed=min(args.workspace_mib*1024**2,.75*available)
                if amount>allowed:
                    raise MemoryError(f"{phase}: additional {amount/1024**2:.1f} MiB exceeds available budget {allowed/1024**2:.1f} MiB")

            def monitor(x,state):
                nonlocal observer_seconds,last_candidate_id
                at=time.perf_counter()
                metrics=evaluate_dense(x,dense) if method=="dgmres" else evaluate(x,p)
                k=int(state.get("correction_dimension",state.get("iteration",0)))
                both=metrics["spectral_backward_error"]<=args.target and metrics["actual_relative_drazin_error"]<=args.target
                saved=checkpoint_dir/f"k{k:05d}_{len(method_rows):03d}"
                if method=="dgmres":
                    saved=saved.with_suffix(".npy")
                    np.save(saved,x,allow_pickle=False)
                    solution_rank=None
                else:
                    saved=saved.with_suffix(".pt")
                    torch.save(x.cores,saved)
                    solution_rank=max(x.ranks)
                row=finite(dict(state,**metrics,method=method,iteration=k,
                    both_targets_met=both,backward_target_met=metrics["spectral_backward_error"]<=args.target,
                    solution_target_met=metrics["actual_relative_drazin_error"]<=args.target,
                    solution_path=str(saved.resolve()),solution_rank=solution_rank,
                    wall_seconds=time.perf_counter()-start))
                rows.append(row)
                method_rows.append(row)
                write(args.out/"trajectory.json",rows)
                print(json.dumps(dict(event="checkpoint",method=method,k=k,
                    eta=metrics["spectral_backward_error"],eD=metrics["actual_relative_drazin_error"],
                    both=both,seconds=row["wall_seconds"])),flush=True)
                last_candidate_id=id(x)
                observer_seconds+=time.perf_counter()-at
                return both

            def hook(row):
                with (args.out/(method+"_native.jsonl")).open("a",encoding="utf-8") as f:
                    f.write(json.dumps(finite(row),ensure_ascii=False)+"\n")
                k=row.get("correction_dimension",row.get("iteration",0))
                if int(k)%10==0:
                    print(json.dumps(dict(event="native_progress",method=method,**finite(row)),ensure_ascii=False),flush=True)

            print(json.dumps(dict(event="start",method=method,n=args.n,d=args.d,config=method_config,
                representation_setup_seconds=representation_setup_seconds)),flush=True)
            if method=="dgmres":
                x,history,summary=solve_dense(solver_input,method_config,hook=hook,guard=guard,monitor=monitor)
            else:
                x,history,summary=solve_random(solver_input,method_config,args.out/(method+"_samples"),
                    hook=hook,guard=guard,monitor=monitor)
            if x is not None and last_candidate_id!=id(x):
                k=summary.get("returned_correction_dimension",summary.get("returned_iteration",summary.get("iterations",0)))
                monitor(x,dict(correction_dimension=k,phase="returned_final",native_status=summary["status"]))
            elapsed=time.perf_counter()-start
            metrics={key:method_rows[-1][key] for key in (
                "spectral_backward_error","actual_relative_drazin_error","transformed_relative_residual",
                "constrained_relative_residual","relative_nullspace_component")} if x is not None and method_rows else {}
            summary.update(method=method,algorithm_seconds=elapsed,metrics=metrics,
                observer_seconds=observer_seconds,n=args.n,d=args.d,N=args.n**args.d,
                both_targets_met=bool(method_rows and x is not None and method_rows[-1]["both_targets_met"]),
                first_target_checkpoint=next((r["iteration"] for r in method_rows if r["both_targets_met"]),None),
                first_target_seconds=next((r["wall_seconds"] for r in method_rows if r["both_targets_met"]),None),
                input_problem_unchanged=input_digest(p)==digest,returned_solution=x is not None,
                representation_setup_seconds=representation_setup_seconds,config=method_config,
                timing=manifest["timing"],reference_used_for_benchmark_stopping=True,
                reference_used_for_directions=False)
            if method=="dgmres":
                summary["dense_rhs_sha256"]=dense_input_sha256
                summary["dense_rhs_unchanged"]=(hashlib.sha256(dense["b"].tobytes()).hexdigest()==dense_input_sha256)
                summary["input_problem_unchanged"] &= summary["dense_rhs_unchanged"]
            write(args.out/(method+".json"),dict(summary=summary,history=history))
            summaries.append(finite(summary))
            write(args.out/"summary.json",summaries)
            print(json.dumps(finite(dict(event="finished",**summary)),ensure_ascii=False),flush=True)
            if not summary["input_problem_unchanged"]:
                raise RuntimeError("Solver mutated original input")
            del x,history,solver_input,dense
            gc.collect()
    write(args.out/"completed.json",dict(completed=True,records=len(summaries),
        sources_unchanged=all(sha(ROOT/rel)==h for rel,h in hashes.items()),
        both_methods_achieved=all(s["both_targets_met"] for s in summaries),trajectory_points=len(rows)))


if __name__=="__main__":
    main()
