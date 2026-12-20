"""Neumann n**d comparison against the unchanged original Figure-4 solver."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
DEFAULT_BACKEND = (Path(__file__).resolve().parents[1] / 'pytorch_version')
sys.path.insert(0, str(DEFAULT_BACKEND))
import runtime_setup
import numpy as np
import scipy.linalg
import torch
from threadpoolctl import threadpool_limits
from solver import Config, solve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", type=Path, default=(Path(__file__).resolve().parents[1] / 'pytorch_version'))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--methods", nargs="+", choices=["original", "sketched", "matched_full", "sketched_original_delta"], default=["original", "sketched"])
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--d", type=int, default=6)
    p.add_argument("--problem-seed", type=int, default=20260906)
    p.add_argument("--seeds", type=int, nargs="+", default=[17,29,43])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--maxit", type=int, default=200)
    p.add_argument("--original-maxit", type=int, default=300)
    p.add_argument("--restart", type=int, default=25)
    p.add_argument("--round-eps", type=float, default=3e-8)
    p.add_argument("--projected-tol", type=float, default=3e-6)
    p.add_argument("--target", type=float, default=1e-7)
    p.add_argument("--stta-rank", type=int, default=50)
    p.add_argument("--max-seconds", type=float, default=600)
    p.add_argument("--check-every", type=int, default=0)
    args=p.parse_args()
    sys.path.insert(0,str(args.backend.resolve()))
    import tt_core as core
    from run import load_experiments
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        engine=load_experiments(threads=args.threads)
        setup=time.perf_counter()
        problem=engine.make_problem_nd(n_mode=args.n,d=args.d,seed=args.problem_seed,max_mode=args.n-1,cp_rank=3,null_ratio=.1)
        setup=time.perf_counter()-setup
        args.output.mkdir(parents=True,exist_ok=True)
        action=lambda x: core.ttn_apply_A(x,problem,round_eps=None)
        project=lambda x: core.ttn_zero_mean_projection(x,problem['q0'])[0]
        files=[Path(__file__),Path(__file__).with_name('solver.py'),args.backend/'tt_core.py',args.backend/'backend_cells.json',args.backend/'notebook_optimization_adapter.py',Path(__file__).resolve().parents[1]/'sgmres_fourway_20261015'/'source_stta.py']
        env=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),threads=args.threads,
                 engine_hash=engine.ENGINE_SOURCE_SHA256,problem=problem['metadata'],problem_setup_seconds_excluded=setup,
                 source_sha256={str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                 executable=sys.executable,argv=sys.argv,PID=os.getpid())
        (args.output/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf8')
        # Warm-up only basic shared kernels, not a separately tuned solver.
        for _ in range(2):
            core.ttn_norm(core.ttn_round(action(problem['b']),1e-8))
        cases=[(method,seed) for seed in args.seeds for method in args.methods]
        random.Random(20261016).shuffle(cases)
        for method,seed in cases:
            name=f'{method}__seed{seed}'
            if (args.output/(name+'.json')).exists():
                raise FileExistsError('Refusing to overwrite existing result '+name)
            print('START '+name,flush=True)
            stamp=time.perf_counter()
            if method=='original':
                result=engine.figure4_solve(problem,method='tt_dgmres',delta=1e-5,epsilon=args.target,restart=args.restart,
                      max_corrections=args.original_maxit,stop_on_tolerance=True,out=None,verbose=True,
                      tt_combine_strategy='budgeted',combine_budget_fraction=.1,
                      orth_round_every=2,tt_fast_kernels=True)
                x=result['final']
                raw=result['summary']
                verification_start=time.perf_counter()
                r=core.ttn_axpy(problem['b'],action(x),-1,eps=None)
                nz=core.ttn_norm(action(r)); nx=core.ttn_norm(x)
                eta=nz/(nx+problem['Ab_norm'])
                forward=core.ttn_norm(core.ttn_axpy(x,problem['xstar'],-1,eps=None))/core.ttn_norm(problem['xstar'])
                leakage=abs(core.ttn_inner(problem['q0'],x))/max(nx,1e-300)
                verify=time.perf_counter()-verification_start
                summary=dict(method='original_TT_DGMRES',seed=seed,status=raw['status'],iterations=raw['completed_corrections'],
                             eta=eta,target_met=bool(np.isfinite(eta) and eta<=args.target),forward_error=forward,
                             transformed_relative_residual=nz/problem['Ab_norm'],ordinary_relative_residual=core.ttn_norm(r)/problem['b_norm'],
                             relative_target_space_leakage=leakage,total_seconds=raw['wall_seconds_including_diagnostics']+verify,
                             independent_final_verification_seconds=verify,original_summary=raw,solution_ranks=list(x.ranks),
                             peak_basis_rank=max((row['last_basis_max_rank'] for row in result['history'] if 'last_basis_max_rank' in row), default=None),
                             target_eta=args.target)
                result=dict(solution=x,history=result['history'],summary=summary)
            else:
                cfg=Config(maxit=args.maxit,sketch_rows=2*args.maxit,local_window=0 if method=='matched_full' else 1,
                           round_eps=1e-5 if method=='sketched_original_delta' else args.round_eps,
                           projected_tol=args.projected_tol,target_eta=args.target,stta_rank=args.stta_rank,seed=seed,
                           max_seconds=args.max_seconds,check_every=args.check_every)
                result=solve(core,action,problem['b'],cfg,project=project,reference=problem['xstar'])
                result['summary']['variant']=method
            result['summary']['problem']=problem['metadata']
            result['summary']['problem_seed']=args.problem_seed
            result['summary']['measurement_wall_seconds']=time.perf_counter()-stamp
            payload=dict(summary=result['summary'],history=result['history'])
            (args.output/(name+'.json')).write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf8')
            torch.save([c.detach().clone() for c in result['solution'].cores],args.output/(name+'_solution.pt'))
            rows=result['history']
            if rows:
                fields=list(dict.fromkeys(k for row in rows for k in row))
                with (args.output/(name+'_history.csv')).open('w',newline='',encoding='utf8') as f:
                    writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
            print(json.dumps({k:result['summary'].get(k) for k in ('method','variant','status','iterations','eta','target_met','forward_error','total_seconds','solution_ranks')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
