"""Experiments 3 and 5: frozen protocols, isolated runs, verified L4."""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
SOURCE_NAMES=['solver.py','tt_ops.py','neumann_problem.py','problems.py',
              'gap_diagnostics.py','run_experiment.py','plot_results.py','README.md','THEORY.md']
METHODS=['tt_dgmres','tt_sdgmres_full','tt_sdgmres']
BASE=dict(m=30,max_cycles=12,tol=1e-8,eps_basis=1e-12,eps_solution=1e-12,
          eps_initial=1e-14,window=2,sketch_rows=256,sketch_rank=16,time_limit_seconds=900)


def write_json(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def clean(value):
    if isinstance(value,float) and not math.isfinite(value): return None
    if isinstance(value,dict): return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean(v) for v in value]
    return value


def case_id(case):
    return hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()[:16]


def plan(smoke=False):
    ab=[dict(case_id='N8d4',family='neumann',n=8,order=4,index=1,N=8**4),
        dict(case_id='N8d5',family='neumann',n=8,order=5,index=1,N=8**5),
        dict(case_id='J8d3a2',family='jordan',n=8,order=3,index=2,N=5*8**3)]
    gap=[dict(case_id='N8d3a1',family='neumann',n=8,order=3,index=1,N=8**3),
         dict(case_id='J6d3a2',family='jordan',n=6,order=3,index=2,N=5*6**3),
         dict(case_id='J6d3a3',family='jordan',n=6,order=3,index=3,N=5*6**3)]
    cases=[]
    if smoke:
        for method in METHODS:
            c=dict(case_id='check_N4d3',family='neumann',n=4,order=3,index=1,N=64,
                   experiment='ablation',phase='smoke',method=method,seed=0,repeat=0)
            c['config']=dict(BASE,m=12,max_cycles=8,tol=1e-7,sketch_rows=64,sketch_rank=8,
                             profile=True,seed=0)
            cases.append(c)
        for a in (1,2,3):
            c=dict(case_id='check_gap_a'+str(a),family='neumann' if a==1 else 'jordan',
                   n=3,order=2,index=a,N=9 if a==1 else 45,experiment='gap',phase='smoke',
                   method='tt_sdgmres',seed=0,repeat=0)
            c['config']=dict(BASE,m=4,max_cycles=1,tol=1e-14,eps_basis=1e-4,eps_solution=1e-4,
                             sketch_rows=32,sketch_rank=4,seed=0)
            cases.append(c)
    else:
        for case in ab:
            for method in METHODS:
                trials=[(0,r) for r in range(3)]
                if method!='tt_dgmres': trials += [(1,0),(2,0)]
                for seed,repeat in trials:
                    cases.append(dict(case,experiment='ablation',phase='timing',method=method,
                                      seed=seed,repeat=repeat,config=dict(BASE,seed=seed)))
        random.Random(8675309).shuffle(cases)
        for case in ab:
            for method in METHODS:
                cases.append(dict(case,experiment='ablation',phase='profile',method=method,
                                  seed=0,repeat=0,config=dict(BASE,seed=0,profile=True)))
        for case in gap:
            for method in ('tt_dgmres','tt_sdgmres'):
                for eps in (1e-4,1e-6,1e-8,1e-10):
                    cases.append(dict(case,experiment='gap',phase='diagnostic',method=method,
                        seed=0,repeat=0,config=dict(BASE,m=16,max_cycles=1,tol=1e-14,
                            seed=0,eps_basis=eps,eps_solution=eps)))
    return dict(protocol='ablation_gap_fixed_protocol',formal=not smoke,requested_gpu='L4',
                dtype='float64',cases=cases,planned_runs=len(cases),
                source_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                               for name in SOURCE_NAMES if (HERE/name).exists()})


def environment(device,expected_gpu):
    import torch
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    e=dict(device=device,python=platform.python_version(),torch=str(torch.__version__),
           cuda=torch.version.cuda,threads=2)
    if device=='cuda':
        if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU is required.')
        e.update(actual_gpu=torch.cuda.get_device_name(),
                 gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory)
        if expected_gpu!='L4' or 'L4' not in e['actual_gpu'].split():
            raise RuntimeError('This notebook requires NVIDIA L4; received '+e['actual_gpu'])
    return e


def run_one(case,device,out,smoke=False):
    import numpy as np
    import torch
    import tt_ops as tt
    from problems import make_problem
    from solver import solve
    from gap_diagnostics import GapDiagnostics
    key=case_id(case)
    warm=make_problem(dict(family='neumann',n=4,order=3,index=1),device=device)
    solve(case['method'],warm,dict(BASE,m=3,max_cycles=1,sketch_rows=64,sketch_rank=8))
    del warm
    gc.collect()
    if device=='cuda': torch.cuda.empty_cache()
    if device=='cuda': torch.cuda.synchronize()
    start=time.perf_counter()
    problem=make_problem(case,device=device)
    if device=='cuda': torch.cuda.synchronize()
    construction=time.perf_counter()-start
    ref_cpu=[c.cpu() for c in problem.pop('x_reference_tt')]
    metadata=problem.pop('metadata')
    problem.pop('null_tt',None)
    settings=dict(case['config'])
    if case['experiment']=='gap': settings['diagnostic_callback']=GapDiagnostics(problem,max_dense_size=4096)
    if device=='cuda':
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    result=solve(case['method'],problem,settings)
    if device=='cuda': torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated() if device=='cuda' else None
    ref=[c.to(device) for c in ref_cpu]
    error=float(tt.norm(tt.add(result['solution'],ref,-1))/tt.norm(ref))
    metrics=dict(result['metrics'],true_relative_residual=result['true_relative_residual'],
                 relative_solution_error=error,peak_gpu_allocated_bytes=peak)
    row=dict(case,run_key=key,status=result['status'],converged=result['converged'],
             residual_success=result['converged'],true_relative_residual=result['true_relative_residual'],
             relative_solution_error=error,iterations=result['iterations'],cycles=result['cycles'],
             solution_arnoldi_step=result['solution_arnoldi_step'],solve_call_seconds=elapsed,
             solver_seconds=result['seconds'],construction_seconds=construction,metrics=metrics,
             history=result['history'],model_history=result['model_history'],
             gap_history=result.get('diagnostic_history',[]),problem_metadata=metadata,
             performance_timing_eligible=(not smoke and case['phase']=='timing'))
    if row['gap_history']:
        row['gap_all_bounds_valid']=all(p.get('bound_valid',False) for p in row['gap_history'])
    np.savez_compressed(out/'solutions'/(key+'.npz'),**{
        'core_'+str(i):c.cpu().numpy() for i,c in enumerate(result['solution'])})
    row=clean(row)
    write_json(out/'records'/(key+'.json'),row)
    brief={k:row[k] for k in ('experiment','phase','case_id','method','seed','repeat','status',
                              'true_relative_residual','iterations','solve_call_seconds')}
    print(json.dumps(dict(event='case_complete',**brief)),flush=True)
    if smoke:
        if case['experiment']=='ablation' and not result['converged']:
            raise AssertionError('Small correctness solve failed.')
        if case['experiment']=='gap' and not row['gap_all_bounds_valid']:
            raise AssertionError('Small gap bound check failed.')
    return row


def run(args):
    e=environment(args.device,args.expected_gpu)
    protocol=plan(args.smoke)
    out=Path(args.output or HERE/('checks_cpu' if args.smoke else 'results_L4'))
    for folder in ('records','solutions','source'): (out/folder).mkdir(parents=True,exist_ok=True)
    manifest=dict(protocol,environment=e)
    if (out/'manifest.json').exists() and json.loads((out/'manifest.json').read_text(encoding='utf-8'))!=manifest:
        raise RuntimeError('Existing results have different sources/configuration/hardware; not overwritten.')
    write_json(out/'manifest.json',manifest)
    for name in SOURCE_NAMES:
        if (HERE/name).exists(): shutil.copyfile(HERE/name,out/'source'/name)
    if args.single_case is not None:
        case=protocol['cases'][args.single_case]
        try:
            return run_one(case,args.device,out,args.smoke)
        except Exception as exc:
            import torch
            row=dict(case,run_key=case_id(case),status='cuda_out_of_memory'
                     if isinstance(exc,torch.cuda.OutOfMemoryError) else 'execution_failed',
                     error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),
                     converged=False,performance_timing_eligible=False)
            write_json(out/'records'/(case_id(case)+'.json'),row)
            print(json.dumps(dict(event='case_failed',case_id=case['case_id'],
                                 method=case['method'],status=row['status'],error=row['error'])),flush=True)
            if args.smoke: raise
            return row
    rows=[]
    for i,case in enumerate(protocol['cases']):
        key=case_id(case)
        path=out/'records'/(key+'.json')
        if path.exists():
            row=json.loads(path.read_text(encoding='utf-8'))
        else:
            print(json.dumps(dict(event='case_start',progress=f'{i+1}/{len(protocol["cases"])}',
                    **{k:case[k] for k in ('experiment','phase','case_id','method','seed','repeat')})),flush=True)
            command=[sys.executable,str(Path(__file__).resolve()),'--smoke' if args.smoke else '--run',
                     '--device',args.device,'--expected-gpu',args.expected_gpu or 'L4',
                     '--output',str(out),'--single-case',str(i)]
            try:
                child=subprocess.run(command,check=False,timeout=1200)
                if child.returncode: raise RuntimeError('Child exit '+str(child.returncode))
                row=json.loads(path.read_text(encoding='utf-8'))
            except (subprocess.TimeoutExpired,RuntimeError,FileNotFoundError) as exc:
                row=dict(case,run_key=key,status='process_time_limit' if isinstance(exc,subprocess.TimeoutExpired)
                         else 'execution_failed',error=str(exc),converged=False,performance_timing_eligible=False)
                if not path.exists(): write_json(path,row)
                if args.smoke: raise
        rows.append(row)
        summary=dict(planned_runs=len(protocol['cases']),recorded_cases=len(rows),
                     converged=sum(bool(r.get('converged')) for r in rows),
                     failures=sum(r['status'] in ('execution_failed','process_time_limit','cuda_out_of_memory') for r in rows),
                     all_cases_recorded=len(rows)==len(protocol['cases']),environment=e)
        write_json(out/'summary.json',summary)
    print(json.dumps(dict(event='batch_complete',**summary)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--plan',action='store_true')
    group.add_argument('--run',action='store_true')
    group.add_argument('--smoke',action='store_true')
    parser.add_argument('--device',choices=('cpu','cuda'))
    parser.add_argument('--expected-gpu',default='L4')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--single-case',type=int)
    args=parser.parse_args()
    if not(args.run or args.smoke):
        p=plan()
        write_json(args.output or HERE/'experiment_plan.json',p)
        print(json.dumps(dict(planned_runs=p['planned_runs'],formal_started=False)))
    else:
        if args.device is None: parser.error('Specify --device; formal runs require cuda and L4.')
        if args.run and args.device!='cuda': parser.error('Formal execution is authorized on L4 only.')
        if args.smoke and args.device!='cpu': parser.error('Local smoke checks use CPU only.')
        run(args)
