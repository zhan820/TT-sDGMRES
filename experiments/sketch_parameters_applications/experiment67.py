"""Frozen parameter sweeps and nonsymmetric singular application cases.

The root runner launches run_case67 in one fresh subprocess per case.  No
formal execution starts on import.  Trace runs are excluded from timings.
"""
from __future__ import annotations
from pathlib import Path
from collections import Counter
import gc
import hashlib
import json
import math
import random
import time
import traceback

BASE=dict(m=30,max_cycles=12,tol=1e-8,eps_basis=1e-10,eps_solution=1e-10,
          eps_initial=1e-14,window=2,sketch_rows=256,sketch_rank=16,
          time_limit_seconds=300)
METHODS=('dgmres','tt_dgmres','tt_sdgmres')


def cases67(experiment,smoke=False):
    experiment={6:'parameters',7:'applications','6':'parameters','7':'applications'}.get(experiment,experiment)
    cases=[]
    if experiment=='parameters':
        base=dict(case_id='N6d4',family='neumann',n=6,order=4,index=1,N=6**4,
                  experiment=experiment,phase='timing',method='tt_sdgmres',repeat=0)
        for m in (15,30,45):
            for window in (1,2,4,8):
                for seed in (0,1,2):
                    cases.append(dict(base,scan='restart_window',seed=seed,
                        config=dict(BASE,m=m,window=window,seed=seed,max_cycles=10,time_limit_seconds=180)))
        for rank in (4,8,16,32):
            for seed in (0,1,2):
                cases.append(dict(base,scan='block_rank',seed=seed,
                    config=dict(BASE,sketch_rank=rank,seed=seed,max_cycles=10,time_limit_seconds=180)))
    elif experiment=='applications':
        for convection in (1.,4.):
            for coupling in (1.,8.):
                base=dict(case_id=f'C{int(convection)}K{int(coupling)}',family='coupled',
                    n=8,order=3,index=1,N=5*8**3,convection=convection,coupling=coupling,
                    experiment=experiment,scan='application_comparison')
                for method in METHODS:
                    trials=[(0,r) for r in range(3)]
                    if method=='tt_sdgmres': trials += [(1,0),(2,0)]
                    for seed,repeat in trials:
                        cases.append(dict(base,phase='timing',method=method,seed=seed,repeat=repeat,
                                          config=dict(BASE,seed=seed)))
                for method in METHODS:
                    cases.append(dict(base,phase='trace',method=method,seed=0,repeat=0,
                                      config=dict(BASE,seed=0,record_true_each_step=True)))
    else:
        raise ValueError('Expected experiment 6/7 or parameters/applications.')
    if smoke:
        if experiment=='parameters':
            chosen=[cases[0],next(c for c in cases if c['scan']=='block_rank')]
            for c in chosen:
                c.update(case_id='check_N3d3_'+c['scan'],n=3,order=3,N=27,phase='smoke')
                c['config']=dict(c['config'],m=8,max_cycles=8,tol=1e-7,
                                 sketch_rows=32,sketch_rank=4,time_limit_seconds=60)
        else:
            chosen=[next(c for c in cases if c['method']==method and c['phase']==phase)
                    for phase in ('timing','trace') for method in METHODS]
            for c in chosen:
                c.update(case_id='check_'+c['case_id']+'_'+c['phase'],n=3,order=2,N=45,phase='smoke')
                c['config']=dict(c['config'],m=12,max_cycles=8,tol=1e-7,
                                 sketch_rows=32,sketch_rank=4,time_limit_seconds=60)
        return chosen
    timing=[c for c in cases if c['phase']=='timing']
    random.Random(73519).shuffle(timing)
    return timing+[c for c in cases if c['phase']!='timing']


def key67(case):
    return hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()[:16]


def _clean(value):
    if isinstance(value,float) and not math.isfinite(value): return None
    if isinstance(value,dict): return {k:_clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [_clean(v) for v in value]
    return value


def _save(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(_clean(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def _run_case67(case,output,device):
    import numpy as np
    import torch
    import tt_ops as tt
    from problems import make_problem
    from solver import solve
    out=Path(output)
    for folder in ('records','solutions'): (out/folder).mkdir(parents=True,exist_ok=True)
    key=key67(case)
    method=case['method']
    ordinary=method=='dgmres'
    warm=make_problem(dict(family='neumann',n=4,order=3,index=1),device=device,with_full=ordinary)
    solve(method,warm,dict(BASE,m=3,max_cycles=1,sketch_rows=32,sketch_rank=4))
    del warm
    gc.collect()
    if device=='cuda': torch.cuda.empty_cache(); torch.cuda.synchronize()
    started=time.perf_counter()
    data=make_problem(case,device=device,with_full=ordinary)
    if device=='cuda': torch.cuda.synchronize()
    construction_seconds=time.perf_counter()-started
    metadata=data['metadata']
    reference_cpu=[c.detach().cpu() for c in data['x_reference_tt']]
    required=('A_operator','b_full','dims','index') if ordinary else ('A_mpo','b_tt','dims','index')
    problem={name:data[name] for name in required}
    operator_bytes=(data['A_operator'].storage_bytes if ordinary else tt.storage(data['A_mpo']))
    input_bytes=operator_bytes+(data['b_full'].numel()*8 if ordinary else tt.storage(data['b_tt']))
    del data
    gc.collect()
    if device=='cuda':
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    result=solve(method,problem,case['config'])
    if device=='cuda': torch.cuda.synchronize()
    elapsed=time.perf_counter()-started
    peak=torch.cuda.max_memory_allocated() if device=='cuda' else None
    reference=[c.to(device) for c in reference_cpu]
    solution=result['solution']
    if ordinary:
        full_ref=tt.to_dense(reference)
        error=float(torch.linalg.vector_norm(solution-full_ref)/torch.linalg.vector_norm(full_ref))
        np.save(out/'solutions'/(key+'.npy'),solution.detach().cpu().numpy(),allow_pickle=False)
        solution_bytes=solution.numel()*solution.element_size()
    else:
        error=float(tt.norm(tt.add(solution,reference,-1))/tt.norm(reference))
        np.savez_compressed(out/'solutions'/(key+'.npz'),**{
            'core_'+str(i):c.detach().cpu().numpy() for i,c in enumerate(solution)})
        solution_bytes=tt.storage(solution)
    metrics=dict(result['metrics'],true_relative_residual=result['true_relative_residual'],
                 relative_solution_error=error,peak_gpu_allocated_bytes=peak,
                 operator_storage_bytes=operator_bytes,input_storage_bytes=input_bytes,
                 solution_storage_bytes=solution_bytes)
    row=dict(case,run_key=key,status=result['status'],converged=result['converged'],
             residual_success=result['converged'],true_relative_residual=result['true_relative_residual'],
             relative_solution_error=error,iterations=result['iterations'],cycles=result['cycles'],
             solution_arnoldi_step=result['solution_arnoldi_step'],solve_call_seconds=elapsed,
             solver_seconds=result['seconds'],construction_seconds=construction_seconds,
             peak_basis_bytes=metrics['peak_basis_bytes'],peak_gpu_allocated_bytes=peak,
             max_tt_rank=metrics['max_tt_rank'],metrics=metrics,problem_metadata=metadata,
             history=result['history'],model_history=result['model_history'],
             true_history=result.get('true_residual_history',[]),
             performance_timing_eligible=(case['phase']=='timing'))
    if case['phase']=='smoke':
        assert result['converged'],(case,result['status'],result['true_relative_residual'])
        assert result['true_relative_residual']<=case['config']['tol']
    return _clean(row)


def run_case67(case,output,device):
    """Execute/save one case; root runner supplies isolation and hardware checks."""
    import torch
    try:
        row=_run_case67(case,output,device)
    except Exception as exc:
        row=dict(case,run_key=key67(case),status='cuda_out_of_memory'
                 if isinstance(exc,torch.cuda.OutOfMemoryError) else 'execution_failed',
                 converged=False,error_type=type(exc).__name__,error=str(exc),
                 traceback=traceback.format_exc(),performance_timing_eligible=False)
        _save(Path(output)/'records'/(key67(case)+'.json'),row)
        if case['phase']=='smoke': raise
        return row
    _save(Path(output)/'records'/(key67(case)+'.json'),row)
    print(json.dumps({k:row[k] for k in ('experiment','phase','case_id','method','seed','repeat',
                                       'status','iterations','true_relative_residual','solve_call_seconds')}),flush=True)
    return row


def run_experiment67(output,device,experiment,smoke=False):
    """Sequential explicit entry; production runner should isolate each case."""
    rows=[run_case67(case,output,device) for case in cases67(experiment,smoke)]
    _save(Path(output)/('summary_'+str(experiment)+'.json'),
          dict(recorded_cases=len(rows),status_counts=dict(Counter(r['status'] for r in rows))))
    return rows
