"""Separate-process, sequential runs of the preconditioned Neumann comparison."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import math
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TT_THREADS'):
    os.environ[key]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
os.environ['MPLBACKEND']='Agg'
if (ROOT/'vendor/tt_core').is_dir(): os.environ['TT_CORE_DIR']=str(ROOT/'vendor/tt_core')

METHODS=['plain','reuse_only','restart_only','restart_reuse']
SIZES=[108,256,512,1024]


def preset(n=108):
    return dict(case='neumann',n=n,d=6,index=1,problem_seed=2026,reference_terms=3,
        null_component=.1,diffusion=1.,seeds=[3,4,5],methods=METHODS,
        maxit=240,max_seconds=1800,rank_cap=1000,target=1e-8,
        rows=512,block_rank=4,round_eps=1e-12,update_eps=1e-12,
        preconditioner='exponential_sum_right',preconditioner_eps=1e-12,exponential_q=8,
        workspace_mib=4096,basis_mib=8192,sketch_workspace_mib=64,
        cycle_length=60,restart_threshold=1e8,max_restarts=20,monitor_every=1,
        cache_probe_repeats=2,stage=f'neumann_pc_n{n}d6')


def validate(c):
    if c['case']!='neumann' or c['index']!=1: raise ValueError('Only index-one Neumann supported')
    if c['preconditioner']!='exponential_sum_right': raise ValueError('Unsupported preconditioner')
    for key in ('n','d','maxit','rank_cap','rows','block_rank','workspace_mib','basis_mib',
                'sketch_workspace_mib','cycle_length','max_restarts','monitor_every','cache_probe_repeats'):
        if isinstance(c[key],bool) or not isinstance(c[key],int) or c[key]<1: raise ValueError(key)
    if c['n']<3 or c['d']<2 or c['rank_cap']>1000: raise ValueError('Require n>=3, d>=2, rank_cap<=1000')
    if c['rows']%c['block_rank']: raise ValueError('Sketch rows must be divisible by block_rank')
    if c['rows']<2*min(c['maxit'],c['cycle_length'] if all('restart' in m for m in c['methods']) else c['maxit']):
        raise ValueError('Use at least twice the maximum active basis size in sketch rows')
    for key in ('target','round_eps','update_eps','preconditioner_eps'):
        if not 0<float(c[key])<1: raise ValueError(key)
    if c['exponential_q'] not in (8,12): raise ValueError('exponential_q must be 8 or 12')
    if not math.isfinite(c['max_seconds']) or c['max_seconds']<=0: raise ValueError('max_seconds')
    if not c['seeds'] or len(set(c['seeds']))!=len(c['seeds']): raise ValueError('Unique seeds required')
    if not c['methods'] or any(m not in METHODS for m in c['methods']): raise ValueError('methods')
    if len(set(c['methods']))!=len(c['methods']): raise ValueError('Unique methods required')
    return c


def clean(value):
    if isinstance(value,dict): return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [clean(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value): return None
    if hasattr(value,'item'): return clean(value.item())
    return value


def write(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def worker(cfg,out,method,seed):
    from .tt_problem import build
    from .solver import solve
    begun=time.perf_counter()
    cfg=dict(cfg,seed=seed)
    problem=build(cfg['n'],cfg['d'],seed=cfg['problem_seed'],reference_terms=cfg['reference_terms'],
                  null_component=cfg['null_component'],diffusion=cfg['diffusion'],config=cfg)
    assembly=time.perf_counter()-begun
    out.mkdir(parents=True,exist_ok=False)
    with (out/'history.jsonl').open('w',encoding='utf-8',buffering=1) as stream:
        def hook(row):
            stream.write(json.dumps(clean(row),allow_nan=False)+'\n')
            print(f"{method} seed={seed} k={row['iteration']} t={row['algorithm_seconds']:.3f} eta={row.get('backward_error')}",flush=True)
        result=solve(problem,method,cfg,hook)
    result.pop('solution')
    result['summary'].update(worker_wall_seconds=time.perf_counter()-begun,common_problem_setup_seconds=assembly)
    result['problem']=problem['metadata']
    write(out/'result.json',result)
    print(json.dumps(clean(result['summary']),allow_nan=False),flush=True)


def run(cfg,out,make_plots=True):
    cfg=validate(cfg)
    out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=False)
    write(out/'config.json',cfg)
    plan=[(seed,m) for seed in cfg['seeds'] for m in cfg['methods']]
    summary=dict(config=cfg,runs=[],complete=False)
    for seed,method in plan:
        directory=out/f'{method}_seed{seed}'
        args=[sys.executable,'-m','experiments.neumann_large_pc_20261029.run',
              '--config',str(out/'config.json'),'--out',str(directory),'--worker',method,'--seed',str(seed)]
        print(f'START {method} seed={seed} n={cfg["n"]} d={cfg["d"]}',flush=True)
        with (out/f'{method}_seed{seed}.log').open('w',encoding='utf-8') as stream:
            process=subprocess.Popen(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            try: code=process.wait(timeout=cfg['max_seconds']+300)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait(); code=-999
        path=directory/'result.json'
        result=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
        record=dict(method=method,seed=seed,exit_code=code,summary=result['summary'] if result else dict(
            status='worker_timeout' if code==-999 else 'worker_failed',actual_accuracy_target_met=False))
        summary['runs'].append(record); write(out/'summary.json',summary)
        print(f"END {method} seed={seed} status={record['summary']['status']} target_met={record['summary']['actual_accuracy_target_met']}",flush=True)
    summary['complete']=True
    summary['all_targets_met']=all(r['exit_code']==0 and r['summary']['actual_accuracy_target_met'] for r in summary['runs'])
    write(out/'summary.json',summary)
    if make_plots:
        from .plot import main
        main(out)
    write(ROOT/'latest_neumann_run.json',dict(path=str(out),config=cfg,complete=True,all_targets_met=summary['all_targets_met']))
    print('RESULT_DIRECTORY='+str(out),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config'); parser.add_argument('--out')
    parser.add_argument('--n',type=int,choices=SIZES,default=108)
    parser.add_argument('--worker',choices=METHODS); parser.add_argument('--seed',type=int)
    parser.add_argument('--no-plot',action='store_true'); parser.add_argument('--plot-only')
    args=parser.parse_args()
    if args.plot_only:
        from .plot import main as plot
        plot(Path(args.plot_only)); return
    cfg=json.loads(Path(args.config).read_text(encoding='utf-8-sig')) if args.config else preset(args.n)
    validate(cfg)
    if args.worker:
        worker(cfg,Path(args.out),args.worker,args.seed); return
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out=Path(args.out) if args.out else ROOT/'runs'/f'{cfg["stage"]}_{stamp}'
    run(cfg,out,make_plots=not args.no_plot)


if __name__=='__main__': main()
