"""Run only the four requested Neumann sizes; every planned outcome is recorded."""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL',MPLBACKEND='Agg',PYTHONIOENCODING='utf-8')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TT_THREADS'): os.environ[key]='1'
if (ROOT/'vendor/tt_core').is_dir(): os.environ['TT_CORE_DIR']=str(ROOT/'vendor/tt_core')
from experiments.neumann_large_pc_20261029.run import clean,write

STOCHASTIC_METHODS=('tt_sdgmres','tt_sdgmres_kr_adaptive','tt_sdgmres_fused','tt_sdgmres_fused_stta')
METHOD_GROUPS=(['dgmres','tt_dgmres','tt_sdgmres'],
               ['tt_dgmres','tt_sdgmres','tt_sdgmres_kr_adaptive'],
               ['tt_dgmres','tt_sdgmres','tt_sdgmres_kr_adaptive','tt_sdgmres_fused'],
               ['tt_sdgmres_fused'],['tt_sdgmres_fused_stta'],
               ['tt_dgmres','tt_sdgmres','tt_sdgmres_kr_adaptive','tt_sdgmres_fused','tt_sdgmres_fused_stta'])


def preset():
    return dict(case='neumann',sizes=[108,256,512,1024],d=5,methods=['dgmres','tt_dgmres','tt_sdgmres'],
        problem_seed=2026,seeds=[3,4,5],rank_cap=300,maxit=240,max_seconds=1800,
        target=1e-8,round_eps=1e-12,update_eps=1e-12,preconditioner_eps=1e-12,
        preconditioner='none',exponential_q=8,rows=512,block_rank=4,
        workspace_mib=8192,basis_mib=4096,sketch_workspace_mib=64,
        solution_recovery='stta',stta_rank=50,stta_oversampling=20,stta_cache_mib=512,
        note='Deterministic baselines run once per size; all three sketch seeds retained. No restarting, whitening or operator reuse. Explicit baseline-result reuse retains provenance.')


def validate(c):
    from .solver import validate_actual_check_config
    validate_actual_check_config(c)
    if c['case']!='neumann' or c['preconditioner'] not in ('none','exponential_sum_right'): raise ValueError('Case/preconditioner mismatch')
    if c['methods'] not in METHOD_GROUPS: raise ValueError('Unknown method comparison')
    if any(m in c['methods'] for m in ('tt_sdgmres_fused','tt_sdgmres_fused_stta')):
        from .fused_solver import validate_fused_config
        validate_fused_config(c)
    if not 1<=int(c['rank_cap'])<=300: raise ValueError('This experiment caps TT ranks at 300')
    if c['d']<2 or not c['sizes'] or len(c['sizes'])>4 or len(set(c['sizes']))!=len(c['sizes']) or any(type(n) is not int or n<3 for n in c['sizes']): raise ValueError('Invalid dimensions')
    if c['rows']<2*c['maxit'] or c['rows']%c['block_rank']: raise ValueError('Invalid sketch dimensions')
    if c['max_seconds']<=0 or c['maxit']<1: raise ValueError('Invalid run budget')
    if c.get('solution_recovery','deterministic') not in ('stta','deterministic'):
        raise ValueError('solution_recovery must be stta or deterministic')
    for key,default,lower,upper in (('stta_rank',50,1,300),('stta_oversampling',20,0,None)):
        value=c.get(key,default)
        if isinstance(value,bool) or not isinstance(value,int) or value<lower or (upper and value>upper):
            raise ValueError('Invalid '+key)
    cache=c.get('stta_cache_mib',512)
    if isinstance(cache,bool) or not isinstance(cache,(int,float)) or not math.isfinite(cache) or cache<0:
        raise ValueError('Invalid stta_cache_mib')
    if not c.get('seeds') or len(set(c['seeds']))!=len(c['seeds']):
        raise ValueError('Require distinct nonempty seeds')
    if c.get('reuse_baseline_run') and not Path(c['reuse_baseline_run']).is_absolute():
        raise ValueError('reuse_baseline_run must be an absolute run directory')
    for method,path in c.get('reuse_method_runs',{}).items():
        if method not in ('dgmres','tt_dgmres')+STOCHASTIC_METHODS or not Path(path).is_absolute():
            raise ValueError('Invalid method-result reuse source')
    return c


# Sketch/recovery settings cannot affect the deterministic baselines. All
# problem, tolerance, work-limit and preconditioner settings must still match.
BASELINE_CONFIG_KEYS=('case','d','problem_seed','rank_cap','maxit','max_seconds',
    'target','round_eps','update_eps','preconditioner','preconditioner_eps','exponential_q',
    'workspace_mib','basis_mib','diffusion','reference_terms','null_component',
    'actual_check_every','actual_check_retry_steps','sketch_check_tolerance','maxit_semantics')


def baseline_reuse_source(c):
    """Validate an explicitly requested source before creating a new run."""
    if not c.get('reuse_baseline_run'): return None
    source=Path(c['reuse_baseline_run'])
    if not source.is_absolute(): raise ValueError('reuse_baseline_run must be absolute')
    source=source.resolve()
    previous=json.loads((source/'config.json').read_text(encoding='utf-8-sig'))
    different=[key for key in BASELINE_CONFIG_KEYS if previous.get(key)!=c.get(key)]
    if not set(c['sizes']).issubset(previous.get('sizes',[])):
        different.append('requested sizes missing from source')
    if not previous.get('seeds') or previous['seeds'][0]!=c['seeds'][0]:
        different.append('baseline seed')
    if different:
        raise ValueError('Baseline reuse configuration mismatch: '+', '.join(different))
    return source


def reuse_baseline(source,job,out):
    """Copy a completed deterministic job, preserving provenance and timings."""
    if source is None or job['method'] not in ('dgmres','tt_dgmres'): return None
    source=Path(source)
    statefile=source/'status.json'
    if not statefile.exists(): return None
    state=json.loads(statefile.read_text(encoding='utf-8'))
    completed=next((r for r in state.get('completed',[]) if all(
        r.get(key)==job.get(key) for key in ('n','method','seed','directory'))),None)
    origin=source/job['directory']; resultfile=origin/'result.json'
    if completed is None or not resultfile.exists(): return None
    result=json.loads(resultfile.read_text(encoding='utf-8'))
    summary=result['summary']
    if summary.get('status') in ('running','pending'): return None
    if summary.get('method')!=job['method'] or summary.get('seed')!=job['seed']:
        raise ValueError('Baseline result identity mismatch: '+str(resultfile))
    historyfile=origin/'history.jsonl'
    if result.get('history') and not historyfile.exists(): return None
    files=[resultfile]+([historyfile] if historyfile.exists() else [])
    logfile=origin.with_suffix('.log')
    if logfile.exists(): files.append(logfile)
    fingerprints={p.relative_to(source).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    destination=Path(out)/job['directory']; destination.mkdir(parents=True,exist_ok=False)
    if historyfile.exists(): shutil.copy2(historyfile,destination/'history.jsonl')
    if logfile.exists(): shutil.copy2(logfile,destination.with_suffix('.log'))
    summary['reused_from']=str(origin)
    summary['baseline_reuse']=dict(source_run=str(source),copied_at=datetime.now().isoformat(),
        source_sha256=fingerprints,config_checked=list(BASELINE_CONFIG_KEYS),
        timing='Original measured timings retained; this job was not rerun.')
    write(destination/'result.json',result)
    return dict(job,exit_code=completed.get('exit_code',0),summary=summary,reused=True,
                reused_from=str(origin))


def method_reuse_sources(c):
    """Validate explicit per-method sources; absent sizes are computed afresh."""
    verified={}
    stochastic_keys=('rows','block_rank','sketch_workspace_mib','solution_recovery',
                     'stta_rank','stta_oversampling','stta_cache_mib')
    kr_keys=('kr_initial_fraction','kr_increment_fraction','kr_validation_samples',
             'kr_safety_factor','kr_final_round_fraction','kr_round_workspace_mib')
    fused_keys=('fused_round_block_rank','fused_round_initial','fused_round_increment','fused_round_validation')
    for method,path in c.get('reuse_method_runs',{}).items():
        source=Path(path).resolve()
        old=json.loads((source/'config.json').read_text(encoding='utf-8-sig'))
        keys=BASELINE_CONFIG_KEYS+(stochastic_keys if method in STOCHASTIC_METHODS else ())
        if method=='tt_sdgmres_kr_adaptive': keys+=kr_keys
        if method in ('tt_sdgmres_fused','tt_sdgmres_fused_stta'): keys+=fused_keys
        different=[key for key in keys if old.get(key)!=c.get(key)]
        if different: raise ValueError('Method reuse configuration mismatch: '+', '.join(different))
        verified[method]=(source,old,keys)
    return verified


def reuse_method(sources,job,out):
    """Reuse only completed matching jobs with a full provenance record."""
    if job['method'] not in sources: return None
    source,config,keys=sources[job['method']]
    if job['n'] not in config['sizes'] or job['seed'] not in config['seeds']: return None
    if job['method'] in ('dgmres','tt_dgmres'):
        if job['seed']!=config['seeds'][0]: return None
        return reuse_baseline(source,job,out)
    state=json.loads((source/'status.json').read_text(encoding='utf-8'))
    done=next((r for r in state.get('completed',[]) if all(
        r.get(k)==job.get(k) for k in ('n','method','seed','directory'))),None)
    origin=source/job['directory']; resultfile=origin/'result.json'
    if done is None or not resultfile.exists(): return None
    result=json.loads(resultfile.read_text(encoding='utf-8')); summary=result['summary']
    if summary.get('status') in ('running','pending'): return None
    if summary.get('method')!=job['method'] or summary.get('seed')!=job['seed']:
        raise ValueError('Method result identity mismatch')
    if job['method'] in ('tt_sdgmres','tt_sdgmres_fused_stta'):
        if not summary.get('stta_enabled') or config.get('solution_recovery')!='stta':
            raise ValueError('STTA reuse requires a verified STTA result')
    elif summary.get('stta_enabled'):
        raise ValueError('A non-STTA comparator cannot reuse a STTA result')
    if job['method']=='tt_sdgmres_kr_adaptive' and not summary.get('kr_adaptive_enabled'):
        raise ValueError('KR adaptive reuse requires the matching algorithm')
    if job['method'] in ('tt_sdgmres_fused','tt_sdgmres_fused_stta'):
        if summary.get('restarting') or not summary.get('fusion',{}).get('outer_A_squared'):
            raise ValueError('Fused reuse requires matching unrestarted fused contractions')
    history=origin/'history.jsonl'
    if result.get('history') and not history.exists(): return None
    files=[resultfile]+([history] if history.exists() else [])
    log=origin.with_suffix('.log')
    if log.exists(): files.append(log)
    destination=Path(out)/job['directory']; destination.mkdir(parents=True,exist_ok=False)
    if history.exists(): shutil.copy2(history,destination/'history.jsonl')
    if log.exists(): shutil.copy2(log,destination.with_suffix('.log'))
    summary['reused_from']=str(origin)
    summary['method_reuse']=dict(source_run=str(source),copied_at=datetime.now().isoformat(),
        source_sha256={p.relative_to(source).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        config_checked=list(keys),timing='Original measured timings retained; this job was not rerun.')
    write(destination/'result.json',result)
    return dict(job,exit_code=done.get('exit_code',0),summary=summary,reused=True,reused_from=str(origin))


def plot_safely(plot,out):
    try: plot(out)
    except Exception as exc:
        with (Path(out)/'plot_errors.log').open('a',encoding='utf-8') as stream:
            stream.write(repr(exc)+'\n')


def wait_with_progress(process,directory,out,plot,timeout,refresh_seconds=60):
    """Refresh figures at most once a minute, only after new checkpoints."""
    deadline=time.monotonic()+timeout; refresh_at=time.monotonic()+refresh_seconds
    signature=None; history=Path(directory)/'history.jsonl'
    while True:
        code=process.poll()
        if code is not None: return code
        remaining=deadline-time.monotonic()
        if remaining<=0:
            process.kill(); process.wait(); return -999
        try: return process.wait(timeout=min(5.,remaining))
        except subprocess.TimeoutExpired: pass
        now=time.monotonic()
        if now>=refresh_at:
            current=(history.stat().st_mtime_ns,history.stat().st_size) if history.exists() else None
            if current is not None and current!=signature:
                plot_safely(plot,out); signature=current
            refresh_at=time.monotonic()+refresh_seconds


def worker(c,n,method,seed,out):
    import psutil
    from .solver import solve,memory_feasibility
    c=dict(c,n=n,seed=seed); out.mkdir(parents=True,exist_ok=False)
    c['_stta_spill_dir']=str(out/'stta_cache')
    check=memory_feasibility(n,c['d'],psutil.virtual_memory().available)
    if method=='dgmres' and not check['feasible']:
        result=dict(history=[],summary=dict(method=method,seed=seed,status='memory_infeasible',
            iterations=0,actual_accuracy_target_met=False,algorithm_seconds=None,final_metrics=None,
            memory_preflight=check,rank_cap=None,
            failure='No full vectors allocated; even the startup working set exceeds available RAM.'))
        write(out/'result.json',result); print('DGMRES_MEMORY_INFEASIBLE',flush=True); return
    from experiments.neumann_large_pc_20261029.tt_problem import build
    begun=time.perf_counter(); p=build(n,c['d'],seed=c['problem_seed'],config=c)
    assembly=time.perf_counter()-begun
    with (out/'history.jsonl').open('w',encoding='utf-8',buffering=1) as stream:
        def hook(row):
            stream.write(json.dumps(clean(row),allow_nan=False)+'\n')
            sketch_info=(f" R={row.get('sketch_r')} P={row.get('sketch_p')} recovery={row.get('solution_recovery')}" if method in ('tt_sdgmres_fused','tt_sdgmres_fused_stta') else '')
            print(f"n={n} {method} seed={seed} j={row['iteration']} t={row['algorithm_seconds']:.3f} "
                  f"eta={row.get('backward_error')} projected_residual={row.get('model_relative_residual')} "
                  f"verified={row.get('actual_error_evaluated',row.get('backward_error') is not None)} "
                  f"basis_rank={row.get('basis_rank')} solution_rank={row.get('rank')}"+sketch_info,flush=True)
        result=solve(p,method,c,hook)
    result.pop('solution'); result['problem']=p['metadata']
    memory=psutil.Process().memory_info()
    peak=getattr(memory,'peak_wset',None)
    if sys.platform=='linux':
        import resource
        peak=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
    result['summary'].update(common_problem_setup_seconds=assembly,worker_wall_seconds=time.perf_counter()-begun,
        peak_process_rss_bytes=peak,final_process_rss_bytes=memory.rss)
    write(out/'result.json',result)
    print('RECOVERY_SUMMARY '+json.dumps(clean(dict(method=method,
        configured_solution_recovery=c.get('solution_recovery','deterministic'),
        statistics=result['summary'].get('statistics',{}))),allow_nan=False),flush=True)


def run(c,out):
    validate(c); reuse_source=baseline_reuse_source(c)
    reuse_sources=method_reuse_sources(c)
    out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=False)
    write(out/'config.json',c)
    jobs=[dict(n=n,method=m,seed=seed,directory=f'n{n}/{m}_seed{seed}')
          for n in c['sizes'] for m in c['methods'] for seed in (c['seeds'] if m in STOCHASTIC_METHODS else [c['seeds'][0]])]
    # Show the requested red STTA comparator first, then the fused variant;
    # plot/legend order stays black/red/blue/purple.
    if any(m in c['methods'] for m in ('tt_sdgmres_fused','tt_sdgmres_fused_stta')):
        priority={'tt_sdgmres_fused_stta':-1,'tt_sdgmres':0,'tt_sdgmres_fused':1,'tt_dgmres':2,'tt_sdgmres_kr_adaptive':3}
        jobs.sort(key=lambda job:(c['sizes'].index(job['n']),priority[job['method']],job['seed']))
    state=dict(config=c,jobs=jobs,completed=[],reused=[],status='running',active=None)
    import platform,psutil
    state['machine']=dict(platform=platform.platform(),python=platform.python_version(),
        logical_cpus=psutil.cpu_count(),physical_cpus=psutil.cpu_count(logical=False),
        total_ram_bytes=psutil.virtual_memory().total,solver_threads=1)
    write(out/'status.json',state)
    from .plot import main as plot
    # Populate every available old trajectory before any missing job is run.
    reused_directories=set()
    for job in jobs:
        reused=reuse_method(reuse_sources,job,out)
        if reused is None: reused=reuse_baseline(reuse_source,job,out)
        if reused is not None:
            state['completed'].append(reused); state['reused'].append(dict(job,reused_from=reused['reused_from']))
            reused_directories.add(job['directory'])
            state['active']=None; state.pop('active_pid',None); write(out/'status.json',state)
            print('REUSED_BASELINE '+json.dumps(dict(job,reused_from=reused['reused_from'])),flush=True)
    plot_safely(plot,out)
    for job in jobs:
        if job['directory'] in reused_directories: continue
        state['active']=job; write(out/'status.json',state)
        directory=out/job['directory']; directory.parent.mkdir(parents=True,exist_ok=True)
        log=directory.parent/(directory.name+'.log')
        command=[sys.executable,'-m','experiments.neumann_three_pc_20261029.run','--config',str(out/'config.json'),
            '--worker',job['method'],'--n',str(job['n']),'--seed',str(job['seed']),'--out',str(directory)]
        print('START '+json.dumps(job),flush=True)
        with log.open('w',encoding='utf-8') as stream:
            process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            state['active_pid']=process.pid; write(out/'status.json',state)
            code=wait_with_progress(process,directory,out,plot,c['max_seconds']+300)
        resultfile=directory/'result.json'
        if resultfile.exists(): result=json.loads(resultfile.read_text(encoding='utf-8'))
        else:
            history=[]; hfile=directory/'history.jsonl'
            if hfile.exists():
                for line in hfile.read_text(encoding='utf-8').splitlines():
                    try: history.append(json.loads(line))
                    except json.JSONDecodeError: pass
            last=next((r for r in reversed(history) if r.get('backward_error') is not None),None)
            result=dict(history=history,summary=dict(method=job['method'],seed=job['seed'],
                status='worker_timeout' if code==-999 else 'worker_failed',actual_accuracy_target_met=False,
                final_metrics=last,iterations=history[-1]['iteration'] if history else 0,
                algorithm_seconds=history[-1]['algorithm_seconds'] if history else None,
                failure=f'Worker exit {code}; retained only completed checkpoints'))
            write(resultfile,result)
        record=dict(job,exit_code=code,summary=result['summary'])
        state['completed'].append(record); state['active']=None; state.pop('active_pid',None); write(out/'status.json',state)
        print('END '+json.dumps(dict(job,status=result['summary']['status'])),flush=True)
        plot_safely(plot,out)
    state['status']='completed'; write(out/'status.json',state)
    plot(out)
    write(ROOT/'latest_neumann_three_run.json',dict(path=str(out),config=c,status='completed'))
    print('ALL_JOBS_COMPLETED',flush=True)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config'); ap.add_argument('--out')
    ap.add_argument('--worker'); ap.add_argument('--n',type=int); ap.add_argument('--seed',type=int)
    ap.add_argument('--plot-only'); args=ap.parse_args()
    if args.plot_only:
        from .plot import main as plot
        plot(Path(args.plot_only)); return
    c=json.loads(Path(args.config).read_text(encoding='utf-8-sig')) if args.config else preset(); validate(c)
    if args.worker: worker(c,args.n,args.worker,args.seed,Path(args.out)); return
    out=Path(args.out) if args.out else ROOT/'runs'/('neumann_three_pc_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    run(c,out)


if __name__=='__main__': main()
