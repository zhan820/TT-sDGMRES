"""L4-only orchestrator for experiments 4, 6 and 7."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
SOURCES=['solver.py','tt_ops.py','neumann_problem.py','problems.py','sketches.py',
         'experiment4.py','experiment67.py','run_experiment.py','plot_results.py','README.md','README67.md']


def save(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def settings(smoke=False):
    from experiment4 import experiment4_cases
    from experiment67 import cases67
    return dict(protocol='fixed_sketch_parameters_applications',formal=not smoke,
        requested_gpu='NVIDIA L4',dtype='float64',experiments=[4,6,7],
        planned_counts={'4':len(experiment4_cases(smoke)),'6':len(cases67(6,smoke)),
                        '7':len(cases67(7,smoke))},
        cases={'4':experiment4_cases(smoke),'6':cases67(6,smoke),'7':cases67(7,smoke)},
        source_sha256={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in SOURCES if (HERE/p).exists()})


def configure(device,smoke=False):
    import torch
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    env=dict(device=device,torch=str(torch.__version__),cuda=torch.version.cuda,
             python=platform.python_version(),threads=2)
    if device=='cuda':
        if not torch.cuda.is_available(): raise RuntimeError('L4 GPU is required.')
        env.update(actual_gpu=torch.cuda.get_device_name(0),gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory)
        if 'L4' not in env['actual_gpu'].split():
            raise RuntimeError('Requested NVIDIA L4; actual '+env['actual_gpu'])
    elif not smoke:
        raise RuntimeError('Formal runs are authorized on L4 only.')
    return env


def run(args):
    env=configure(args.device,args.smoke)
    plan=settings(args.smoke)
    output=Path(args.output or HERE/('checks_cpu' if args.smoke else 'results_L4'))
    for sub in ('records','source','solutions','spaces'): (output/sub).mkdir(parents=True,exist_ok=True)
    manifest=dict(plan,environment=env)
    mf=output/'manifest.json'
    if mf.exists() and json.loads(mf.read_text(encoding='utf-8'))!=manifest:
        raise RuntimeError('Existing results differ in protocol/source/hardware; not overwritten.')
    save(mf,manifest)
    for name in SOURCES:
        if (HERE/name).exists(): shutil.copyfile(HERE/name,output/'source'/name)
    from experiment4 import run_experiment4
    from experiment67 import run_case67,key67
    chosen=(4,6,7) if args.experiment=='all' else (int(args.experiment),)
    for number in chosen:
        if number==4:
            if args.single_case is not None: raise ValueError('Experiment4 manages its own fixed-space batches.')
            rows=run_experiment4(output,args.device,args.smoke)
        else:
            cases=plan['cases'][str(number)]
            if args.single_case is not None:
                return run_case67(cases[args.single_case],output,args.device)
            rows=[]
            for i,case in enumerate(cases):
                path=output/'records'/(key67(case)+'.json')
                if not path.exists():
                    print(json.dumps(dict(event='case_start',experiment=number,progress=f'{i+1}/{len(cases)}',
                        **{k:case[k] for k in ('case_id','method','phase','seed','repeat')})),flush=True)
                    command=[sys.executable,str(Path(__file__).resolve()),'--smoke' if args.smoke else '--run',
                             '--device',args.device,'--experiment',str(number),'--output',str(output),
                             '--single-case',str(i)]
                    try:
                        child=subprocess.run(command,timeout=600 if number==7 else 360,check=False)
                        if child.returncode: raise RuntimeError('Child process exit '+str(child.returncode))
                    except (subprocess.TimeoutExpired,RuntimeError) as exc:
                        row=dict(case,run_key=key67(case),status='process_time_limit'
                                 if isinstance(exc,subprocess.TimeoutExpired) else 'execution_failed',
                                 error=str(exc),converged=False,performance_timing_eligible=False)
                        if not path.exists(): save(path,row)
                        if args.smoke: raise
                row=json.loads(path.read_text(encoding='utf-8'))
                rows.append(row)
                save(output/f'summary_{number}.json',dict(planned_runs=len(cases),recorded_cases=len(rows),
                     all_cases_recorded=len(rows)==len(cases),status_counts=dict(Counter(r['status'] for r in rows))))
        summary=dict(experiment=number,planned_runs=plan['planned_counts'][str(number)],
                     recorded_cases=len(rows),status_counts=dict(Counter(r['status'] for r in rows)),environment=env)
        save(output/f'summary_{number}.json',summary)
        print(json.dumps(dict(event='experiment_complete',**summary)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--plan',action='store_true')
    group.add_argument('--run',action='store_true')
    group.add_argument('--smoke',action='store_true')
    parser.add_argument('--device',choices=('cpu','cuda'))
    parser.add_argument('--experiment',choices=('4','6','7','all'),default='all')
    parser.add_argument('--single-case',type=int)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not(args.run or args.smoke):
        p=settings()
        save(args.output or HERE/'experiment_plan.json',p)
        print(json.dumps(dict(planned_counts=p['planned_counts'],formal_started=False)))
    else:
        if args.device is None: parser.error('Specify --device.')
        if args.smoke and args.device!='cpu': parser.error('Small local smoke checks use CPU only.')
        run(args)
