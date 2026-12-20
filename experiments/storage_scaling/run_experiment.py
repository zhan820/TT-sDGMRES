"""Experiment 2: measured Neumann order scaling on explicitly selected hardware."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
METHODS = ('dgmres', 'tt_dgmres', 'tt_sdgmres')
SOURCE_NAMES = ('problem.py', 'solver.py', 'tt_ops.py', 'run_experiment.py', 'plot_results.py')


def json_write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def source_path(name):
    local = HERE / name
    return local if local.exists() else HERE.parent / 'drazin_correctness' / name


def sources():
    return {name: hashlib.sha256(source_path(name).read_bytes()).hexdigest() for name in SOURCE_NAMES}


def plan(smoke=False):
    settings = dict(m=40, max_cycles=20, window=2, tol=1e-8, eps_basis=1e-12,
                    eps_solution=1e-12, eps_initial=1e-14, sketch_rows=256,
                    sketch_rank=16, record_true_each_step=False, time_limit_seconds=1200)
    cases = []
    for order in ((3,) if smoke else range(3, 9)):
        n = 6 if smoke else 12
        for method in METHODS:
            for seed in ((0, 1, 2) if method == 'tt_sdgmres' and not smoke else (0,)):
                cases.append(dict(n=n, order=order, N=n**order, method=method, seed=seed,
                                  problem_seed=1729, index=1, cp_rank=4))
    return dict(experiment='Neumann storage and order scaling', phase='smoke' if smoke else 'timing',
                cases=cases, settings=settings, planned_runs=len(cases), sources=sources(),
                residual='norm(A(b-Ax))/norm(Ab)', solution_error='norm(x-x_D)/norm(x_D)',
                memory_budget_fraction=0.60,
                full_vector_budget_estimate='8*N*(m+a+1+12); checked against 60% of GPU capacity',
                timing_scope='synchronized complete solver call, including initialization, restart and true residual certification; excludes construction, warmup and final solution-error evaluation',
                memory_scope='PyTorch peak allocated bytes during the solver call, including method-specific inputs; not total driver memory or CPU RAM',
                residual_recording='true residual at solver checks; no per-step diagnostic reconstruction',
                seeds_scope='three sketch seeds, not repeated timing confidence intervals')


def key(case):
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]


def configure(device, expected=None):
    import torch
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    environment = dict(device=device, torch=str(torch.__version__), python=sys.version,
                       platform=platform.platform(), dtype='float64', cpu_threads=2)
    if device == 'cuda':
        if not expected or not torch.cuda.is_available():
            raise RuntimeError('A selected CUDA GPU is required; no implicit hardware fallback.')
        actual = torch.cuda.get_device_name(0)
        if not re.search(r'(?<![A-Z0-9])' + re.escape(expected) + r'(?![A-Z0-9])', actual.upper()):
            raise RuntimeError(f'Requested {expected}, received {actual}.')
        torch.backends.cuda.matmul.allow_tf32 = False
        environment.update(gpu=actual, cuda=torch.version.cuda,
                           gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory)
    return environment


def sync(device):
    if device == 'cuda':
        import torch
        torch.cuda.synchronize()


def imports():
    if not (HERE / 'tt_ops.py').exists():
        sys.path.insert(0, str(HERE.parent / 'drazin_correctness'))
    import tt_ops
    from problem import make_problem
    from solver import solve
    return tt_ops, make_problem, solve


def prepare(case, device):
    tt, make_problem, _ = imports()
    problem = make_problem(n=case['n'], order=case['order'], seed=case['problem_seed'],
                           device=device, with_full=case['method'] == 'dgmres', cp_rank=case['cp_rank'])
    # Reference cores are not solver inputs; retain them on CPU for postprocessing.
    reference_cpu = [c.detach().cpu().clone() for c in problem['x_reference_tt']]
    metadata = dict(problem['metadata'])
    if case['method'] == 'dgmres':
        problem = dict(A_operator=problem['A_operator'], b_full=problem.get('b_full',problem.get('b_dense')),
                       dims=problem['dims'], index=problem['index'])
    else:
        problem = {name:problem[name] for name in ('A_mpo','b_tt','dims','index')}
    return problem, reference_cpu, metadata


def run_one(case, settings, device, output, smoke=False):
    import numpy as np
    import torch
    tt, _, solve = imports()
    output = Path(output)
    run_key = key(case)
    # Warm the selected method on N=216 in this fresh process; excluded from timing.
    warm_case = dict(case, n=6, order=3, N=216)
    warm_problem, warm_reference, _ = prepare(warm_case, device)
    warm = solve(case['method'], warm_problem, dict(settings, seed=case['seed']))
    if not warm['converged'] or warm['true_relative_residual'] > settings['tol']:
        raise RuntimeError('N=216 warmup residual check failed: ' + str(warm['status']))
    json_write(output / 'warmup' / (run_key+'.json'), dict(method=case['method'], N=216,
                true_relative_residual=warm['true_relative_residual'], status=warm['status'],
                formal_result=False))
    del warm, warm_problem, warm_reference
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    begun = time.perf_counter()
    problem, reference_cpu, metadata = prepare(case, device)
    sync(device)
    construction_seconds = time.perf_counter()-begun
    if device == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = solve(case['method'], problem, dict(settings, seed=case['seed']))
    sync(device)
    elapsed = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated() if device == 'cuda' else None
    initial_bytes = (problem['b_full'].numel()*8 + problem['A_operator'].storage_bytes
                     if case['method'] == 'dgmres' else tt.storage(problem['b_tt'])+tt.storage(problem['A_mpo']))
    reference = [c.to(device) for c in reference_cpu]
    x = result['solution']
    if case['method'] == 'dgmres':
        full_ref = tt.to_dense(reference)
        error = float(torch.linalg.vector_norm(x-full_ref)/torch.linalg.vector_norm(full_ref))
        pollution = float(torch.abs(x.sum()) / math.sqrt(case['N']))
        solution_bytes = x.numel()*x.element_size()
        operator_bytes = problem['A_operator'].storage_bytes
        # Complete vectors are kept on the runtime filesystem; compact notebook exports exclude them.
        np.save(output/'solutions'/(run_key+'.npy'), x.detach().cpu().numpy(), allow_pickle=False)
    else:
        error = float(tt.norm(tt.add(x, reference, -1.0))/tt.norm(reference))
        env = x[0].new_ones(1)
        for core in x:
            env = env @ core.sum(dim=1)
        pollution = float(torch.abs(env.squeeze()) / math.sqrt(case['N']))
        solution_bytes = tt.storage(x)
        operator_bytes = tt.storage(problem['A_mpo'])
        np.savez_compressed(output/'solutions'/(run_key+'.npz'),
                            **{'core_'+str(i):c.detach().cpu().numpy() for i,c in enumerate(x)})
    row = dict(case, run_key=run_key, status=result['status'],
        residual_success=bool(result['converged']), true_relative_residual=result['true_relative_residual'],
        relative_solution_error=error, relative_null_pollution=pollution,
        iterations=result['iterations'], solution_arnoldi_step=result['solution_arnoldi_step'],
        cycles=result['cycles'], solve_call_seconds=elapsed,
        solver_seconds=result['seconds'], construction_seconds=construction_seconds,
        peak_basis_bytes=result['metrics']['peak_basis_bytes'], peak_gpu_allocated_bytes=peak,
        operator_storage_bytes=operator_bytes, solution_storage_bytes=solution_bytes,
        input_storage_bytes=initial_bytes, max_tt_rank=result['metrics']['max_tt_rank'],
        projection_count=result['metrics']['projection_count'], round_calls=result['metrics']['round_calls'],
        phase='smoke' if smoke else 'timing', performance_timing_eligible=not smoke)
    json_write(output/'histories'/(run_key+'.json'), dict(case=case, config=settings,
               problem_metadata=metadata, metrics=result['metrics'], history=result['history'],
               model_history=result['model_history']))
    json_write(output/'records'/(run_key+'.json'), row)
    print(json.dumps(dict(event='case_complete', **row)), flush=True)
    return row


def run(args):
    environment = configure(args.device, args.expected_gpu)
    p = plan(args.smoke)
    if args.smoke and args.device != 'cpu':
        raise ValueError('Small local --smoke checks use CPU only.')
    output = Path(args.output or HERE / ('checks_cpu' if args.smoke else 'results_'+args.expected_gpu))
    output.mkdir(parents=True, exist_ok=True)
    for folder in ('source', 'records', 'histories', 'solutions', 'warmup'):
        (output/folder).mkdir(exist_ok=True)
    manifest = dict(p, environment=environment, formal_execution_started=not args.smoke)
    if (output/'manifest.json').exists():
        if json.loads((output/'manifest.json').read_text(encoding='utf-8')) != manifest:
            raise RuntimeError('Existing manifest differs; previous observations were not overwritten.')
    json_write(output/'manifest.json', manifest)
    for name in SOURCE_NAMES:
        (output/'source'/name).write_bytes(source_path(name).read_bytes())
    if args.single_case is not None:
        case = p['cases'][args.single_case]
        import torch
        try:
            return run_one(case, p['settings'], args.device, output, smoke=args.smoke)
        except torch.cuda.OutOfMemoryError as exc:
            row = dict(case, run_key=key(case), status='cuda_out_of_memory', error=str(exc),
                       performance_timing_eligible=False)
            json_write(output/'records'/(key(case)+'.json'), row)
            print(json.dumps(dict(event='case_failed', **row)), flush=True)
            return row
    rows = []
    for i, case in enumerate(p['cases']):
        run_key = key(case)
        record_path = output/'records'/(run_key+'.json')
        if record_path.exists():
            row = json.loads(record_path.read_text(encoding='utf-8'))
        else:
            print(json.dumps(dict(event='case_start', progress=f'{i+1}/{len(p["cases"])}', **case)), flush=True)
            estimate = 8*case['N']*(p['settings']['m']+case['index']+1+12)
            budget = int(environment.get('gpu_total_bytes', 2**63)*p['memory_budget_fraction'])
            if case['method'] == 'dgmres' and estimate > budget:
                row = dict(case, run_key=run_key, status='skipped_memory_budget',
                           estimated_full_vector_bytes=estimate, memory_budget_bytes=budget,
                           performance_timing_eligible=False)
                json_write(record_path, row)
            else:
                command = [sys.executable, str(Path(__file__).resolve()), '--smoke' if args.smoke else '--run',
                           '--device', args.device, '--output', str(output), '--single-case', str(i)]
                if args.expected_gpu:
                    command += ['--expected-gpu', args.expected_gpu]
                try:
                    process = subprocess.run(command, timeout=1500, check=False)
                    if process.returncode:
                        raise RuntimeError('Child process exit '+str(process.returncode))
                    row = json.loads(record_path.read_text(encoding='utf-8'))
                except subprocess.TimeoutExpired:
                    row = dict(case, run_key=run_key, status='process_time_limit',
                               time_limit_seconds=1500, performance_timing_eligible=False)
                    json_write(record_path, row)
                except (RuntimeError, FileNotFoundError) as exc:
                    row = dict(case, run_key=run_key, status='execution_failed', error=str(exc),
                               performance_timing_eligible=False)
                    json_write(record_path, row)
                    if args.smoke:
                        raise
        rows.append(row)
        (output/'results.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
        json_write(output/'summary.json', dict(planned_runs=len(p['cases']), recorded_cases=len(rows),
            completed_solves=sum('true_relative_residual' in r for r in rows),
            converged=sum(bool(r.get('residual_success')) for r in rows),
            all_cases_recorded=len(rows)==len(p['cases']), environment=environment))
        print(json.dumps(dict(event='recorded', **row)), flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    parser.add_argument('--device', choices=('cpu','cuda'))
    parser.add_argument('--expected-gpu', choices=('A100','L4','T4'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--single-case', type=int)
    args=parser.parse_args()
    if not (args.run or args.smoke):
        json_write(args.output or HERE/'experiment_plan.json', plan())
        print(json.dumps(dict(planned_runs=30, orders=list(range(3,9)), formal_started=False)))
    else:
        if args.device is None:
            parser.error('Specify hardware with --device; CUDA also requires --expected-gpu.')
        run(args)


if __name__=='__main__':
    main()
