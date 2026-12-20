"""Prepare or explicitly run the larger coupled Drazin experiment.

Default invocation writes a plan and performs no numerical experiment.
--smoke is a small CPU correctness check; --run requires a chosen device.
Timing runs and per-iterate diagnostic runs have separate result directories.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import itertools
import json
from pathlib import Path
import platform
import re
import sys
import time

HERE = Path(__file__).resolve().parent
METHODS = ('dgmres', 'tt_dgmres', 'tt_sdgmres')
SOURCES = ('coupled_problem.py', 'solvers.py', 'tt_ops.py', 'run_coupled_experiment.py')


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


def source_hashes():
    return {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in SOURCES}


def gpu_model_matches(actual, expected):
    """Accept A100-SXM4-40GB, but not different models such as L40 or T400."""
    return re.search(r'(?<![A-Z0-9])'+re.escape(expected.upper())+r'(?![A-Z0-9])',
                     actual.upper()) is not None


def make_plan(smoke=False, trace=False):
    sizes = ((4, 3),) if smoke else ((8, 4), (8, 5))
    velocities = (2.0,) if smoke else (2.0, 8.0)
    cases = []
    for (n, order), convection, method in itertools.product(sizes, velocities, METHODS):
        seeds = (0, 1, 2) if method == 'tt_sdgmres' and not (smoke or trace) else (0,)
        for seed in seeds:
            cases.append({'n': n, 'physical_order': order, 'N': 5*n**order,
                'regular_block_size': n**order, 'index': 2, 'convection': convection,
                'diffusion': 0.05, 'coupling': 4.0, 'shift': 0.1,
                'interaction_terms': 12, 'zero_amplitude': 1.0,
                'problem_seed': 1729, 'method': method, 'seed': seed})
    settings = {'m': 40, 'max_cycles': 20,
        'window': 2, 'tol': 1e-8, 'eps_basis': 1e-12, 'eps_solution': 1e-12,
        'eps_initial': 1e-14, 'sketch_rows': 256,
        'sketch_rank': 16, 'record_true_each_step': bool(trace or smoke)}
    return {'experiment': 'Coupled convection-diffusion Drazin solution',
        'phase': 'cpu_correctness_check' if smoke else ('diagnostic_trace' if trace else 'timing'),
        'cases': cases, 'runs': len(cases), 'settings': settings,
        'formal_execution_started': False,
        'residual': 'norm(A^a(b-Ax))/norm(A^a b)',
        'solution_error': 'norm(x-x_D)/norm(x_D)',
        'baseline': 'ordinary full-vector DGMRES with matrix-free Kronecker-sum/products',
        'timing_scope': 'solver_seconds excludes the initial input consistency check; solve_call_seconds is synchronized wall time for the complete solve call, including that check, initialization, restart TT-SVD and actual residual certification; both exclude problem construction and exports',
        'storage_scope': 'basis bytes reported separately from total GPU allocation, which includes full-vector certification inputs',
        'trace_policy': 'record every least-squares candidate in a separate diagnostic pass; do not use diagnostic timings as performance evidence',
        'sources': source_hashes()}


def gpu_warmup(output, environment):
    """Warm all three solver paths on N=320, outside formal measurements."""
    import torch
    from coupled_problem import make_problem
    from solvers import solve
    print(json.dumps({'event':'warmup_start','N':320,'formal_result':False}), flush=True)
    problem = make_problem(n=4, physical_order=3, index=2, convection=2.0,
                           seed=1729, device='cuda')
    config = dict(make_plan(smoke=True)['settings'], record_true_each_step=False, seed=0)
    rows = []
    for method in METHODS:
        result = solve(method, problem['A_operator'], problem['A_mpo'],
                       problem['b_dense'], problem['b_tt'], 2, config)
        torch.cuda.synchronize()
        error = float(torch.linalg.vector_norm(result['solution_dense']-problem['x_reference'])
                      / torch.linalg.vector_norm(problem['x_reference']))
        row = {'method':method,'N':320,'status':result['status'],
               'iterations':result['iterations'], 'true_relative_residual':result['true_relative_residual'],
               'relative_solution_error':error,'formal_result':False}
        rows.append(row)
        del result
    path = Path(output)/'warmup.json'
    payload = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {
        'purpose':'N=320 GPU warmup and correctness check; not formal performance evidence',
        'attempts':[]}
    payload['attempts'].append({'environment':environment,'records':rows})
    write_json(path, payload)
    if any(r['status'] != 'converged' or r['true_relative_residual'] > config['tol']
           or not r['relative_solution_error'] < 1e-5 for r in rows):
        raise RuntimeError('Small GPU warmup correctness check failed; see warmup.json.')
    del problem
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps({'event':'warmup_finished','cases':3,'formal_result':False}), flush=True)


def execute_case(case, config, phase, device, smoke, output):
    """Keep tensors in a local frame so an OOM can release the complete case."""
    import numpy as np
    import torch
    import tt_ops as tt
    from coupled_problem import make_problem, dense_oracle_checks
    from solvers import solve

    key = hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]
    begun = time.perf_counter()
    problem = make_problem(**{k: case[k] for k in ('n','physical_order','index','convection',
        'diffusion','coupling','shift','interaction_terms','zero_amplitude')},
        seed=case['problem_seed'], device=device)
    if device == 'cuda':
        torch.cuda.synchronize()
    preparation_seconds = time.perf_counter()-begun
    if smoke:
        checks = dense_oracle_checks(problem)
        for field in ('mpo_matrix_relative_error', 'drazin_reference_relative_error',
                      'reference_transformed_relative_residual'):
            assert checks[field] < 1e-10, (field, checks[field])
    if device == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    solve_started = time.perf_counter()
    result = solve(case['method'], problem['A_operator'], problem['A_mpo'],
                   problem['b_dense'], problem['b_tt'], case['index'], config)
    if device == 'cuda':
        torch.cuda.synchronize()
    solve_call_seconds = time.perf_counter()-solve_started
    peak = torch.cuda.max_memory_allocated() if device == 'cuda' else None
    x, reference = result['solution_dense'], problem['x_reference']
    error = float(torch.linalg.vector_norm(x-reference)/torch.linalg.vector_norm(reference))
    coordinates = problem['similarity_inverse'] @ x.reshape(5,-1)
    coordinates[0] = 0
    null_part = problem['similarity'] @ coordinates
    pollution = float(torch.linalg.vector_norm(null_part)/torch.linalg.vector_norm(reference))
    row = dict(case, run_key=key, phase=phase, status=result['status'],
        residual_success=result['true_relative_residual'] <= config['tol'],
        true_relative_residual=result['true_relative_residual'], relative_solution_error=error,
        relative_null_pollution=pollution, iterations=result['iterations'], cycles=result['cycles'],
        solver_seconds=result['seconds'], solve_call_seconds=solve_call_seconds,
        preparation_seconds=preparation_seconds, performance_timing_eligible=phase=='timing',
        peak_gpu_allocated_bytes=peak, peak_basis_bytes=result['metrics']['peak_basis_bytes'],
        projection_count=result['metrics']['projection_count'], round_calls=result['metrics']['round_calls'],
        max_tt_rank=result['metrics']['max_tt_rank'],
        operator_mpo_ranks=problem['metadata']['operator_mpo_ranks'],
        operator_mpo_storage_bytes=tt.storage(problem['A_mpo']),
        matrix_free_operator_storage_bytes=problem['A_operator'].storage_bytes)
    write_json(output/'histories'/(key+'.json'), {'case':case, 'config':config,
        'problem_metadata':problem['metadata'], 'metrics':result['metrics'],
        'solve_call_seconds':solve_call_seconds,
        'history':result['history'], 'model_history':result['model_history'],
        'true_residual_history':result['true_residual_history']})
    np.save(output/'solutions'/(key+'.npy'), x.detach().cpu().numpy(), allow_pickle=False)
    if smoke:
        assert row['residual_success'] and error < 1e-5, row
        assert len(result['true_residual_history']) == len(result['model_history'])+1
    return row


def run(args):
    import torch

    smoke = args.smoke
    device = args.device or ('cpu' if smoke else None)
    if device is None:
        raise ValueError('Formal execution requires an explicit --device cpu or cuda.')
    if smoke and device != 'cpu':
        raise ValueError('--smoke is a small CPU check only.')
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    environment = {'device': device, 'torch': torch.__version__, 'python': sys.version,
                   'platform': platform.platform(), 'dtype': 'float64', 'cpu_threads': 2}
    if device == 'cuda':
        if not args.expected_gpu:
            raise ValueError('Select hardware explicitly with --expected-gpu A100, L4, or T4.')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; no fallback.')
        actual = torch.cuda.get_device_name(0)
        if not gpu_model_matches(actual, args.expected_gpu):
            raise RuntimeError(f'Requested {args.expected_gpu}, allocated {actual}; stopped.')
        environment.update(gpu=actual, cuda=torch.version.cuda)
        torch.backends.cuda.matmul.allow_tf32 = False
    elif args.expected_gpu:
        raise ValueError('--expected-gpu requires --device cuda.')
    plan = make_plan(smoke, args.trace)
    phase = plan['phase']
    output = args.output or HERE/('checks_coupled_n320' if smoke else 'results_coupled_'+phase+'_'+device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(plan, environment=environment, formal_execution_started=not smoke)
    manifest_file = output/'manifest.json'
    if manifest_file.exists() and json.loads(manifest_file.read_text(encoding='utf-8')) != manifest:
        raise RuntimeError('Existing manifest differs; no prior results overwritten.')
    write_json(manifest_file, manifest)
    (output/'source').mkdir(exist_ok=True)
    (output/'histories').mkdir(exist_ok=True)
    (output/'solutions').mkdir(exist_ok=True)
    for name in SOURCES:
        (output/'source'/name).write_bytes((HERE/name).read_bytes())
    log = output/'results.jsonl'
    records = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()] if log.exists() else []
    failure_log = output/'failed_cases.jsonl'
    failures = [json.loads(line) for line in failure_log.read_text(encoding='utf-8').splitlines()] if failure_log.exists() else []
    done = {record['run_key'] for record in records} | {record['run_key'] for record in failures}
    print(json.dumps({'phase': phase, 'runs': plan['runs'], 'already_recorded': len(records),
                      'previous_failures':len(failures), 'environment': environment}), flush=True)
    if device == 'cuda' and len(done) < len(plan['cases']):
        gpu_warmup(output, environment)
    for number, case in enumerate(plan['cases'], 1):
        key = hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]
        if key in done:
            continue
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()
        print(json.dumps({'event':'case_start','progress':f'{number}/{len(plan["cases"])}',
                          'phase':phase,'run_key':key,'case':case}), flush=True)
        config = dict(plan['settings'], seed=case['seed'])
        failure = None
        try:
            row = execute_case(case, config, phase, device, smoke, output)
        except torch.cuda.OutOfMemoryError as error:
            if device != 'cuda':
                raise
            failure = dict(case, run_key=key, phase=phase, status='cuda_out_of_memory',
                           error=str(error), environment=environment, performance_timing_eligible=False)
        # The exception and its tensor-owning traceback are released before GC.
        if failure is not None:
            gc.collect()
            torch.cuda.empty_cache()
            with failure_log.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(failure, ensure_ascii=False)+'\n')
            failures.append(failure)
            print(json.dumps({'event':'case_failed', **failure}), flush=True)
            continue
        with log.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        records.append(row)
        with (output/'results.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
        print(json.dumps(row), flush=True)
    write_json(output/'summary.json', {'phase':phase, 'runs':len(records),
        'planned_runs':plan['runs'], 'out_of_memory_cases':len(failures),
        'all_cases_attempted':len(records)+len(failures)==plan['runs'],
        'residual_successes':sum(r['residual_success'] for r in records),
        'formal_performance_results':phase=='timing'})
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--device', choices=('cpu','cuda'))
    parser.add_argument('--expected-gpu', choices=('A100','L4','T4'))
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--output', type=Path)
    args=parser.parse_args()
    if not (args.smoke or args.run):
        path=args.output or HERE/'coupled_experiment_plan.json'
        plan=make_plan(trace=args.trace); write_json(path,plan)
        print(json.dumps({'plan':str(path),'runs':plan['runs'],'sizes':sorted({c['N'] for c in plan['cases']}),
                          'formal_execution_started':False},ensure_ascii=False))
    else:
        run(args)


if __name__=='__main__':
    main()
