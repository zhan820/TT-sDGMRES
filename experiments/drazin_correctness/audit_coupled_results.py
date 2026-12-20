"""Independently validate saved coupled Drazin experiment results.

This script never invokes a solver. It reconstructs the four matrix-free
problems on the CPU and checks the saved solution vectors. Formal timing
observations and per-iterate diagnostics remain separate.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
SOURCES = ('coupled_problem.py', 'solvers.py', 'tt_ops.py', 'run_coupled_experiment.py')
COORDINATES = ('cycle', 'arnoldi_step', 'correction_dim', 'total_arnoldi_steps')
METHODS = ('dgmres', 'tt_dgmres', 'tt_sdgmres')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_jsonl(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()] if path.exists() else []


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key_for(case):
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]


def coordinates(points):
    return [tuple(int(point[k]) for k in COORDINATES) for point in points]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right, *, rtol=2e-7, atol=2e-12):
    return math.isclose(float(left), float(right), rel_tol=rtol, abs_tol=atol)


def finite_nonnegative(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def load_batch(directory, phase):
    directory = Path(directory)
    manifest = read_json(directory/'manifest.json')
    check(manifest['phase'] == phase, f'{directory}: unexpected phase')
    check(manifest['formal_execution_started'] is True, f'{phase}: not a formal batch')
    check(manifest['environment']['device'] == 'cuda', f'{phase}: expected CUDA observations')
    check(manifest['environment']['dtype'] == 'float64', f'{phase}: expected float64')
    planned = {key_for(case): case for case in manifest['cases']}
    expected_count = 20 if phase == 'timing' else 12
    check(len(planned) == len(manifest['cases']) == manifest['runs'] == expected_count,
          f'{phase}: wrong plan size or duplicate case')
    configurations = {(int(c['N']), float(c['convection'])) for c in planned.values()}
    check(configurations == {(20480, 2.), (20480, 8.), (163840, 2.), (163840, 8.)},
          f'{phase}: expected the four agreed configurations')
    for dimension, convection in configurations:
        for method in METHODS:
            actual = sorted(c['seed'] for c in planned.values()
                            if c['N'] == dimension and c['convection'] == convection
                            and c['method'] == method)
            expected = [0, 1, 2] if phase == 'timing' and method == 'tt_sdgmres' else [0]
            check(actual == expected, f'{phase}: incorrect method/seed coverage')
    frozen_hashes = {}
    for name in SOURCES:
        frozen_hashes[name] = digest(directory/'source'/name)
        check(frozen_hashes[name] == manifest['sources'][name], f'{phase}: source hash mismatch: {name}')
    rows = read_jsonl(directory/'results.jsonl')
    failures = read_jsonl(directory/'failed_cases.jsonl')
    by_key, failed_by_key, histories = {}, {}, {}
    provenance = {'manifest.json': digest(directory/'manifest.json')}
    for filename in ('results.jsonl', 'results.csv', 'failed_cases.jsonl', 'summary.json', 'warmup.json'):
        if (directory/filename).exists():
            provenance[filename] = digest(directory/filename)
    for failure in failures:
        key = failure['run_key']
        check(key in planned and key not in failed_by_key, f'{phase}: duplicate/unplanned failure')
        check(failure['status'] == 'cuda_out_of_memory' and failure['phase'] == phase,
              f'{phase}: unexpected failure type')
        check(all(failure.get(k) == v for k, v in planned[key].items()), f'{phase}: failure case mismatch')
        failed_by_key[key] = failure
    for row in rows:
        key = row['run_key']
        check(key in planned and key not in by_key and key not in failed_by_key,
              f'{phase}: duplicate/unplanned result')
        check(all(row.get(k) == v for k, v in planned[key].items()), f'{key}: result case mismatch')
        check(row['phase'] == phase, f'{key}: incorrect result phase')
        check(row['performance_timing_eligible'] is (phase == 'timing'), f'{key}: timing eligibility mismatch')
        for field in ('true_relative_residual', 'relative_solution_error', 'relative_null_pollution',
                      'solver_seconds', 'solve_call_seconds', 'peak_gpu_allocated_bytes', 'peak_basis_bytes'):
            check(finite_nonnegative(row[field]), f'{key}: invalid {field}')
        check(row['residual_success'] == (row['true_relative_residual'] <= manifest['settings']['tol']),
              f'{key}: residual success flag mismatch')
        if phase == 'timing':
            check(row['solve_call_seconds'] >= row['solver_seconds'] > 0,
                  f'{key}: inconsistent timing scope')
        history_file = directory/'histories'/(key+'.json')
        history = read_json(history_file)
        check(history['case'] == planned[key], f'{key}: history case mismatch')
        check(history['config'] == dict(manifest['settings'], seed=planned[key]['seed']),
              f'{key}: history settings differ from manifest')
        metadata = history['problem_metadata']
        check(metadata['dense_matrix_constructed'] is False, f'{key}: a full matrix was constructed')
        check(metadata['dimension'] == row['N'] and metadata['regular_block_size'] == row['N']//5,
              f'{key}: problem dimension mismatch')
        check(metadata['operator_mpo_ranks'] == row['operator_mpo_ranks'], f'{key}: MPO ranks mismatch')
        checks = history['history']
        model = history['model_history']
        trace = history['true_residual_history']
        check(bool(checks) and bool(model), f'{key}: missing residual records')
        check(coordinates(checks)[0] == (0, 0, 0, 0), f'{key}: missing initial check')
        check(checks[-1]['total_arnoldi_steps'] == row['iterations'], f'{key}: final iteration mismatch')
        check(close(checks[-1]['true_relative_residual'], row['true_relative_residual']),
              f'{key}: terminal residual mismatch')
        model_coords = coordinates(model)
        check(all(b[-1] > a[-1] for a, b in zip(model_coords, model_coords[1:])),
              f'{key}: non-increasing model iteration sequence')
        check(set(coordinates(checks)[1:]).issubset(set(model_coords)), f'{key}: check absent from model sequence')
        if phase == 'diagnostic_trace':
            check(coordinates(trace) == [(0, 0, 0, 0)] + model_coords,
                  f'{key}: trace does not cover every least-squares candidate')
            check(close(trace[-1]['true_relative_residual'], row['true_relative_residual']),
                  f'{key}: diagnostic terminal residual mismatch')
        else:
            check(not trace, f'{key}: diagnostic reconstruction was enabled during timing')
        for point in checks + trace:
            check(finite_nonnegative(point['true_relative_residual']), f'{key}: invalid residual point')
        solution = directory/'solutions'/(key+'.npy')
        check(solution.exists(), f'{key}: missing saved solution')
        provenance['histories/'+key+'.json'] = digest(history_file)
        provenance['solutions/'+key+'.npy'] = digest(solution)
        by_key[key], histories[key] = row, history
    missing = sorted(set(planned)-set(by_key)-set(failed_by_key))
    check(not missing, f'{phase}: {len(missing)} planned runs have no result or failure record: {missing}')
    summary = read_json(directory/'summary.json')
    check(summary['all_cases_attempted'] is True and summary['planned_runs'] == expected_count,
          f'{phase}: batch is not complete')
    check(summary['runs'] == len(rows) and summary['out_of_memory_cases'] == len(failures),
          f'{phase}: summary count mismatch')
    check(summary['residual_successes'] == sum(row['residual_success'] for row in rows),
          f'{phase}: summary success count mismatch')
    return dict(directory=directory, manifest=manifest, rows=rows, failures=failures,
                by_key=by_key, failed_by_key=failed_by_key, histories=histories,
                source_hashes=frozen_hashes, provenance=provenance)


def load_frozen_problem(source_directory):
    """Load the archived construction in an isolated package, never its solver."""
    package_name = '_coupled_result_audit_frozen'
    package = types.ModuleType(package_name)
    package.__path__ = [str(source_directory)]
    sys.modules[package_name] = package
    for name in ('tt_ops', 'coupled_problem'):
        qualified = package_name+'.'+name
        spec = importlib.util.spec_from_file_location(qualified, source_directory/(name+'.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
    return sys.modules[package_name+'.coupled_problem'].make_problem


def audit(timing_directory, trace_directory):
    import numpy as np
    import torch
    timing = load_batch(timing_directory, 'timing')
    trace = load_batch(trace_directory, 'diagnostic_trace')
    check(timing['source_hashes'] == trace['source_hashes'], 'Frozen source differs across phases')
    check(timing['manifest']['environment'] == trace['manifest']['environment'], 'Execution environments differ')
    settings = lambda b: {k: v for k, v in b['manifest']['settings'].items() if k != 'record_true_each_step'}
    check(settings(timing) == settings(trace), 'Numerical settings differ across phases')
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    make_problem = load_frozen_problem(timing['directory']/'source')
    problems, inputs, recomputed = {}, {}, []
    construction_fields = ('n', 'physical_order', 'index', 'convection', 'diffusion',
                           'coupling', 'shift', 'interaction_terms', 'zero_amplitude')
    with torch.inference_mode():
        for batch in (timing, trace):
            for row in batch['rows']:
                key = row['run_key']
                family = (row['N'], row['convection'])
                descriptor = {field: row[field] for field in construction_fields}
                descriptor['seed'] = row['problem_seed']
                if family not in problems:
                    problem = make_problem(**descriptor, device='cpu')
                    check(not isinstance(problem['A_operator'], torch.Tensor), 'Expected matrix-free operator')
                    check(problem['metadata']['dense_matrix_constructed'] is False, 'Dense matrix construction reported')
                    problems[family] = problem
                    inputs[family] = descriptor
                check(inputs[family] == descriptor, f'{key}: methods do not use the same problem')
                problem = problems[family]
                vector = np.load(batch['directory']/'solutions'/(key+'.npy'), allow_pickle=False)
                check(vector.shape == (row['N'],) and vector.dtype == np.float64,
                      f'{key}: saved vector shape/dtype mismatch')
                check(np.isfinite(vector).all(), f'{key}: nonfinite saved solution')
                x = torch.from_numpy(vector)
                operator, rhs, reference = problem['A_operator'], problem['b_dense'], problem['x_reference']
                transformed = rhs - operator @ x
                transformed_rhs = rhs
                for _ in range(row['index']):
                    transformed = operator @ transformed
                    transformed_rhs = operator @ transformed_rhs
                norm = torch.linalg.vector_norm
                residual = float(norm(transformed)/norm(transformed_rhs))
                error = float(norm(x-reference)/norm(reference))
                coefficients = problem['similarity_inverse'] @ x.reshape(5, -1)
                coefficients[0] = 0
                pollution = float(norm(problem['similarity'] @ coefficients)/norm(reference))
                values = {'true_relative_residual': residual, 'relative_solution_error': error,
                          'relative_null_pollution': pollution}
                comparison = {}
                for field, value in values.items():
                    comparison[field] = {'recomputed_cpu': value, 'recorded_gpu': row[field],
                                         'absolute_difference': abs(value-row[field])}
                    check(close(value, row[field]), f'{key}: independent CPU {field} differs: {value} vs {row[field]}')
                recomputed.append({'run_key': key, 'phase': row['phase'], 'N': row['N'],
                    'convection': row['convection'], 'method': row['method'], 'seed': row['seed'],
                    'residual_success': row['residual_success'], 'metrics': comparison})
    paired = []
    for case in trace['manifest']['cases']:
        key = key_for(case)
        failed = [b['manifest']['phase'] for b in (timing, trace) if key in b['failed_by_key']]
        if failed:
            paired.append({'run_key': key, 'status': 'not_comparable_due_to_recorded_oom', 'failure_phases': failed})
            continue
        left, right = timing['by_key'][key], trace['by_key'][key]
        for field in ('iterations', 'cycles', 'status', 'residual_success', 'projection_count', 'round_calls'):
            check(left[field] == right[field], f'{key}: diagnostic pass changed {field}')
        for field in ('true_relative_residual', 'relative_solution_error', 'relative_null_pollution'):
            check(close(left[field], right[field]), f'{key}: diagnostic terminal {field} differs')
        lh, rh = timing['histories'][key], trace['histories'][key]
        check(coordinates(lh['model_history']) == coordinates(rh['model_history']),
              f'{key}: diagnostic pass changed least-squares iteration sequence')
        check(lh['config'] == dict(rh['config'], record_true_each_step=False),
              f'{key}: diagnostic pass changed numerical configuration')
        lx = np.load(timing['directory']/'solutions'/(key+'.npy'), allow_pickle=False)
        rx = np.load(trace['directory']/'solutions'/(key+'.npy'), allow_pickle=False)
        relative_difference = float(np.linalg.norm(lx-rx)/max(np.linalg.norm(lx), np.finfo(float).tiny))
        check(relative_difference <= 2e-10, f'{key}: diagnostic pass changed saved solution: {relative_difference}')
        paired.append({'run_key': key, 'status': 'passed', 'iterations': left['iterations'],
                       'solution_relative_difference': relative_difference,
                       'trace_points': len(rh['true_residual_history'])})
    failures = timing['failures'] + trace['failures']
    return {'passed': True, 'all_planned_cases_accounted_for': True,
        'purpose': 'Independent CPU verification of saved GPU solutions; no solver was run',
        'environment': timing['manifest']['environment'],
        'counts': {b['manifest']['phase']: {'planned': b['manifest']['runs'], 'returned': len(b['rows']),
                  'out_of_memory': len(b['failures']), 'residual_successes': sum(r['residual_success'] for r in b['rows'])}
                  for b in (timing, trace)},
        'four_identical_problem_definitions': [dict(N=k[0], convection=k[1], parameters=v) for k, v in inputs.items()],
        'source_hashes': timing['source_hashes'],
        'independent_recomputation_tolerance': {'relative': 2e-7, 'absolute': 2e-12},
        'paired_solution_relative_tolerance': 2e-10,
        'recomputed_solutions': recomputed, 'timing_trace_pairs': paired,
        'recorded_failures': failures,
        'matrix_free_check': 'Archived construction returns a matrix-free operator; dense_matrix_constructed=False for all four inputs; no dense oracle or solver is imported or invoked.',
        'data_hashes': {b['manifest']['phase']: b['provenance'] for b in (timing, trace)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timing', type=Path, default=HERE/'results_coupled_timing_cuda')
    parser.add_argument('--trace', type=Path, default=HERE/'results_coupled_diagnostic_trace_cuda')
    parser.add_argument('--output', type=Path, default=HERE/'audit_coupled.json')
    args = parser.parse_args()
    try:
        report = audit(args.timing, args.trace)
    except Exception as error:
        report = {'passed': False, 'error_type': type(error).__name__, 'error': str(error),
                  'purpose': 'Independent audit failed; this is not a convergence failure classification.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({'passed': report['passed'], 'output': str(args.output),
                      **({'counts': report['counts']} if report['passed'] else {'error': report['error']})}, ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
