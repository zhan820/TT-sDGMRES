"""Audit recorded experiment 2 data without rerunning a Krylov solve.

The compact Colab export contains logs and frozen source, but no solution
arrays.  This script distinguishes log consistency from independent CPU
evaluation of a saved solution.  Missing solution arrays never count as a
successful numerical recomputation.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys

METHODS = ('dgmres', 'tt_dgmres', 'tt_sdgmres')
CASE_FIELDS = ('n', 'order', 'N', 'method', 'seed', 'problem_seed', 'index', 'cp_rank')
NO_SOLUTION = {'skipped_memory_budget', 'cuda_out_of_memory', 'process_time_limit', 'execution_failed'}
SOLVED = {'converged', 'cycle_limit', 'time_limit', 'nonfinite_iterate', 'zero_transformed_rhs'}


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def case_key(case):
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]


def finite_nonnegative(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def close(left, right, *, rel=1e-7, absolute=5e-14):
    return (finite_nonnegative(left) and finite_nonnegative(right)
            and math.isclose(left, right, rel_tol=rel, abs_tol=absolute))


class Checks:
    def __init__(self):
        self.errors = []
        self.warnings = []
        self.passed_checks = 0

    def require(self, condition, message):
        if condition:
            self.passed_checks += 1
        else:
            self.errors.append(message)


def comparisons(rows):
    """Ratios use measured, available cases; missing baselines are not inferred."""
    grouped = collections.defaultdict(list)
    for row in rows:
        if row.get('status') in SOLVED and finite_nonnegative(row.get('solve_call_seconds')):
            grouped[(row['N'], row['method'])].append(row)
    answer = []
    for size in sorted({r['N'] for r in rows}):
        for base_method, target_method in (('dgmres', 'tt_dgmres'), ('dgmres', 'tt_sdgmres'),
                                            ('tt_dgmres', 'tt_sdgmres')):
            base, target = grouped[(size, base_method)], grouped[(size, target_method)]
            if not base or not target:
                answer.append(dict(N=size, baseline=base_method, target=target_method,
                                   status='no_measured_pair'))
                continue
            all_converged = all(r.get('residual_success') for r in base+target)
            item = dict(N=size, baseline=base_method, target=target_method,
                        status='measured_pair', all_included_runs_converged=all_converged,
                        baseline_seeds=[r['seed'] for r in base], target_seeds=[r['seed'] for r in target],
                        time_ratio_interpretation='time_to_residual_tolerance' if all_converged else 'termination_time_only')
            for metric, label in (('solve_call_seconds', 'time_ratio'),
                                  ('peak_basis_bytes', 'basis_storage_ratio'),
                                  ('peak_gpu_allocated_bytes', 'allocated_gpu_peak_ratio')):
                left = [r[metric] for r in base if finite_nonnegative(r.get(metric))]
                right = [r[metric] for r in target if finite_nonnegative(r.get(metric))]
                if left and right and statistics.median(right) > 0:
                    item[label] = statistics.median(left)/statistics.median(right)
            item['ratio_definition'] = 'median(baseline)/median(target); random seeds are not repeated timing trials'
            answer.append(item)
    return answer


def frozen_modules(folder):
    """Load only the verified snapshot; never import the running solver."""
    source = folder/'source'
    old_tt = sys.modules.get('tt_ops')
    spec = importlib.util.spec_from_file_location('tt_ops', source/'tt_ops.py')
    tt = importlib.util.module_from_spec(spec)
    sys.modules['tt_ops'] = tt
    spec.loader.exec_module(tt)
    try:
        spec = importlib.util.spec_from_file_location('_storage_audit_problem', source/'problem.py')
        problem = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(problem)
    finally:
        if old_tt is not None:
            sys.modules['tt_ops'] = old_tt
        else:
            sys.modules.pop('tt_ops', None)
    return tt, problem


def recompute_solution(folder, row, modules, max_dense_elements):
    """Evaluate a saved iterate on CPU, without computing a new iterate."""
    import numpy as np
    import torch
    tt, problem_module = modules
    case = {k:row[k] for k in CASE_FIELDS}
    full = row['method'] == 'dgmres'
    filename = folder/'solutions'/(row['run_key']+('.npy' if full else '.npz'))
    out = dict(run_key=row['run_key'], method=row['method'], N=row['N'])
    if not filename.exists():
        return dict(out, status='not_available_in_export', recomputed=False)
    if full and row['N'] > max_dense_elements:
        return dict(out, status='not_recomputed_dense_size_limit', recomputed=False,
                    max_dense_elements=max_dense_elements)
    torch.set_num_threads(2)
    problem = problem_module.make_problem(n=case['n'], order=case['order'], seed=case['problem_seed'],
                    cp_rank=case['cp_rank'], device='cpu', with_full=full)
    if full:
        array = np.load(filename, allow_pickle=False)
        if array.shape != (row['N'],) or array.dtype != np.float64 or not np.isfinite(array).all():
            raise ValueError('Invalid stored full solution: '+str(filename))
        x = torch.from_numpy(array.copy())
        operator, b = problem['A_operator'], problem['b_dense']
        transformed = operator @ (b-operator@x)
        relative = float(torch.linalg.vector_norm(transformed)/torch.linalg.vector_norm(operator@b))
        error = float(torch.linalg.vector_norm(x-problem['x_reference'])/
                      torch.linalg.vector_norm(problem['x_reference']))
        pollution = float(torch.abs(x.sum())/math.sqrt(row['N']))
        solution_bytes = x.numel()*x.element_size()
    else:
        with np.load(filename, allow_pickle=False) as archive:
            names = ['core_'+str(i) for i in range(case['order'])]
            if set(archive.files) != set(names):
                raise ValueError('Invalid stored TT core names: '+str(filename))
            arrays = [archive[name] for name in names]
            if any(a.ndim != 3 or a.dtype != np.float64 or not np.isfinite(a).all() for a in arrays):
                raise ValueError('Invalid stored TT core data: '+str(filename))
            x = [torch.from_numpy(a.copy()) for a in arrays]
        if (x[0].shape[0] != 1 or x[-1].shape[-1] != 1
                or any(c.shape[1] != case['n'] for c in x)
                or any(x[i].shape[-1] != x[i+1].shape[0] for i in range(len(x)-1))):
            raise ValueError('Invalid TT core dimensions: '+str(filename))
        # This path never expands the stored solution, even at N=12^8.
        operator, b = problem['A_mpo'], problem['b_tt']
        residual = tt.add(b, tt.matvec(operator, x), -1.0)
        relative = float(tt.norm(tt.matvec(operator, residual))/tt.norm(tt.matvec(operator, b)))
        reference = problem['x_reference_tt']
        error = float(tt.norm(tt.add(x, reference, -1.0))/tt.norm(reference))
        environment = x[0].new_ones(1)
        for core in x:
            environment = environment @ core.sum(dim=1)
        pollution = float(torch.abs(environment.squeeze())/math.sqrt(row['N']))
        solution_bytes = tt.storage(x)
    return dict(out, status='recomputed', recomputed=True,
                true_relative_residual=relative, relative_solution_error=error,
                relative_null_pollution=pollution, solution_storage_bytes=solution_bytes,
                stored_file_sha256=hashlib.sha256(filename.read_bytes()).hexdigest())


def audit(folder, allow_partial=False, allow_smoke=False, recompute=True, max_dense_elements=4_000_000):
    folder = Path(folder).resolve()
    checks = Checks()
    manifest = load(folder/'manifest.json')
    settings, environment = manifest['settings'], manifest['environment']
    formal = manifest.get('phase') == 'timing' and manifest.get('formal_execution_started') is True
    checks.require(formal or allow_smoke, 'Manifest is not a formal timing experiment.')
    if formal:
        checks.require(environment.get('device') == 'cuda', 'Formal GPU experiment recorded a non-CUDA device.')
        checks.require(bool(environment.get('gpu')), 'Actual GPU model is missing.')
        checks.require(environment.get('dtype') == 'float64', 'Unexpected arithmetic precision.')
        checks.require(len(manifest['cases']) == 30 and manifest.get('planned_runs') == 30,
                       'Formal plan must contain 30 cases.')
        checks.require(settings.get('record_true_each_step') is False,
                       'Diagnostic per-step reconstruction is enabled in performance data.')
    if not formal:
        checks.warnings.append('CPU smoke data are correctness checks only, not formal performance evidence.')
    source_checks = []
    for name, expected in manifest.get('sources', {}).items():
        source = folder/'source'/name
        actual = hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None
        checks.require(actual == expected, 'Frozen source hash mismatch: '+name)
        source_checks.append(dict(name=name, expected=expected, actual=actual, matched=actual==expected))
    checks.require(bool(source_checks), 'Manifest contains no frozen-source hashes.')
    rows = [json.loads(line) for line in (folder/'results.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    expected = {case_key(c):c for c in manifest['cases']}
    seen, solved, skipped = set(), [], []
    for row in rows:
        run_key = row.get('run_key')
        checks.require(run_key in expected, 'Unknown result key: '+str(run_key))
        checks.require(run_key not in seen, 'Repeated result key: '+str(run_key))
        seen.add(run_key)
        if run_key not in expected:
            continue
        case = expected[run_key]
        label = f"{run_key} {case['method']} N={case['N']} seed={case['seed']}"
        checks.require(all(row.get(k)==v for k,v in case.items()), 'Case/configuration mismatch: '+label)
        checks.require(case['N']==case['n']**case['order'], 'Dimension mismatch: '+label)
        if formal:
            checks.require(case['n']==12 and 3<=case['order']<=8 and case['index']==1,
                           'Unexpected formal problem: '+label)
            checks.require(case['seed'] in ((0,1,2) if case['method']=='tt_sdgmres' else (0,)),
                           'Unexpected method seed: '+label)
        record = folder/'records'/(run_key+'.json')
        checks.require(record.is_file() and load(record)==row, 'Per-run record differs from results.jsonl: '+label)
        status = row.get('status')
        checks.require(status in NO_SOLUTION|SOLVED, 'Unknown status: '+label)
        if status in NO_SOLUTION:
            checks.require(row.get('performance_timing_eligible') is False, 'Unrun/failed case marked as timing evidence: '+label)
            checks.require('solve_call_seconds' not in row, 'Unrun/failed case has a fabricated solve time: '+label)
            if status == 'skipped_memory_budget':
                estimate=8*case['N']*(settings['m']+case['index']+1+12)
                budget=int(environment['gpu_total_bytes']*manifest['memory_budget_fraction'])
                checks.require(case['method']=='dgmres' and estimate>budget, 'Memory skip does not follow budget: '+label)
                checks.require(row.get('estimated_full_vector_bytes')==estimate and row.get('memory_budget_bytes')==budget,
                               'Recorded memory estimate/budget differs: '+label)
                skipped.append(dict(N=case['N'], order=case['order'], estimated_bytes=estimate, budget_bytes=budget))
            continue
        solved.append(row)
        checks.require(row.get('phase')==manifest['phase'] or not formal, 'Phase mismatch: '+label)
        checks.require(row.get('performance_timing_eligible') is True or not formal,
                       'Completed formal solve lacks timing eligibility: '+label)
        if not formal and row.get('performance_timing_eligible'):
            checks.warnings.append('Historical smoke row has timing flag true; excluded from formal comparisons: '+run_key)
        for field in ('true_relative_residual','relative_solution_error','relative_null_pollution',
                      'solve_call_seconds','solver_seconds','construction_seconds','peak_basis_bytes',
                      'operator_storage_bytes','solution_storage_bytes','input_storage_bytes','max_tt_rank'):
            checks.require(finite_nonnegative(row.get(field)), 'Nonfinite/negative '+field+': '+label)
        if formal:
            checks.require(finite_nonnegative(row.get('peak_gpu_allocated_bytes')), 'GPU peak is missing: '+label)
            if finite_nonnegative(row.get('peak_gpu_allocated_bytes')):
                checks.require(row['peak_gpu_allocated_bytes']>=row['input_storage_bytes'],
                               'GPU peak smaller than resident input arrays: '+label)
        success=bool(row.get('residual_success'))
        checks.require(success==(status in ('converged','zero_transformed_rhs')), 'Status/success mismatch: '+label)
        if success:
            checks.require(row['true_relative_residual']<=settings['tol']*(1+1e-8), 'Claimed convergence exceeds tolerance: '+label)
        checks.require(row['iterations']<=settings['max_cycles']*(settings['m']+case['index']),
                       'Arnoldi count exceeds iteration budget: '+label)
        checks.require(0<=row.get('solution_arnoldi_step',row['iterations'])<=row['iterations'],
                       'Certified iterate step outside attempted steps: '+label)
        checks.require(row['solve_call_seconds']+1e-5>=row['solver_seconds'], 'Outer timing smaller than solver timing: '+label)
        hist_file=folder/'histories'/(run_key+'.json')
        checks.require(hist_file.is_file(), 'Missing history: '+label)
        if not hist_file.is_file():
            continue
        history=load(hist_file)
        metrics, points=history['metrics'], history['history']
        checks.require(history['case']==case and history['config']==settings, 'History configuration differs: '+label)
        checks.require(close(metrics.get('final_true_relative_residual'),row['true_relative_residual']), 'Metrics/final residual mismatch: '+label)
        checks.require(metrics.get('peak_basis_bytes')==row['peak_basis_bytes'], 'Metrics/basis storage mismatch: '+label)
        checks.require(metrics.get('final_solution_bytes')==row['solution_storage_bytes'], 'Metrics/solution storage mismatch: '+label)
        checks.require(metrics.get('full_vector_constructed_by_solver')==(case['method']=='dgmres'),
                       'Representation diagnostic disagrees with method: '+label)
        checks.require(bool(points), 'Empty residual-check history: '+label)
        if points:
            checks.require(points[0]['total_arnoldi_steps']==0 and close(points[0]['true_relative_residual'],1.0),
                           'Initial residual point is inconsistent: '+label)
            for prev, point in zip(points, points[1:]):
                checks.require(point['total_arnoldi_steps']>=prev['total_arnoldi_steps'] and point['seconds']>=prev['seconds'],
                               'History step/time order is not monotone: '+label)
                checks.require(finite_nonnegative(point.get('true_relative_residual')), 'Invalid history residual: '+label)
            checks.require(points[-1]['total_arnoldi_steps']==row.get('solution_arnoldi_step',row['iterations']),
                           'Last check does not match returned iterate: '+label)
            checks.require(close(points[-1]['true_relative_residual'],row['true_relative_residual']),
                           'History/final residual mismatch: '+label)
        meta=history['problem_metadata']
        checks.require(meta.get('dense_matrix_constructed') is False, 'Dense operator matrix was constructed: '+label)
        checks.require(meta.get('full_vectors_constructed')==(case['method']=='dgmres'), 'Input representation mismatch: '+label)
        checks.require(meta.get('operator_mpo_ranks')==[2]*(case['order']-1), 'Unexpected Neumann MPO ranks: '+label)
        if case['method']=='dgmres':
            checks.require(row['solution_storage_bytes']==8*case['N'] and row['operator_storage_bytes']==8*case['order'],
                           'Full-vector/operator storage differs from numerical arrays: '+label)
            checks.require(row['peak_basis_bytes']%(8*case['N'])==0, 'Full basis bytes are not an integer vector count: '+label)
        warm_file=folder/'warmup'/(run_key+'.json')
        checks.require(warm_file.is_file(), 'Missing warmup record: '+label)
        if warm_file.is_file():
            warm=load(warm_file)
            checks.require(warm.get('N')==216 and warm.get('formal_result') is False and warm.get('status')=='converged'
                           and warm['true_relative_residual']<=settings['tol'], 'Warmup failed or mixed with formal evidence: '+label)
    missing=sorted(set(expected)-seen)
    checks.require(not missing or allow_partial, 'Missing planned result keys: '+','.join(missing))
    if formal and environment.get('gpu')=='NVIDIA L4' and not allow_partial:
        checks.require({r['order'] for r in skipped}=={7,8}, 'L4 budget skips differ from d=7,8.')
    summary=load(folder/'summary.json')
    checks.require(summary.get('recorded_cases')==len(rows), 'Summary recorded count differs.')
    checks.require(summary.get('completed_solves')==len(solved), 'Summary completed count differs.')
    checks.require(summary.get('converged')==sum(bool(r.get('residual_success')) for r in solved), 'Summary convergence count differs.')
    numerical=[]
    if recompute and not checks.errors:
        modules=None
        for row in solved:
            ext='.npy' if row['method']=='dgmres' else '.npz'
            if not (folder/'solutions'/(row['run_key']+ext)).exists():
                numerical.append(dict(run_key=row['run_key'],status='not_available_in_export',recomputed=False))
                continue
            if modules is None:
                modules=frozen_modules(folder)
            try:
                value=recompute_solution(folder,row,modules,max_dense_elements)
                numerical.append(value)
                if value['recomputed']:
                    for field in ('true_relative_residual','relative_solution_error','relative_null_pollution'):
                        checks.require(close(value[field],row[field],rel=2e-4,absolute=2e-11),
                                       'Independent saved-solution '+field+' mismatch: '+row['run_key'])
                    checks.require(value['solution_storage_bytes']==row['solution_storage_bytes'],
                                   'Saved solution byte count mismatch: '+row['run_key'])
            except Exception as exc:
                checks.errors.append('Saved-solution recomputation failed '+row['run_key']+': '+str(exc))
    numerical_count=sum(bool(r.get('recomputed')) for r in numerical)
    if not numerical_count:
        checks.warnings.append('No saved solutions were independently recomputed. Compact records alone certify data consistency, not a fresh evaluation of every solution.')
    status_counts=dict(collections.Counter(r.get('status') for r in rows))
    return dict(record_audit_passed=not checks.errors, status='passed' if not checks.errors else 'failed',
                result_directory=str(folder), formal_performance_data=formal,
                all_planned_cases_recorded=not missing, recorded_cases=len(rows), solved_cases=len(solved),
                status_counts=status_counts, actual_environment=environment, memory_budget_skips=skipped,
                source_checks=source_checks, passed_checks=checks.passed_checks, errors=checks.errors,
                warnings=checks.warnings, independent_solution_checks=numerical,
                independently_recomputed_solutions=numerical_count,
                comparisons=comparisons(solved) if formal else [],
                interpretation=['Unrun memory-budget cases have no measured time or memory ratio.',
                                'TT-sDGMRES ranges concern sketch seeds, not repeated timing confidence intervals.',
                                'Residual curves contain solver certification points, not all Arnoldi iterates.',
                                'TT basis storage and GPU peak allocated bytes measure different quantities.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--allow-partial',action='store_true')
    parser.add_argument('--allow-smoke',action='store_true')
    parser.add_argument('--no-recompute',action='store_true')
    parser.add_argument('--max-dense-elements',type=int,default=4_000_000)
    args=parser.parse_args()
    report=audit(args.results,args.allow_partial,args.allow_smoke,not args.no_recompute,args.max_dense_elements)
    destination=args.output or args.results/'audit_results.json'
    destination.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','recorded_cases','solved_cases','status_counts',
          'independently_recomputed_solutions','errors','warnings')},ensure_ascii=False,indent=2))
    raise SystemExit(0 if report['record_audit_passed'] else 1)


if __name__=='__main__':
    main()
