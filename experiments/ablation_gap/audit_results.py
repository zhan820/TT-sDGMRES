"""Read-only audit of recorded experiments 3 and 5; never executes a solver.

Usage:
    python audit_results.py --results results_L4
    python audit_results.py --results results_L4 --output audit.json
    python audit_results.py --results checks_cpu --allow-smoke

Exit status: 0=complete audited records, 1=inconsistent data, 2=pending,
3=complete records with execution failures. A CPU audit is labelled PASS_SMOKE.
No raw record, source snapshot, or solution file is changed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re


SOURCE_NAMES = ('solver.py', 'tt_ops.py', 'neumann_problem.py', 'problems.py',
                'gap_diagnostics.py', 'run_experiment.py', 'plot_results.py',
                'README.md', 'THEORY.md')
METHODS = ('tt_dgmres', 'tt_sdgmres_full', 'tt_sdgmres')
PROFILE_NAMES = ('matvec', 'round_after_matvec', 'projection_dot_update',
                 'round_after_projection', 'sketch_setup_apply', 'small_problem',
                 'reconstruction', 'certification', 'other')
FAILURE_STATUSES = {'execution_failed', 'process_time_limit', 'cuda_out_of_memory'}
SOLVER_STATUSES = {'converged', 'zero_transformed_rhs', 'cycle_limit', 'time_limit',
                   'nonfinite_iterate'}


def case_key(case):
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]


def finite_number(value, nonnegative=False):
    return (isinstance(value, (float, int)) and not isinstance(value, bool)
            and math.isfinite(value) and (not nonnegative or value >= 0))


class Audit:
    def __init__(self, results):
        self.results = Path(results).resolve()
        self.errors, self.warnings, self.pending = [], [], []
        self.passed_checks = 0
        self.gap_points = 0
        self.max_identity_ratio = 0.0
        self.max_propagation_ratio = 0.0

    def check(self, condition, description):
        if condition:
            self.passed_checks += 1
        else:
            self.errors.append(description)
        return bool(condition)

    def close(self, left, right, description, atol=0.0, rtol=1e-9):
        return self.check(finite_number(left) and finite_number(right)
                          and math.isclose(left, right, rel_tol=rtol, abs_tol=atol),
                          description)

    def load(self, path):
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(value, dict):
                raise ValueError('Expected a JSON object')
            return value
        except (OSError, ValueError, TypeError) as exc:
            self.errors.append(f'{path.name}: cannot read JSON object: {exc}')
            return None

    def gap(self, point, case, label):
        self.gap_points += 1
        if not self.check(isinstance(point, dict), label+': gap point is not an object'):
            return
        nonnegative = ('denominator', 'true_relative_residual', 'model_relative_residual',
                       'gap_norm', 'relative_gap', 'bound_norm', 'relative_bound',
                       'local_bound_norm', 'relative_local_bound', 'column_term_norm',
                       'column_weighted_bound', 'initial_error_norm',
                       'transformed_reconstruction_norm', 'identity_error_norm',
                       'propagation_identity_error_norm', 'norm_difference',
                       'numeric_comparison_atol', 'reduced_column_consistency_norm')
        if not all([self.check(finite_number(point.get(key), True), label+': invalid '+key)
                    for key in nonnegative]):
            return
        den, atol = point['denominator'], point['numeric_comparison_atol']
        if not self.check(den > 0 and atol > 0, label+': denominator/floating allowance not positive'):
            return
        self.check(point.get('diagnostic_for_performance') is False,
                   label+': diagnostic labelled eligible for performance')
        self.check(point.get('diagnostic_representation') == 'independent_full_vectors_from_stored_TT_cores',
                   label+': unexpected diagnostic representation')
        self.check(point.get('diagnostic_N') == case['N'] and point.get('a') == case['index'],
                   label+': dimension/index differs from manifest')
        k, j = point.get('k'), point.get('j')
        if not self.check(isinstance(k, int) and 1 <= k <= case['config']['m']
                          and isinstance(j, int), label+': invalid k/j'):
            return
        if not point.get('breakdown'):
            self.check(j == k+case['index'], label+': regular step lacks j=k+a')
        self.close(point.get('eps_basis'), case['config']['eps_basis'], label+': basis tolerance changed')
        self.close(point.get('eps_solution'), case['config']['eps_solution'], label+': solution tolerance changed')
        for key, size in (('column_error_norms', k), ('local_column_bounds', k),
                          ('prefix_small_residuals', k), ('local_defect_norms', j)):
            values = point.get(key)
            self.check(isinstance(values, list) and len(values) == size
                       and all(finite_number(v, True) for v in values), label+': invalid '+key)
        formula_atol = max(atol*1e-3, 1e-300)
        expected_bound = (point['initial_error_norm']+point['column_weighted_bound']
                          +point['transformed_reconstruction_norm'])
        self.close(point['bound_norm'], expected_bound,
                   label+': initial/column/reconstruction terms do not sum to bound', formula_atol)
        self.close(point.get('exact_rhs_bound_norm'), expected_bound-point['initial_error_norm'],
                   label+': exact-rhs comparison does not remove only initial term', formula_atol)
        for numerator, relative in (('gap_norm', 'relative_gap'), ('bound_norm', 'relative_bound'),
                                    ('local_bound_norm', 'relative_local_bound')):
            self.close(point[relative], point[numerator]/den, label+': inconsistent '+relative,
                       formula_atol/den)
        actual = point['gap_norm']
        for bound, flag in (('bound_norm', 'bound_valid'), ('local_bound_norm', 'local_bound_valid'),
                            ('dolgov_bound_norm', 'dolgov_bound_valid'),
                            ('row_pinv_bound_norm', 'row_pinv_bound_valid')):
            value = point.get(bound)
            if value is None:
                self.check(point.get(flag) is None and point.get('small_full_column_rank') is False,
                           label+': missing bound is not explained by rank deficiency: '+bound)
                continue
            valid = finite_number(value, True) and actual <= value*(1+1e-8)+atol
            self.check(valid, label+': recorded residual gap exceeds '+bound)
            self.check(point.get(flag) is valid, label+': boolean disagrees with numeric '+bound)
        self.check(point.get('bound_strict_valid') is (actual <= point['bound_norm']),
                   label+': strict-bound flag disagrees with stored numbers')
        self.check(point.get('gap_above_numeric_floor') is (actual > 10*atol),
                   label+': floating-floor flag disagrees with stored numbers')
        self.check(point['norm_difference'] <= actual+atol,
                   label+': scalar norm difference exceeds vector residual gap')
        identity_ratio = point['identity_error_norm']/atol
        propagation_ratio = point['propagation_identity_error_norm']/atol
        self.max_identity_ratio = max(self.max_identity_ratio, identity_ratio)
        self.max_propagation_ratio = max(self.max_propagation_ratio, propagation_ratio)
        self.check(identity_ratio <= 8, label+': residual identity fails 8x reported numerical allowance')
        self.check(propagation_ratio <= 8, label+': local-defect propagation identity fails allowance')
        self.check(point['reduced_column_consistency_norm'] <= 8*atol,
                   label+': stored sketch columns disagree with Q-H product')
        self.check(point['local_bound_norm']+8*atol >= point['bound_norm'],
                   label+': propagated local bound is smaller than exact-column bound')
        if point.get('small_full_column_rank'):
            for name in ('dolgov_bound_norm', 'row_pinv_bound_norm'):
                self.check(finite_number(point.get(name), True), label+': missing full-rank '+name)
        if actual > 0:
            self.close(point.get('effectivity'), point['bound_norm']/actual,
                       label+': incorrect bound/gap ratio', rtol=1e-8)

    def record(self, row, case, label, formal):
        for name, expected in case.items():
            self.check(row.get(name) == expected, label+': case field differs: '+name)
        self.check(row.get('run_key') == case_key(case), label+': run key mismatch')
        status = row.get('status')
        self.check(status in SOLVER_STATUSES | FAILURE_STATUSES, label+': unknown status '+str(status))
        failure = status in FAILURE_STATUSES
        expected_timing = bool(formal and case['phase'] == 'timing' and not failure)
        self.check(row.get('performance_timing_eligible') is expected_timing,
                   label+': timing/diagnostic phase eligibility mismatch')
        if failure:
            self.check(row.get('converged') is False and bool(row.get('error')),
                       label+': execution failure lacks error or is labelled converged')
            if status == 'cuda_out_of_memory':
                self.check(row.get('error_type') == 'OutOfMemoryError' and bool(row.get('traceback')),
                           label+': CUDA OOM lacks recorded exception details')
            return
        metrics = row.get('metrics')
        if not self.check(isinstance(metrics, dict), label+': missing metrics'):
            return
        self.check(metrics.get('dtype') == 'torch.float64', label+': solver dtype is not float64')
        self.check(str(metrics.get('actual_device', '')).startswith('cuda' if formal else 'cpu'),
                   label+': actual solver device disagrees with run phase')
        for key in ('solve_call_seconds', 'solver_seconds', 'construction_seconds',
                    'true_relative_residual', 'relative_solution_error'):
            self.check(finite_number(row.get(key), True), label+': invalid '+key)
        for key in ('seconds', 'diagnostic_seconds', 'total_seconds'):
            self.check(finite_number(metrics.get(key), True), label+': invalid metric '+key)
        if all(finite_number(metrics.get(key)) for key in ('seconds', 'diagnostic_seconds', 'total_seconds')):
            self.close(metrics['total_seconds'], metrics['seconds']+metrics['diagnostic_seconds'],
                       label+': diagnostic time accounting mismatch', 1e-8)
            self.close(row.get('solver_seconds'), metrics['seconds'], label+': solver time mismatch', 1e-8)
            self.check(finite_number(row.get('solve_call_seconds')) and
                       row['solve_call_seconds']+1e-6 >= metrics['total_seconds'],
                       label+': outer solve-call time is shorter than internal total')
        self.close(row.get('true_relative_residual'), metrics.get('final_true_relative_residual'),
                   label+': final residual fields disagree', 1e-14)
        converged = status in ('converged', 'zero_transformed_rhs')
        self.check(row.get('converged') is converged and row.get('residual_success') is converged,
                   label+': status and convergence flags disagree')
        if converged:
            self.check(finite_number(row.get('true_relative_residual')) and
                       row['true_relative_residual'] <= case['config']['tol']*(1+1e-10),
                       label+': converged record exceeds requested true tolerance')
        profile = bool(case['config'].get('profile', False))
        self.check(metrics.get('profile_enabled') is profile, label+': profile switch mismatch')
        times = metrics.get('profile_seconds')
        if profile:
            if self.check(isinstance(times, dict) and set(times) == set(PROFILE_NAMES)
                          and all(finite_number(v, True) for v in times.values()),
                          label+': invalid profile categories'):
                self.close(sum(times.values()), metrics.get('seconds'), label+': profile sum differs', 1e-6)
                self.close(metrics.get('profile_total_seconds'), sum(times.values()),
                           label+': profile total differs', 1e-6)
        else:
            self.check(times == {} and metrics.get('profile_total_seconds') is None,
                       label+': normal timing contains synchronized profile results')
        diagnostic = case['experiment'] == 'gap'
        self.check(metrics.get('diagnostic_callback_enabled') is diagnostic,
                   label+': gap diagnostics enabled in wrong phase')
        points = row.get('gap_history', [])
        if diagnostic:
            if self.check(isinstance(points, list) and bool(points), label+': missing gap trace'):
                seen = set()
                for i, point in enumerate(points):
                    if isinstance(point, dict):
                        index = (point.get('cycle'), point.get('k'))
                        self.check(index not in seen, label+': duplicate cycle/k gap point')
                        seen.add(index)
                    self.gap(point, case, f'{label}/point{i}')
                self.check(row.get('gap_all_bounds_valid') is all(p.get('bound_valid') is True for p in points),
                           label+': aggregate gap flag disagrees with trace')
        else:
            self.check(points == [], label+': timing/profile record contains gap diagnosis')
            self.check(metrics.get('diagnostic_seconds') == 0,
                       label+': timing/profile record contains excluded diagnostic work')

    def execute(self, allow_smoke=False):
        manifest_path = self.results/'manifest.json'
        if not manifest_path.exists():
            self.pending.append('No result manifest exists; no formal run is inferred.')
            return self.report({}, [], [], False)
        manifest = self.load(manifest_path)
        if manifest is None:
            return self.report({}, [], [], False)
        formal = manifest.get('formal') is True
        self.check(formal or allow_smoke, 'CPU/nonformal records require --allow-smoke and cannot validate L4 results.')
        self.check(manifest.get('protocol') == 'ablation_gap_fixed_protocol', 'Unexpected protocol identifier.')
        self.check(manifest.get('dtype') == 'float64', 'Manifest dtype is not float64.')
        env = manifest.get('environment', {})
        if formal:
            self.check(manifest.get('requested_gpu') == 'L4' and env.get('device') == 'cuda'
                       and re.search(r'\bL4\b', str(env.get('actual_gpu', ''))) is not None,
                       'Actual hardware is not a recorded CUDA L4.')
            self.check(finite_number(env.get('gpu_total_bytes')) and env['gpu_total_bytes'] > 0
                       and bool(env.get('cuda')), 'Missing actual GPU capacity/CUDA version.')
        else:
            self.check(env.get('device') == 'cpu', 'Smoke data do not record CPU execution.')
        hashes = manifest.get('source_sha256', {})
        self.check(set(hashes) == set(SOURCE_NAMES), 'Frozen source manifest is incomplete or unexpected.')
        for name, expected in hashes.items():
            path = self.results/'source'/name
            if not path.is_file():
                self.pending.append('Missing frozen source snapshot: '+name)
            else:
                self.check(hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                           'Frozen source hash mismatch: '+name)
        cases = manifest.get('cases', [])
        if not self.check(isinstance(cases, list) and all(isinstance(c, dict) for c in cases),
                          'Manifest cases are not a list of objects.'):
            return self.report(manifest, [], [], formal)
        expected_count = 72 if formal else 6
        self.check(len(cases) == expected_count and manifest.get('planned_runs') == expected_count,
                   f'Manifest does not contain the declared {expected_count} cases.')
        phases = Counter(c.get('phase') for c in cases)
        self.check(dict(phases) == ({'timing': 39, 'profile': 9, 'diagnostic': 24} if formal else {'smoke': 6}),
                   'Manifest phase counts disagree with fixed protocol.')
        keyed = {case_key(c): c for c in cases}
        self.check(len(keyed) == len(cases), 'Duplicate case configurations in manifest.')
        if formal:
            self.protocol_groups(cases)
        rows, present = [], set()
        for path in sorted((self.results/'records').glob('*.json')):
            row = self.load(path)
            if row is None:
                continue
            key = row.get('run_key')
            if not self.check(key in keyed, path.name+': record is absent from fixed manifest'):
                continue
            self.check(path.stem == key and key not in present, path.name+': duplicate/misnamed run key')
            present.add(key)
            self.record(row, keyed[key], key, formal)
            rows.append(row)
        missing = sorted(set(keyed)-present)
        if missing:
            self.pending.append(f'{len(missing)} of {len(cases)} case records are not yet present.')
        self.repeated_timings(rows)
        return self.report(manifest, rows, missing, formal)

    def protocol_groups(self, cases):
        ab_cases = {'N8d4': ('neumann', 8, 4, 1, 4096),
                    'N8d5': ('neumann', 8, 5, 1, 32768),
                    'J8d3a2': ('jordan', 8, 3, 2, 2560)}
        gap_cases = {'N8d3a1': ('neumann', 8, 3, 1, 512),
                     'J6d3a2': ('jordan', 6, 3, 2, 1080),
                     'J6d3a3': ('jordan', 6, 3, 3, 1080)}
        groups = defaultdict(list)
        for c in cases:
            groups[(c.get('phase'), c.get('case_id'), c.get('method'))].append(c)
            expected = (gap_cases if c.get('phase') == 'diagnostic' else ab_cases).get(c.get('case_id'))
            self.check(expected == tuple(c.get(k) for k in ('family', 'n', 'order', 'index', 'N')),
                       'Manifest problem differs from fixed family: '+str(c.get('case_id')))
            cfg = c.get('config', {})
            self.check(cfg.get('seed') == c.get('seed'), 'Case and solver seeds differ.')
            self.check(cfg.get('window') == 2 and cfg.get('sketch_rows') == 256
                       and cfg.get('sketch_rank') == 16 and cfg.get('eps_initial') == 1e-14,
                       'Fixed window/sketch/initial tolerances differ from protocol.')
            diagnostic = c.get('phase') == 'diagnostic'
            self.check(c.get('experiment') == ('gap' if diagnostic else 'ablation'),
                       'Experiment and phase do not match.')
            self.check(cfg.get('m') == (16 if diagnostic else 30)
                       and cfg.get('max_cycles') == (1 if diagnostic else 12)
                       and cfg.get('tol') == (1e-14 if diagnostic else 1e-8),
                       'Restart/cycle/true-residual tolerance differs from fixed protocol.')
            self.check(bool(cfg.get('profile', False)) == (c.get('phase') == 'profile')
                       and cfg.get('time_limit_seconds') == 900,
                       'Profiling switch or solver time budget differs from fixed protocol.')
            if not diagnostic:
                self.check(cfg.get('eps_basis') == 1e-12 and cfg.get('eps_solution') == 1e-12,
                           'Ablation truncation tolerances differ from fixed protocol.')
        for case in ab_cases:
            for method in METHODS:
                group = groups[('timing', case, method)]
                expected = {(0, 0), (0, 1), (0, 2)}
                if method != 'tt_dgmres':
                    expected |= {(1, 0), (2, 0)}
                self.check({(c['seed'], c['repeat']) for c in group} == expected and len(group) == len(expected),
                           f'{case}/{method}: timing repetitions/seeds differ from protocol.')
                profiles = groups[('profile', case, method)]
                self.check(len(profiles) == 1 and profiles[0]['seed'] == 0
                           and profiles[0]['config'].get('profile') is True,
                           f'{case}/{method}: missing/incorrect separate profiling run.')
        for case in gap_cases:
            for method in ('tt_dgmres', 'tt_sdgmres'):
                group = groups[('diagnostic', case, method)]
                self.check(len(group) == 4 and {c['config'].get('eps_basis') for c in group}
                           == {1e-4, 1e-6, 1e-8, 1e-10}
                           and all(c['config'].get('eps_solution') == c['config'].get('eps_basis')
                                   and c['seed'] == 0 for c in group),
                           f'{case}/{method}: diagnostic truncation sweep differs from protocol.')

    def repeated_timings(self, rows):
        groups = defaultdict(list)
        for row in rows:
            if row.get('phase') == 'timing' and row.get('seed') == 0:
                groups[(row['case_id'], row['method'])].append(row)
        for key, group in groups.items():
            if len(group) == 3 and all(r.get('status') not in FAILURE_STATUSES for r in group):
                if len({(r['status'], r['iterations']) for r in group}) != 1:
                    self.warnings.append(f'{key}: identical seed-0 repeats differ in status/iteration count.')

    def report(self, manifest, rows, missing, formal):
        failures = [r.get('run_key') for r in rows if r.get('status') in FAILURE_STATUSES]
        if self.errors:
            status, exit_code = 'FAIL', 1
        elif self.pending:
            status, exit_code = 'PENDING', 2
        elif failures:
            status, exit_code = 'COMPLETE_WITH_EXECUTION_FAILURES', 3
        else:
            status, exit_code = ('PASS' if formal else 'PASS_SMOKE'), 0
        return dict(status=status, exit_code=exit_code, formal=formal,
                    results=str(self.results), planned_runs=manifest.get('planned_runs'),
                    recorded_cases=len(rows), missing_run_keys=missing,
                    recorded_phase_counts=dict(Counter(r.get('phase') for r in rows)),
                    recorded_status_counts=dict(Counter(r.get('status') for r in rows)),
                    source_and_record_checks_passed=self.passed_checks,
                    gap_points_checked=self.gap_points,
                    max_identity_error_over_reported_allowance=self.max_identity_ratio,
                    max_propagation_error_over_reported_allowance=self.max_propagation_ratio,
                    execution_failure_run_keys=failures,
                    timing_to_tolerance_records=sum(r.get('phase') == 'timing'
                        and r.get('converged') is True for r in rows),
                    errors=self.errors, warnings=self.warnings, pending=self.pending,
                    scope='Recorded numbers/configuration/source hashes only; no solver or solution reconstruction executed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parent/'results_L4')
    parser.add_argument('--output', type=Path, help='Optional audit JSON; raw inputs stay untouched.')
    parser.add_argument('--allow-smoke', action='store_true', help='Audit CPU checks with a PASS_SMOKE label.')
    args = parser.parse_args()
    audit = Audit(args.results)
    try:
        report = audit.execute(args.allow_smoke)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        audit.errors.append(f'Malformed data interrupted the audit: {type(exc).__name__}: {exc}')
        report = audit.report({}, [], [], False)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text+'\n', encoding='utf-8')
    raise SystemExit(report['exit_code'])


if __name__ == '__main__':
    main()
