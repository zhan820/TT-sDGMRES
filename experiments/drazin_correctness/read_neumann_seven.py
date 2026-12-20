"""Audit one seven-dimensional Colab cell and export its four Neumann runs.

Run python -B experiments/drazin_correctness/read_neumann_seven.py after
downloading the executed notebook to the existing Neumann_12pow5_L4.ipynb.
Use --cell nt-seven for the original restart checks, or --cell nt-seven-steps
for per-candidate diagnostics. The default selects the latter once it has
output, and requires a complete set of four results before writing files.
The trace uses net solver time and only measured original-space residuals.
"""
import argparse
import hashlib
import json
import math
import re

from neumann_time import inputs
from read_neumann_time import NB, ROOT, PROJECTED, SUMMARYCOLS, TRACECOLS, write_csv


CELL = 'nt-seven'
STEP_CELL = 'nt-seven-steps'
METHODS = ('dgmres', PROJECTED, 'tt_sdgmres', 'tt_dgmres')
OUT = ROOT / 'results_neumann_12pow7'
COUNTERS = ('peak_allocated_bytes', 'peak_basis_bytes', 'projection_count',
            'arnoldi_round_calls', 'max_tt_rank')
EXTRAS = ('compressed_steps', 'correction_steps', 'projected_start_residual',
          'setup_seconds', 'least_squares_solves', 'rank_deficient_solves',
          'residual_target_met', 'time_limit_exceeded',
          'first_check_step', 'first_check_seconds', 'first_check_true_relative_residual',
          'peak_allocated_GiB', 'peak_basis_GiB')
TRACE_TIMERS = ('extra_residual_seconds', 'logging_seconds')
SUMMARY_TIMERS = TRACE_TIMERS + ('wall_seconds', 'verification_seconds')


def _require(test, message):
    if not test:
        raise ValueError(message)


def _nonnegative(value):
    return math.isfinite(value) and value >= 0


def _check_timers(r):
    """Never infer extra residual time from the older aggregate diagnostics."""
    def close(x, y):
        return math.isclose(x, y, abs_tol=1.e-9, rel_tol=1.e-10)

    for name in SUMMARY_TIMERS:
        _require(name in r and _nonnegative(r[name]), 'Invalid or missing timer: '+name)
    _require(close(r['diagnostic_seconds'], r['extra_residual_seconds']+r['logging_seconds']),
             'Residual diagnostics and logging do not sum to total diagnostics')
    _require(close(r['wall_seconds'], r['solver_seconds']+r['diagnostic_seconds']),
             'Wall time must equal net solver time plus total diagnostics')
    for name in TRACE_TIMERS:
        ticks = [t.get(name) for t in r['trace']]
        _require(all(v is not None and _nonnegative(v) for v in ticks),
                 'Invalid or missing cumulative timer: '+name)
        _require(ticks[0] == 0 and all(a <= b for a,b in zip(ticks, ticks[1:])),
                 'Cumulative timer must increase from zero: '+name)
        _require(close(ticks[-1], r[name]),
                 'Inconsistent cumulative timer at final check: '+name)
    probes = 0
    for left, right in zip(r['trace'], r['trace'][1:]):
        # Ordinary mandatory checks reuse the solver residual. In contrast a
        # projected check also needs an observation in the original space.
        measured = right['record_kind'] in ('diagnostic', 'projected_check')
        probes += int(measured)
        _require((right['extra_residual_seconds'] > left['extra_residual_seconds']) == measured,
                 'Extra residual time inconsistent with the recorded check type')
    if 'extra_residual_count' in r:
        _require(probes == r['extra_residual_count'], 'Unexpected number of residual probes')
    stages = r.get('diagnostics', [])
    for name in TRACE_TIMERS+('diagnostic_seconds','extra_residual_count'):
        if name in r and stages and all(name in stage for stage in stages):
            _require(all(_nonnegative(stage[name]) for stage in stages)
                     and close(sum(stage[name] for stage in stages), r[name]),
                     'Inconsistent stage timer: '+name)


def _check_trace(r):
    projected = r['method'] == PROJECTED
    trace = r['trace']
    _require(len(trace) >= 2, 'Missing initial or final point')
    first, end = trace[0], trace[-1]
    _require(first['record_kind'] == 'initial' and first['true_relative_residual'] == 1.
             and first['cycle'] == first['total_arnoldi_steps'] == 0, 'Bad initial point')
    _require(end['record_kind'] == 'solver_check'
             and end['seconds'] == r['check_seconds'] <= r['solver_seconds'],
             'Final verification time mismatch')
    _require(abs(end['true_relative_residual'] - r['true_relative_residual']) < 1e-14,
             'Final trace and solver residuals differ')
    _require(all(_nonnegative(t['seconds']) and _nonnegative(t['true_relative_residual'])
                 for t in trace), 'Invalid residual or time')
    _require(all(a['seconds'] < b['seconds'] for a,b in zip(trace,trace[1:])),
             'Check times must increase')
    points = trace[1:-1] if projected else trace[1:]
    kind = 'projected_check' if projected else 'solver_check'
    every_step = r['settings']['record_true_each_step']
    previous = projections = pending = 0
    checks = []
    for point in points:
        steps = point['total_arnoldi_steps'] - previous
        _require(point['cycle'] == len(checks)+1 and
                 1 <= steps <= r['settings']['m']+r['problem']['index'],
                 'Invalid cycle or Arnoldi step')
        if every_step:
            # For index one the first regular candidate is j=2. An
            # immediate breakdown can also end the cycle at j=1.
            _require(steps == pending+2 or (steps == 1 and pending == 0 and point['record_kind'] == kind),
                     'Missing, duplicated or out-of-order candidate')
            if point['record_kind'] == 'diagnostic':
                pending += 1
                continue
        _require(point['record_kind'] == kind, 'Invalid check type')
        checks.append(point)
        pending = 0
        projections += (steps if r['method'] in ('tt_sdgmres', PROJECTED)
                        else steps*(steps+1)//2)
        previous += steps
    _require(checks and not pending and end['cycle'] == len(checks)
             and end['total_arnoldi_steps'] == previous,
             'Inconsistent final cycle or Arnoldi step')
    if every_step:
        _check_timers(r)
        if 'least_squares_solves' in r:
            _require(len(points) == r['least_squares_solves'],
                     'Expected one residual per least-squares candidate')
    complete = previous == r['iterations'] and len(checks) == r['cycles']
    # A time limit reached at j=1, a=1 leaves the last certified iterate
    # unchanged, with no eligible new residual in that incomplete cycle.
    _require(complete or (not every_step and r['time_limit_exceeded'] and previous+1 == r['iterations']
                          and len(checks)+1 == r['cycles']), 'Iteration count mismatch')
    projections += r['iterations'] - previous
    rounds = 0 if r['method'] == 'dgmres' else projections+r['iterations']
    _require(r['projection_count'] == projections and r['arnoldi_round_calls'] == rounds,
             'Unexpected orthogonalization or TT-round count')
    if projected:
        _require(r['compressed_steps'] >= 0 and r['correction_steps'] >= 0 and
                 r['compressed_steps']+r['correction_steps'] == r['iterations'],
                 'Invalid projected solve step counts')
        _require(any(t['total_arnoldi_steps'] == r['compressed_steps'] for t in checks),
                 'Missing projected solve endpoint')
        _require(len(r['reduced_dims']) == 7 and all(1 <= n <= 12 for n in r['reduced_dims']),
                 'Invalid projected dimensions')
        _require(0 <= r['setup_seconds'] <= r['check_seconds'] and
                 _nonnegative(r['projected_start_residual']), 'Invalid projection diagnostics')
    return checks[0]


def _check_record(r, method, expected):
    p, env = r['problem'], r['environment']
    _require(r['method'] == method and r['settings'] == expected and r['seed'] == 0,
             'Method, settings or seed mismatch')
    _require(env['gpu'] == 'NVIDIA L4' and env['dtype'] == p['dtype'] == 'float64'
             and p['device'].split(':')[0] == 'cuda', 'Expected double-precision NVIDIA L4')
    _require(p['family'] == 'neumann_poisson_kronecker_sum'
             and p['dims'] == [12]*7 and p['dimension'] == 12**7 and p['index'] == 1
             and p['construction_seed'] == 1729 and p['reference_cp_terms'] == 4
             and p['zero_amplitude'] == 1., 'Unexpected Neumann problem')
    _require(0 <= r['warmup_residual'] <= expected['tol'], 'Warm-up failed')
    for name in COUNTERS+('iterations','cycles'):
        _require(isinstance(r[name], int) and r[name] >= 0, 'Invalid '+name)
    for name in ('solver_seconds','diagnostic_seconds','true_relative_residual',
                 'relative_solution_error','dense_check'):
        _require(_nonnegative(r[name]), 'Invalid '+name)
    _require(abs(r['dense_check'] - r['true_relative_residual']) < 5e-12,
             'Full-vector check failed')
    r['residual_target_met'] = max(r['dense_check'], r['true_relative_residual']) <= expected['tol']
    r['time_limit_exceeded'] = r['solver_seconds'] > expected['time_limit_seconds']
    _require(r['status'] != 'converged' or r['residual_target_met'],
             'Convergence reported above tolerance')
    stages = r.get('diagnostics')
    if stages:
        for key in ('projection_count','arnoldi_round_calls','cycles','iterations'):
            field = 'steps' if key == 'iterations' else key
            _require(sum(s[field] for s in stages) == r[key], 'Stage total mismatch: '+key)
        for key in ('max_tt_rank', 'peak_basis_bytes'):
            _require(max(s[key] for s in stages) == r[key], 'Stage peak mismatch: '+key)
        r['least_squares_solves'] = sum(s['least_squares'] for s in stages)
        r['rank_deficient_solves'] = sum(s['rank_deficient'] for s in stages)
        _require(0 <= r['rank_deficient_solves'] <= r['least_squares_solves'] <= r['iterations'],
                 'Invalid rank deficiency count')
    first = _check_trace(r)
    r.update(first_check_step=first['total_arnoldi_steps'],
             first_check_seconds=first['seconds'],
             first_check_true_relative_residual=first['true_relative_residual'],
             peak_allocated_GiB=r['peak_allocated_bytes']/2**30,
             peak_basis_GiB=r['peak_basis_bytes']/2**30)


def captures_seven(data, partial=False, cell=None):
    """Read one run only. Partial mode follows the latest cell, even if empty."""
    _require(cell in (None, CELL, STEP_CELL), 'Unknown seven-dimensional cell')
    notebook = json.loads(data)
    if cell is None:
        # A newly prepared but unexecuted measurement can coexist with the
        # previous results. Once execution starts, reject incomplete exports
        # instead of silently substituting earlier measurements.
        step_cells = [c for c in notebook['cells'] if c['metadata'].get('id') == STEP_CELL]
        _require(len(step_cells) <= 1, 'Multiple per-step cells')
        cell = STEP_CELL if step_cells and (partial or step_cells[0].get('outputs')) else CELL
    cells = [c for c in notebook['cells'] if c['metadata'].get('id') == cell]
    if partial and not cells:
        return []
    _require(len(cells) == 1, f'Expected exactly one {cell} cell')
    outputs = cells[0].get('outputs', [])
    errors = [o.get('ename','error') for o in outputs if o.get('output_type') == 'error']
    if errors and not partial:
        raise ValueError(f'Execution error in {cell}: {errors}')
    stream = ''.join(''.join(o.get('text', [])) for o in outputs)
    if partial and 'NEUMANN_END ' not in stream:
        return []
    _require(re.search(r'(?m)^GPU: NVIDIA L4\b',stream), f'Missing L4 verification in {cell}')
    expected = dict(json.loads(inputs()['settings.json']), window=1,
                    record_true_each_step=(cell == STEP_CELL))
    _require(expected['time_limit_seconds'] == 1200 and expected['tol'] == 1e-8,
             'Unexpected stopping settings')
    finished = re.findall(r'(?m)^NEUMANN_END (\w+)\r?$',stream)
    # The cell can continue after one subprocess fails. Allow later verified
    # records to be inspected while requiring all four before final export.
    requested = tuple(method for method in METHODS if method in finished) if partial else METHODS
    _require(tuple(finished) == requested,
             f'Incomplete, duplicate or unordered results in {cell}: {finished}')
    records = []
    for method in finished:
        pattern = (r'(?m)^NEUMANN_RESULT '+method+r' ([a-f0-9]{64})\r?\n'
                   r'(\{[^\r\n]+\})\r?\nNEUMANN_END '+method+r'\r?$')
        matches = re.findall(pattern,stream)
        _require(len(matches) == 1, f'Missing or duplicate {method} record')
        digest, raw = matches[0]
        _require(hashlib.sha256(raw.encode()).hexdigest() == digest, f'Corrupt {method} trace')
        r = json.loads(raw)
        _check_record(r, method, expected)
        if records:
            for key in ('weights','operator_scale','input_tolerance','rhs_truncated'):
                _require(r['problem'][key] == records[0]['problem'][key], 'Problem mismatch: '+key)
        print(method, r['status'], r['iterations'], r['check_seconds'],
              r['true_relative_residual'], r['relative_solution_error'],
              'over time limit' if r['time_limit_exceeded'] else '')
        records.append(r)
    return records


def export_seven(data, cell=None):
    """Write a complete comparison only after validating all four methods."""
    records = captures_seven(data, cell=cell)
    every_step = records[0]['settings']['record_true_each_step']
    source_cell = STEP_CELL if every_step else CELL
    points = [dict(t,method=r['method'],seed=r['seed']) for r in records for t in r['trace']]
    meta = dict(environment=records[0]['environment'], settings=records[0]['settings'],
                notebook_sha256=hashlib.sha256(data).hexdigest(),
                notebook_file='Neumann_12pow5_L4.ipynb'+source_cell,
                points=len(points), repetitions=1, dimension=12**7,
                measurement='Cumulative seconds at original-space restart and final checks only. The projected method includes setup, lift and correction.',
                time_limit='The solver tests the 1200 s soft budget before candidate reconstruction, at eligible Arnoldi steps. Reconstruction and residual verification may run past the budget. The projected solver and any correction share the budget.',
                storage='Peak allocated is the maximum PyTorch allocation on the L4 from just before solver entry through solver return, including resident inputs, excluding the independent dense check. Peak basis counts only the stored Krylov vectors or TT cores. GiB = 2**30 bytes.',
                rounding='All TT methods use deterministic QR-SVD rounding. Wide core unfoldings are factored with a thin QR before the smaller SVD.',
                direct_check='Independent full-vector residual check after the timed solve.',
                records=[{k:v for k,v in r.items() if k!='trace'} for r in records])
    if every_step:
        _require(all(('extra_residual_count' in r) == ('extra_residual_count' in records[0])
                     for r in records), 'Some records lack the probe count')
        meta['measurement'] = ('Each candidate is checked in the original space. Trace seconds and '
                               'the soft time limit use net solver time. Required reconstruction, '
                               'projection, correction and stopping checks are charged to the solver.')
        meta['timers'] = {
            'seconds': 'Cumulative net solver seconds at the recorded point. This is the plot abscissa.',
            'check_seconds': 'Net solver seconds at the last required residual check.',
            'solver_seconds': 'Net solver seconds through solver completion.',
            'extra_residual_seconds': 'Extra reconstruction and residual monitoring for the trace.',
            'logging_seconds': 'Time spent reporting progress, measured separately from extra residuals.',
            'trace_counters': 'extra_residual_seconds and logging_seconds are cumulative in trace.csv.',
            'diagnostic_seconds': 'extra_residual_seconds + logging_seconds',
            'wall_seconds': 'solver_seconds + diagnostic_seconds',
            'verification_seconds': 'Independent dense verification after the timed run, excluded from wall_seconds.',
        }
        if 'extra_residual_count' in records[0]:
            meta['timers']['extra_residual_count'] = ('Number of additional residual evaluations, '
                                                       'including original-space probes at projected checks.')
        meta['storage'] += ' The measured peak may include temporary per-step monitoring arrays.'
    payload = json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)
    OUT.mkdir(exist_ok=True)
    write_csv(OUT/'trace.csv',TRACECOLS+(TRACE_TIMERS if every_step else ()),points)
    columns = SUMMARYCOLS+COUNTERS+EXTRAS
    if every_step:
        columns += SUMMARY_TIMERS
        if 'extra_residual_count' in records[0]:
            columns += ('extra_residual_count',)
    write_csv(OUT/'summary.csv',columns,records)
    (OUT/'manifest.json').write_text(payload+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cell',choices=(CELL,STEP_CELL),help='Restrict reading to one measurement cell')
    export_seven(NB.read_bytes(),cell=parser.parse_args().cell)
