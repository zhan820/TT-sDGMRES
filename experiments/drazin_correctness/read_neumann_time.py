"""Audit the saved L4 notebook and export the true-residual/time pairs.

After downloading the executed notebook to Neumann_12pow5_L4.ipynb run
    python -B read_neumann_time.py
    python -B plot_neumann_time.py --audit

The optional nt-projection cell adds one iterative method to the comparison.
Its direct projection reference is kept separately in the manifest.
Use --windows to compare nt-window1 with the two stored window-2 traces.
This writes only window_trace.csv, window_summary.csv and window_manifest.json.
"""
import argparse
import csv
import io
import json
import hashlib
import math
import re
from neumann_time import NB, ROOT, inputs


METHODS = ('dgmres', 'tt_dgmres', 'tt_sdgmres')
PROJECTED = 'projected_tt_sdgmres'
DIRECT = 'direct_projection'
PROJECTIONS = (PROJECTED, DIRECT)
WINDOW_METHODS = ('tt_sdgmres', PROJECTED)
WINDOW_CELL = 'nt-window1'
OUT = ROOT / 'results_neumann_L4'
TRACECOLS = ('method', 'seed', 'cycle', 'total_arnoldi_steps', 'seconds',
             'true_relative_residual', 'record_kind')
SUMMARYCOLS = ('method','seed','status','iterations','cycles','check_seconds',
               'solver_seconds','diagnostic_seconds','true_relative_residual','dense_check',
               'relative_solution_error')


def check_projection(r):
    """Check the lift and final original-space verification of a projected solve."""
    trace = r['trace']
    steps = r['iterations']
    assert len(r['reduced_dims']) == len(r['start_ranks']) == len(r['problem']['dims'])
    assert all(0 < k <= m <= n for k, m, n in zip(
        r['start_ranks'], r['reduced_dims'], r['problem']['dims']))
    assert 0 <= r['compressed_steps'] <= steps
    assert r['compressed_steps'] + r['correction_steps'] == steps
    assert 0 <= r['cycles'] <= steps
    assert 0 <= r['setup_seconds'] <= r['check_seconds']
    assert math.isfinite(r['constant_component'])
    assert math.isfinite(r['projected_start_residual']) and r['projected_start_residual'] >= 0
    assert len(trace) >= 2 and trace[-1]['record_kind'] == 'solver_check'
    for prev, point in zip(trace, trace[1:]):
        assert prev['cycle'] <= point['cycle'] <= r['cycles']
        assert prev['total_arnoldi_steps'] <= point['total_arnoldi_steps'] <= steps
    if r['method'] == PROJECTED:
        # A separate final original-space verification repeats the last step.
        assert len(trace) == 2 + steps - r['cycles']
        assert trace[-2]['total_arnoldi_steps'] == steps
    else:
        assert r['compressed_steps'] == 0
        if not steps:
            assert len(trace) == 2 and r['cycles'] == 0


def _streams(data, keys):
    doc = json.loads(data)
    streams = {}
    for cell in doc['cells']:
        key = cell['metadata'].get('id')
        if key not in keys:
            continue
        if key in streams:
            raise ValueError(f'Duplicate cell {key}')
        outputs = cell.get('outputs', [])
        if any(o.get('output_type') == 'error' for o in outputs):
            raise ValueError(f'Execution error in {key}')
        streams[key] = ''.join(''.join(o.get('text', [])) for o in outputs)
    if 'GPU: NVIDIA L4' not in streams.get('nt-hardware', ''):
        raise ValueError('No L4 verification')
    return streams


def _records(streams, methods, expected, partial, cell_id=None):
    records = []
    for method in methods:
        projected = method in PROJECTIONS
        key = cell_id or ('nt-projection' if projected else 'nt-'+method)
        output = streams.get(key, '')
        if partial and 'NEUMANN_END '+method not in output:
            continue
        if (projected or cell_id) and 'GPU: NVIDIA L4' not in output:
            raise ValueError(f'No L4 verification in {key}')
        matches = re.findall(r'NEUMANN_RESULT '+method+r' ([a-f0-9]{64})\r?\n(\{[^\n]+\})\r?\nNEUMANN_END '+method+r'\b',output)
        if len(matches) != 1 or hashlib.sha256(matches[0][1].encode()).hexdigest() != matches[0][0]:
            raise ValueError(f'Missing or damaged {method} trace')
        r = json.loads(matches[0][1])
        p = r['problem']
        assert r['method'] == method and r['environment']['gpu'] == 'NVIDIA L4'
        assert r['settings'] == expected and r['seed'] == 0 and r['environment']['dtype']=='float64'
        assert p['dims'] == [12]*5 and p['index']==1 and p['dimension']==12**5
        assert p['construction_seed'] == 1729 and p['reference_cp_terms']==4
        assert p['family']=='neumann_poisson_kronecker_sum' and p['zero_amplitude']==1.
        trace = r['trace']
        assert 0 <= r['warmup_residual'] <= expected['tol']
        assert trace[0]['record_kind']=='initial' and trace[0]['true_relative_residual']==1.
        assert trace[0]['total_arnoldi_steps'] == trace[0]['cycle'] == 0
        if projected:
            check_projection(r)
        else:
            # a=1: the first Arnoldi step of each cycle has no candidate.
            assert sum(t['record_kind']=='solver_check' for t in trace)==r['cycles']
            assert len(trace)==1+r['iterations']-r['cycles']
        for j,t in enumerate(trace):
            if not projected:
                assert t['total_arnoldi_steps']==j+t['cycle']
            assert math.isfinite(t['seconds']) and t['seconds']>0
            assert math.isfinite(t['true_relative_residual'])
            assert t['true_relative_residual']>0 or (method==DIRECT and t['true_relative_residual']==0)
            if j:
                assert t['seconds']>trace[j-1]['seconds']
        assert trace[-1]['record_kind']=='solver_check' and trace[-1]['total_arnoldi_steps']==r['iterations']
        assert trace[-1]['seconds']==r['check_seconds']<=r['solver_seconds']
        for key in ('solver_seconds','diagnostic_seconds','true_relative_residual','dense_check',
                    'relative_solution_error'):
            assert math.isfinite(r[key]) and r[key] >= 0
        assert abs(trace[-1]['true_relative_residual']-r['true_relative_residual']) < 1e-14
        assert abs(r['dense_check']-r['true_relative_residual']) < 5e-12
        if r['status']=='converged':
            assert r['true_relative_residual']<=expected['tol'] and r['dense_check']<=expected['tol']
        print(method, 'window='+str(expected['window']) if method in WINDOW_METHODS else '',
              len(trace),r['status'],r['iterations'],r['check_seconds'],
              r['true_relative_residual'],r['relative_solution_error'],r['dense_check'])
        records.append(r)
    return records


def captures(data, partial=False):
    keys = {'nt-hardware', 'nt-projection'} | {'nt-'+method for method in METHODS}
    streams = _streams(data, keys)
    methods = METHODS + PROJECTIONS if 'nt-projection' in streams else METHODS
    return _records(streams, methods, json.loads(inputs()['settings.json']), partial)


def _window_counts(record):
    """Derive Arnoldi work from each completed cycle, including corrections."""
    projected = record['method'] == PROJECTED
    trace = record['trace']
    # The lift verification duplicates the last Arnoldi step, not a new cycle.
    points = trace[1:-1] if projected else trace[1:]
    marker = 'projected_check' if projected else 'solver_check'
    cycle_ends = [p for p in points if p['record_kind'] == marker]
    if [p['cycle'] for p in cycle_ends] != list(range(1,record['cycles']+1)):
        raise ValueError('Missing or repeated cycle check')
    if projected:
        if record['compressed_steps'] not in {p['total_arnoldi_steps'] for p in cycle_ends}:
            raise ValueError('Missing compressed solve endpoint')
        if record['start_ranks'] != [8]*5 or record['reduced_dims'] != [9]*5:
            raise ValueError('Projection changed between windows')
    settings = record['settings']
    window = settings['window']
    last = projections = 0
    for check in cycle_ends:
        steps = check['total_arnoldi_steps'] - last
        if not 1 <= steps <= settings['m']+record['problem']['index']:
            raise ValueError('Invalid Arnoldi step count within a cycle')
        projections += sum(min(j, window) for j in range(1, steps+1))
        last += steps
    if last != record['iterations'] or any(
            p['total_arnoldi_steps'] != i+p['cycle'] or
            p['record_kind'] not in ('diagnostic', marker)
            for i,p in enumerate(points,1)):
        raise ValueError('Incomplete Arnoldi history')
    # Each Arnoldi step rounds the operator image and each projection update.
    counts = dict(projection_count=projections, arnoldi_round_calls=last+projections)
    # New runs report counters per solve. The older baseline has only traces.
    diagnostics = record.get('diagnostics')
    if isinstance(diagnostics, list) and diagnostics:
        for name, target in dict(counts, steps=last, cycles=len(cycle_ends)).items():
            if all(name in stage for stage in diagnostics):
                if sum(stage[name] for stage in diagnostics) != target:
                    raise ValueError(f'Inconsistent stage counters in {name}')
        if all('deficient' in stage for stage in diagnostics):
            counts['rank_deficient_solves']=sum(stage['deficient'] for stage in diagnostics)
            if not 0 <= counts['rank_deficient_solves'] <= len(points):
                raise ValueError('Impossible count of rank-deficient least squares solves')
    return dict(counts, window=window, least_squares_solves=len(points))


def captures_windows(data, partial=False):
    """Read completed window pairs. Partial reads do not write files."""
    keys = {'nt-hardware', 'nt-projection', 'nt-tt_sdgmres', WINDOW_CELL}
    streams = _streams(data, keys)
    expected = json.loads(inputs()['settings.json'])
    if expected['window'] != 2:
        raise ValueError('Expected a frozen window-2 baseline')
    records = _records(streams, WINDOW_METHODS, expected, partial)
    records += _records(streams, WINDOW_METHODS, dict(expected,window=1), partial, WINDOW_CELL)
    for r in records:
        if r['problem'].get('device') != 'cuda' or r['problem'].get('dtype') != 'float64':
            raise ValueError('Expected a double-precision CUDA problem')
        for key in ('weights', 'operator_scale', 'input_tolerance', 'operator_mpo_ranks',
                    'rhs_tt_ranks', 'reference_tt_ranks', 'rhs_truncated'):
            if r['problem'][key] != records[0]['problem'][key]:
                raise ValueError(f'Problem mismatch in {key}')
        for key, value in _window_counts(r).items():
            if key in r and r[key] != value:
                raise ValueError(f'Counter mismatch in {key}')
            r[key] = value
    return records


def write_csv(filename,cols,rows):
    with io.StringIO(newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=cols,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
        filename.write_bytes(stream.getvalue().encode())


def export(data):
    audited = captures(data)
    direct = next((r for r in audited if r['method']==DIRECT), None)
    records = [r for r in audited if r['method']!=DIRECT]
    points = [dict(t,method=r['method'],seed=r['seed']) for r in records for t in r['trace']]
    OUT.mkdir(exist_ok=True)
    write_csv(OUT/'trace.csv', TRACECOLS, points)
    write_csv(OUT/'summary.csv', SUMMARYCOLS, records)
    meta = dict(environment=records[0]['environment'],settings=records[0]['settings'],
                notebook_sha256=hashlib.sha256(data).hexdigest(),
                notebook_file='Neumann_12pow5_L4.ipynb',
                measurement='Seconds synchronized through the indicated residual check, excluding extra diagnostic reconstruction and logging.',
                repetitions=1,points=len(points),direct_check='Full-vector stencil on final solution only, outside timing.',
                records=[{k:v for k,v in r.items() if k!='trace'} for r in records])
    if direct is not None:
        meta['direct_projection'] = direct
    (OUT/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')


def export_windows(data):
    records = captures_windows(data)
    points = [dict(t,method=r['method'],seed=r['seed'],window=r['window'])
              for r in records for t in r['trace']]
    meta = dict(notebook_sha256=hashlib.sha256(data).hexdigest(),
                notebook_file='Neumann_12pow5_L4.ipynb'+WINDOW_CELL,
                repetitions=1,points=len(points),windows=[2,1],
                measurement='Synchronized seconds through each check, excluding additional diagnostic reconstruction and logging. The projected solve includes setup, lift, original-space correction and verification.',
                direct_check='Full-vector stencil on final solution only, outside timing.',
                counts='Each cycle of n steps has sum(min(j,window),j=1..n) projections and n additional Arnoldi TT-rounds. Compressed and correction steps apply only to projected solves.',
                rank_test='A sketched least-squares matrix W is numerically rank deficient if any singular value is at most max(W.shape)*eps64*sigma_max(W). Blank denotes unavailable diagnostics in the earlier window-2 runs.',
                sessions='Window 1 was measured in one L4 session. Window 2 uses earlier L4 measurements with the same software and solver settings except the window.',
                records=[{k:v for k,v in r.items() if k!='trace'} for r in records])
    payload = json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)
    OUT.mkdir(exist_ok=True)
    write_csv(OUT/'window_trace.csv', TRACECOLS+('window',), points)
    write_csv(OUT/'window_summary.csv', SUMMARYCOLS+('window','compressed_steps','correction_steps',
              'projected_start_residual','projection_count','arnoldi_round_calls',
              'least_squares_solves','rank_deficient_solves'),records)
    (OUT/'window_manifest.json').write_text(payload+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows',action='store_true',help='Export only the window comparison')
    args = parser.parse_args()
    (export_windows if args.windows else export)(NB.read_bytes())
