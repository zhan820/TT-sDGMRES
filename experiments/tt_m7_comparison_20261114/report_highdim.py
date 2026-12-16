"""Validate the paired TT-sDGMRES runs and write summary.csv, curves.csv, aggregate.csv.

python report_highdim.py [--root DIRECTORY] [--allow-case-hash]
python report_highdim.py --preconditioned [--root DIRECTORY]
python report_highdim.py --smoke --root .../smoke600/4pow3

The input directory contains one flat JSON record per run. Only solver_check
and terminal_candidate are timed true-residual checks. Offline points use the
original iteration time and the solution replayed after stopping. TT ranks
refer to the stored internal bond lengths, not to SVD numerical ranks.
Blank diagnostics denote unavailable quantities, never zero errors. The
coupled Markov case has no supplied stationary measure for centering.
For centered runs, center_iterations counts the recorded corrections, starting
with index zero. center_pc_s is part of both center_s and pc_apply_s.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys
from collections import Counter, defaultdict
from itertools import product

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parents[1] / 'output' / 'experiments' / HERE.name / 'highdim' / 'a100'
CASES = ('neumann', 'repair')
PC_CASES = ('markov', 'convection')
VARIANTS = ('select_history', 'recent_history', 'select_fixed', 'recent_fixed')
SEEDS = tuple(range(20261114, 20261119))
ID = ['case', 'variant', 'seed']
FILTER = ['invariant_filter', 'filter_stage']
CASE_SETTINGS = FILTER + ['preconditioner']
PC_TIMES = ['pc_setup_s', 'pc_apply_s']
CENTER = ['center_s', 'center_pc_s', 'center_defect', 'shift', 'center_iterations']
TIMES = ['online_s', 'wall_s', 'problem_s', 'replay_s', 'audit_s', 'setup_s',
         'check_s', 'reconstruction_s', 'main_map_s', 'aux_map_s', 'selector_s', 'main_ls_s']
RANKS = ['peak_basis_rank', 'peak_solution_rank', 'solution_rank',
         'peak_rank', 'peak_solution_rank_with_replay', 'peak_basis_bytes', 'peak_allocated_bytes']
RESIDUALS = ['residual', 'sketch_residual', 'audit_rel', 'audit_gap', 'centered_rel',
             'null_rel', 'solution_rel', 'oracle_check', 'dense_rel']
COUNTS = ['n_checks', 'n_replay', 'tt_rounds', 'basis_expansions', 'solution_expansions',
          'forced_calls', 'final_forced_calls', 'predicted_splits', 'online_full_span_qr', 'offline_full_span_qr']
METRICS = ['steps'] + TIMES + PC_TIMES + RANKS + RESIDUALS + COUNTS
SUMMARY = ID + ['status', 'verified_success', 'error', 'hardware', 'torch_version',
                'n', 'd', 'exact_size', 'rank_cap', 'tol', 'round_eps', 'solution_eps',
                'strategy', 'history', 'main_rows', 'aux_rows', 'block_rank',
                'candidate_size'] + CASE_SETTINGS + METRICS + ['source_sha256', 'file']
POINTS = ID + CASE_SETTINGS + ['status', 'verified_success', 'step', 'seconds', 'kind', 'online_check',
               'residual', 'sketch_residual', 'basis_rank', 'solution_rank',
               'peak_basis_rank', 'basis_bytes', 'check_s', 'reconstruction_s']
GROUP = ['case', 'variant'] + CASE_SETTINGS + ['hardware', 'source_sha256', 'expected', 'recorded', 'verified',
         'not_verified', 'failed', 'invalid', 'errors', 'missing', 'time_limit',
         'iteration_limit', 'basis_breakdown', 'verified_seeds', 'missing_seeds']
TERMINAL = ('converged', 'time_limit', 'iteration_limit', 'basis_breakdown')


def require(ok, text):
    if not ok:
        raise ValueError(text)


def number(x, name):
    require(type(x) in (int, float) and math.isfinite(x) and x >= 0,
            f'{name} must be finite and nonnegative, got {x!r}')
    return x


def check(obj, **expected):
    for k, v in expected.items():
        require(k in obj and obj[k] == v, f'{k}: expected {v!r}, got {obj.get(k)!r}')


def key_values(key):
    return dict(zip(ID, key))


def rank_columns(prefix, bonds):
    return [f'{prefix}_r{i:02d}' for i in range(1, bonds+1)]


def validate_metadata(r, key, smoke, tol):
    case, variant, seed = key
    c = r['config']
    select = variant.startswith('select')
    strategy = 'two16' if select else 'hist'
    check(r, **key_values(key), sketch='BTTS', block_rank=16)
    check(c, seed=seed, device='cpu' if smoke else 'cuda', smoke=smoke, strategy=strategy,
          history=variant.endswith('history'), tol=tol, rank_cap=600, restart=None,
          period=10, maxit=80 if smoke else 300, seconds=1000., sample_seed=20261214,
          round_eps=1.e-10, solution_eps=1.e-10)
    require(seed in c['seeds'] and case in c['cases'] and variant in c['variants'],
            'job config omits this case, variant or seed')
    n, d = c['n'], c['d']
    require(type(n) is int and type(d) is int and 2 <= n <= 20 and 2 <= d <= 20,
            'unsupported tensor dimensions')
    check(r, exact_size=str(n**d))
    if smoke:
        require(n**d <= 100000 and r['hardware'] == 'CPU smoke', 'not a CPU smoke record')
    else:
        check(c, n=20, d=20, card='A100')
        require(re.search(r'\bA100\b', r['hardware'], flags=re.I), 'wrong GPU')
    require(re.fullmatch('[0-9a-f]{64}', r['source_sha256']), 'invalid source SHA-256')
    require(isinstance(r['torch_version'], str) and r['torch_version'], 'missing torch version')
    require(isinstance(r['verified_success'], bool), 'verified_success is not a Boolean')
    row = dict(key_values(key), status=r['status'], verified_success=False,
               hardware=r['hardware'], torch_version=r['torch_version'], exact_size=r['exact_size'],
               block_rank=r['block_rank'], source_sha256=r['source_sha256'])
    row.update({k:c[k] for k in ('n','d','rank_cap','tol','round_eps','solution_eps','strategy','history')})
    row.update({k:c.get(k, 'none') for k in FILTER})
    row['preconditioner'] = c['preconditioner'] if case in PC_CASES else c.get('preconditioner', 'none')
    require(isinstance(row['preconditioner'], str) and row['preconditioner'].strip(),
            'invalid preconditioner label')
    require(all(isinstance(row[k], str) and row[k] for k in FILTER), 'invalid filter metadata')
    if any(row[k] != 'none' for k in FILTER):
        require(case == 'repair' and all(row[k] != 'none' for k in FILTER), 'inconsistent filter metadata')
    if r['status'] == 'failed':
        check(r, verified_success=False)
        row['error'] = r.get('error') or 'worker exception'
        return row
    require(r['status'] in TERMINAL, f"unknown status {r['status']!r}")
    check(r, method='tt_sdgmres', rank_cap=600, main_rows=480, aux_rows=480 if select else 0,
          candidate_size=16 if select else 0, strategy=strategy, rounding='predictive')
    check(r['projection'], reduced_dims=[n]*d, reduced_N=n**d, projection_bytes=0)
    row.update({k:r[k] for k in ('main_rows','aux_rows','candidate_size')})
    return row


def validate_curve(r, row):
    n, d, steps = row['n'], row['d'], r['steps']
    c, stats = r['config'], r['stats']
    require(type(steps) is int and 0 < steps <= c['maxit'], 'incorrect step count')
    require(len(r['iterations']) == len(r['basis_ranks']) == steps and
            len(r['points']) == steps+1, 'incomplete per-step records')
    check(stats, attempted_iterations=steps, global_dense_allocations=False,
          online_seconds=r['online'], total_wall_seconds=r['wall'], n_checks=r['n_checks'],
          check_s=r['check_s'], **{f:r[f] for f in ('main_map_s','aux_map_s','main_ls_s','selector_s')})
    require(r['trace'] == [p for p in r['points'] if p['kind'] != 'offline'],
            'timed checks differ between trace and points')
    require(len(r['trace']) == r['n_checks']+1, 'incorrect check count')
    curves = []
    peak_basis = peak_solution = peak_all = size = checks = 0
    last_time = -1.
    cumulative = dict(check_s=0., reconstruction_s=0.)
    for k, point in enumerate(r['points']):
        location = f'step {k}'
        check(point, step=k)
        seconds = number(point['seconds'], location+' time')
        require(seconds > last_time, location+' time did not increase')
        last_time = seconds
        kind = point['kind']
        online = kind in ('solver_check', 'terminal_candidate')
        p = {f:row[f] for f in ID+CASE_SETTINGS+['status']}
        p.update(step=k, seconds=seconds, kind=kind, online_check=online,
                 residual=number(point['residual'], location+' residual'),
                 sketch_residual=number(point['sketch_residual'], location+' sketch'))
        if not k:
            check(point, seconds=0., residual=1., sketch_residual=1., kind='initial')
            p.update(basis_rank=0, solution_rank=0)
        else:
            require(online or kind == 'offline', location+' unknown kind')
            if k == steps or k % c['period'] == 0 or p['sketch_residual'] <= c['tol']:
                require(online, location+' lacks mandatory check')
            basis = r['basis_ranks'][k-1]
            solution = point['solution_ranks']
            for label, ranks in [('basis',basis), ('solution',solution)]:
                require(len(ranks) == d-1 and all(type(i) is int and 1 <= i <= c['rank_cap']
                                                   for i in ranks), location+' invalid '+label+' ranks')
                p.update(zip(rank_columns(label, d-1), ranks))
                p[label+'_rank'] = max(ranks)
            check(point, last_basis_rank=max(basis), solution_rank=max(solution))
            check(r['iterations'][k-1], step=k, seconds=seconds,
                  sketch_residual=p['sketch_residual'], basis_rank=max(basis))
            peak_basis = max(peak_basis, *basis)
            peak_all = max(peak_all, *solution)
            size += 8*n*sum(a*b for a,b in zip([1]+basis, basis+[1]))
            if online:
                checks += 1
                peak_solution = max(peak_solution, *solution)
                check(point, rank=peak_basis, basis_bytes=size, n_checks=checks)
                for f in cumulative:
                    p[f] = number(point[f],location+' '+f)
                    require(p[f] >= cumulative[f], location+' decreasing '+f)
                    cumulative[f] = p[f]
                require(sum(cumulative.values()) <= seconds, location+' check times exceed solver time')
        p.update(peak_basis_rank=peak_basis, basis_bytes=size)
        curves.append(p)
    end = curves[-1]
    check(stats, reconstruction_s=end['reconstruction_s'])
    check(r, online=end['seconds'], residual=end['residual'], sketch_residual=end['sketch_residual'],
          peak_basis_rank=peak_basis, peak_solution_rank=peak_solution, peak_basis_bytes=size,
          peak_rank=max(peak_basis,peak_solution), n_checks=checks, check_s=end['check_s'])
    row.update(steps=steps, solution_rank=end['solution_rank'], peak_solution_rank_with_replay=peak_all,
               n_replay=steps-checks)
    return curves


def validate_center(stats, row):
    """Audit the optional Markov constant correction from pc20.center_bundle."""
    pc = stats.get('pc', {})
    if not any(k in pc for k in CENTER + ['center_history']):
        return
    require(row['case'] == 'markov', 'unexpected centering on a non-Markov case')
    history = pc['center_history']
    require(isinstance(history, list) and 1 <= len(history) <= 12, 'invalid center_history length')
    shift = 0.
    for m, entry in enumerate(history):
        require(isinstance(entry, list) and len(entry) == 4, f'invalid center_history row {m}')
        index, delta, defect, rank = entry
        require(type(index) is int and index == m, 'out-of-order center_history')
        require(type(delta) in (int, float) and math.isfinite(delta), 'invalid center increment')
        require(type(rank) is int and rank >= 1, 'invalid centering intermediate rank')
        number(defect, 'center_history defect')
        require((m == len(history)-1) == (defect < 1.e-8 or m == 11),
                'center_history violates the stopping rule')
        shift += delta
    if 'center_iterations' in pc:
        check(pc, center_iterations=len(history))
    require(type(pc['shift']) in (int, float) and math.isfinite(pc['shift']) and
            math.isclose(pc['shift'], shift, rel_tol=1.e-12, abs_tol=1.e-15),
            'shift differs from the sum of center_history increments')
    require(number(pc['center_defect'], 'center_defect') == defect,
            'center_defect differs from final center_history entry')
    center_s = number(pc['center_s'], 'center_s')
    center_pc_s = number(pc['center_pc_s'], 'center_pc_s')
    for k in PC_TIMES:
        if k in pc:
            check(pc, **{k:row[k]})
    require(center_pc_s <= min(center_s, row['pc_apply_s']) + 1.e-9,
            'center_pc_s exceeds centering or preconditioner time')
    require(len(history) > 1 or center_pc_s == 0., 'initial correction does not call the preconditioner')
    # The initial basis construction already includes the first two PC calls.
    # Count PC work once. The final residual check runs after centering.
    subtotal = (row['pc_setup_s'] + row['pc_apply_s'] - center_pc_s + center_s +
                row['check_s'] + row['reconstruction_s'])
    require(subtotal <= row['online_s'] + 1.e-9, 'centering and solver times exceed online_s')
    row.update(center_s=center_s, center_pc_s=center_pc_s, center_defect=defect,
               shift=pc['shift'], center_iterations=len(history))


def validate_metrics(r, row):
    stats, verification = r['stats'], r['verification']
    local, final = stats['local_round_stats'], stats['final_round_stats']
    for part in (local,final):
        check(part, initial_block=32, increment=32, probe_columns=16)
        if not row['history']:
            check(part, predicted_splits=0)
    check(final, calls=r['n_checks'])
    check(stats, tt_rounds=local['calls']+final['calls'])
    row.update(online_s=r['online'], wall_s=r['wall'], setup_s=stats['setup_seconds'],
               reconstruction_s=stats['reconstruction_s'], tt_rounds=stats['tt_rounds'],
               basis_expansions=local['basis_expansions'], solution_expansions=final['basis_expansions'],
               predicted_splits=local['predicted_splits']+final['predicted_splits'],
               online_full_span_qr=local.get('full_span_qr',0)+final.get('full_span_qr',0),
               offline_full_span_qr=sum(p.get('full_span_qr',0) for p in r['points']))
    row['audit_rel'] = verification['audit_rel']
    for f in ('centered_rel','null_rel'):
        if row['case'] == 'markov' and verification.get(f) in (None,'unavailable'):
            continue
        row[f] = verification[f]
    if row['case'] == 'repair':
        row['oracle_check'] = verification['oracle_check']
        require(number(row['oracle_check'], 'oracle_check') <= 1.e-10, 'analytical reference check failed')
    if r['config']['smoke']:
        row['dense_rel'] = verification['dense_rel']
    if verification.get('solution_rel') not in (None,'unavailable'):
        row['solution_rel'] = verification['solution_rel']
    row.update({f:stats[f] for f in PC_TIMES if f in stats})
    row['audit_gap'] = max(abs(number(row[k],k)-number(r['residual'],'residual'))
                           for k in ('audit_rel','dense_rel') if k in row)
    for f in METRICS:
        if (f in RESIDUALS or f in PC_TIMES) and f not in row and f not in ('residual','sketch_residual'):
            continue
        row[f] = number(row[f] if f in row else r[f],f)
    require(row['wall_s'] >= row['online_s'] >= row['check_s']+row['reconstruction_s'],
            'inconsistent online/check/reconstruction time')
    if row['case'] in PC_CASES:
        validate_center(stats, row)
    if not r['config']['smoke']:
        require(row['peak_allocated_bytes']>0, 'missing GPU memory statistics')
    ok = (row['audit_gap'] <= max(1.e-10,1.e-5*row['residual']) and
          max(row['residual'],row['sketch_residual'],row['audit_rel'],row.get('dense_rel',0)) <= row['tol'])
    require(ok == r['verified_success'], 'verification flag contradicts audit/thresholds')
    require(not ok or row['status'] == 'converged', 'verified without a converged solver')
    row['verified_success'] = ok
    if not ok:
        row['error'] = ('terminal audit or tolerance not met' if row['status']=='converged'
                        else row['status'])


def write_csv(path, fields, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, variants, cases=CASES):
    result = []
    metrics = METRICS + (CENTER if 'markov' in cases else [])
    for case, variant in product(cases, variants):
        group = [r for r in rows if r['case']==case and r['variant']==variant]
        counts = Counter(r['status'] for r in group)
        valid = [r for r in group if r['verified_success']]
        entry = dict(case=case, variant=variant, expected=len(group), verified=len(valid),
                     recorded=len(group)-counts['missing'], missing=counts['missing'],
                     not_verified=len(group)-counts['missing']-len(valid),
                     errors=counts['failed']+counts['invalid'])
        for f in ('failed','invalid','time_limit','iteration_limit','basis_breakdown'):
            entry[f]=counts[f]
        for f in ['hardware','source_sha256']+CASE_SETTINGS:
            entry[f]='|'.join(sorted({r[f] for r in group if r.get(f)}))
        entry['verified_seeds']='|'.join(str(r['seed']) for r in valid)
        entry['missing_seeds']='|'.join(str(r['seed']) for r in group if r['status']=='missing')
        for f in metrics:
            vals=[r[f] for r in valid if f in r]
            entry['median_'+f]=statistics.median(vals) if vals else None
        result.append(entry)
    return result


def report(root, smoke=False, allow_case_hash=False, seeds=None, strict=False, preconditioned=False):
    require(not (strict and preconditioned), 'strict and preconditioned are separate batches')
    paths = sorted(root.glob('*.json'))
    require(paths, f'no JSON inputs in {root}')
    seeds = tuple(seeds or (SEEDS[:1] if smoke else SEEDS))
    require(len(set(seeds))==len(seeds), 'duplicate requested seed')
    variants = ('recent_fixed',) if strict else VARIANTS
    cases = PC_CASES if preconditioned else CASES
    ordered = list(product(cases,variants,seeds))
    filename = re.compile(rf"({'|'.join(cases)})_({'|'.join(VARIANTS)})_(\d+)")
    rows, curves, issues = {}, {}, []
    for path in paths:
        match = filename.fullmatch(path.stem)
        if not match:
            issues.append(f'{path.name}: unexpected filename')
            continue
        key = (match[1],match[2],int(match[3]))
        if key not in ordered or key in rows:
            issues.append(f'{path.name}: unexpected or duplicate run')
            continue
        try:
            r = json.loads(path.read_text(encoding='utf-8-sig'))
            row = validate_metadata(r,key,smoke,1.e-7 if strict else 1.e-6)
            if row['status'] != 'failed':
                pts = validate_curve(r,row)
                validate_metrics(r,row)
                curves[key]=pts
        except (ValueError,KeyError,TypeError,IndexError,AttributeError,OverflowError) as exc:
            row = dict(key_values(key), status='invalid', verified_success=False, error=str(exc))
            issues.append(f'{path.name}: {exc}')
        rows[key] = dict(row,file=path.name)

    # Never aggregate incompatible solver builds as if they were paired trials.
    parts = defaultdict(set)
    for k,row in rows.items():
        if row['status'] == 'invalid':
            continue
        for field in ['n','d','torch_version','hardware','source_sha256']+CASE_SETTINGS:
            scope = k[0] if field in CASE_SETTINGS or (field=='source_sha256' and allow_case_hash) else 'all'
            parts[(field,scope)].add(row[field])
    for (field,scope), values in parts.items():
        if len(values)==1:
            continue
        msg=f'{scope}: mixed {field}: {sorted(values)}'
        issues.append(msg)
        for k,row in rows.items():
            if scope not in ('all',k[0]):
                continue
            row.update(status='invalid', verified_success=False,
                       error=' | '.join(filter(None,(row.get('error'),msg))))
            curves.pop(k,None)
    for key in ordered:
        rows.setdefault(key,dict(key_values(key),status='missing',verified_success=False,
                                 error='missing file'))
    summaries = [rows[k] for k in ordered]
    all_points = []
    for k in ordered:
        for p in curves.get(k,()):
            all_points.append(dict(p,verified_success=rows[k]['verified_success']))
    bonds = max((r.get('d',1)-1 for r in summaries), default=0) if smoke else 19
    groups = aggregate(summaries,variants,cases)
    extra = CENTER if preconditioned else []
    write_csv(root/'summary.csv',SUMMARY+extra,summaries)
    write_csv(root/'curves.csv',POINTS+rank_columns('basis',bonds)+rank_columns('solution',bonds),all_points)
    write_csv(root/'aggregate.csv',GROUP+['median_'+key for key in METRICS+extra],groups)
    for issue in issues:
        print('ERROR', issue, file=sys.stderr)
    counts={k:sum(r[k] for r in groups) for k in
            ('expected','recorded','verified','not_verified','missing','failed','invalid','errors')}
    counts.update(points=len(all_points),validation_issues=len(issues))
    print(json.dumps(counts,sort_keys=True))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,help='flat JSON directory and report destination')
    parser.add_argument('--smoke',action='store_true',help='only CPU smoke inputs in a separate folder')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--strict',action='store_true',help='independent recent_fixed 1e-7 audit batch')
    mode.add_argument('--preconditioned',action='store_true',
                      help='markov and convection runs in highdim/preconditioned')
    parser.add_argument('--allow-case-hash',action='store_true',
                        help='permit distinct source hashes across cases, never within one case')
    parser.add_argument('--seeds',type=int,nargs='+',help='expected seeds (default 20261114..20261118)')
    parser.add_argument('--require-complete',action='store_true',help='also return nonzero for missing runs')
    options = parser.parse_args()
    folder = 'preconditioned' if options.preconditioned else 'strict' if options.strict else 'a100'
    root = options.root or DEFAULT_ROOT.parent/folder
    batch_dirs = {DEFAULT_ROOT.parent/f for f in ('a100','strict','preconditioned')}
    if options.smoke and root.resolve() in batch_dirs:
        parser.error('smoke input requires a separate --root')
    if root.resolve() in batch_dirs and root.resolve() != DEFAULT_ROOT.parent/folder:
        parser.error('the selected --root belongs to another experiment batch')
    try:
        result=report(root,options.smoke,options.allow_case_hash,options.seeds,options.strict,options.preconditioned)
    except (OSError,ValueError) as exc:
        parser.error(str(exc))
    return int(bool(result['validation_issues'] or (options.require_complete and result['missing'])))


if __name__=='__main__':
    sys.exit(main())
