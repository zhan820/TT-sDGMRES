"""Recover verified Colab continuation archives and separately label stdout-only rows."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import zipfile

import audit_results as audit
import continue_scaling as ctl
from retrieve_results import NOTEBOOK

HERE = Path(__file__).resolve().parent
HELPER, RUNNER, PLAN, CASES = ctl.checked_sources()
MEMBER = re.compile(
    r'continuation/(?:prior\.json|summary\.json|results\.jsonl|results_(?:T4|L4|A100)_[a-f0-9]{16}/'
    r'(?:manifest\.json|source/[a-z_]+\.py|(?:warmup|histories|records)/[a-f0-9]{16}\.json|logs/[a-f0-9]{16}\.log))')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def batch_name(env):
    model = re.search(r'(?<![A-Z0-9])(T4|L4|A100)(?![A-Z0-9])', env['gpu'].upper())
    check(model and env['device'] == 'cuda' and env['dtype'] == 'float64' and
          env['gpu_total_bytes'] > 0 and env['torch'] and env['cuda'], 'Invalid CUDA environment.')
    return 'results_' + model[1] + '_' + HELPER.semantic_hash(env)[:16]


def observation(number, row, env, archived):
    check(18 <= number <= 30, 'Unexpected continuation case number.')
    key, case = CASES[number - 1]
    check(row['run_key'] == key and all(row[k] == v for k, v in case.items()),
          f'Mismatched case {number}.')
    status = row['status']
    skip = ctl.memory_skip(case, key, PLAN, env)
    if skip or status == 'skipped_memory_budget':
        check(row == skip, f'Incorrect memory-budget decision for {number}.')
    if status in audit.NO_SOLUTION:
        check(row['performance_timing_eligible'] is False and 'solve_call_seconds' not in row and
              'true_relative_residual' not in row, f'Invalid failure/skip data for {number}.')
    else:
        check(status in audit.SOLVED and row['phase'] == 'timing' and
              row['performance_timing_eligible'] is True and all(audit.finite_nonnegative(row[k])
              for k in ('true_relative_residual', 'relative_solution_error', 'iterations',
                        'solve_call_seconds', 'peak_basis_bytes', 'peak_gpu_allocated_bytes')) and
              row['residual_success'] == (status in ('converged', 'zero_transformed_rhs')) and
              (not row['residual_success'] or row['true_relative_residual'] <= PLAN['settings']['tol'] * (1+1e-8)),
              f'Invalid terminal result for {number}.')
    return dict(case_number=number, batch=batch_name(env), actual_gpu=env['gpu'],
                source='archived' if archived else 'terminal_only',
                has_history=archived and status in audit.SOLVED, row=row)


def verify_archive(root, raw):
    """Unpack in a temporary directory only. Do not execute archived code."""
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        check(sum(x.file_size for x in z.infolist()) <= 128 * 2**20, 'Oversized continuation ZIP.')
        for entry in z.infolist():
            check(MEMBER.fullmatch(entry.filename), 'Unexpected ZIP member: ' + entry.filename)
            path = root.parent / entry.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as out:
                out.write(z.read(entry))
    prior = HELPER.read_json(root / 'prior.json')
    check(prior['actual_gpu'] == 'NVIDIA L4' and prior['record_hashes'] == HELPER.ORIGINAL_RECORD_HASHES,
          'Original L4 inventory mismatch.')
    saved = ctl.collect(root, HELPER, PLAN, CASES)
    envs, rows, observed = {}, [], []
    for folder in root.glob('results_*'):
        env = HELPER.read_json(folder / 'manifest.json')['environment']
        check(folder.name == batch_name(env), 'The GPU model and batch name disagree.')
        envs[folder.name] = env
        subset = [row for batch, _, row in saved.values() if batch == folder]
        # The controller writes only a cumulative log. Supply derived per-batch
        # counts to the existing audit in the temporary directory, never export them.
        log = folder / 'results.jsonl'
        log.write_text(''.join(json.dumps(r) + '\n' for r in subset), encoding='utf-8')
        RUNNER.json_write(folder / 'summary.json', counts(subset))
        result = audit.audit(folder, allow_partial=True, recompute=False)
        check(result['record_audit_passed'], str(result['errors']))
        log.unlink()
        (folder / 'summary.json').unlink()
        check({p.name for p in (folder / 'source').glob('*')} == set(PLAN['sources']), 'Unexpected source.')
        for p in (folder / 'histories').glob('*.json'):
            check(p.stem in saved and saved[p.stem][0] == folder and saved[p.stem][2]['status'] in audit.SOLVED,
                  'Orphan history: ' + p.name)
    for i, (key, _) in enumerate(CASES, 1):
        if key in saved:
            folder, actual, row = saved[key]
            rows.append(dict(case_number=i, actual_gpu=actual, batch=folder.name, **row))
            observed.append(observation(i, row, envs[folder.name], True))
    log = (root / 'results.jsonl').read_text(encoding='utf-8').splitlines()
    check([json.loads(line) for line in log] == rows, 'Archive records and results.jsonl differ.')
    missing = [i for i, (k, _) in enumerate(CASES, 1) if i >= 18 and k not in saved]
    summary = HELPER.read_json(root / 'summary.json')
    expected = dict(counts(rows), planned_runs=13, missing_cases=missing, all_cases_recorded=not missing,
                    total_with_prior_L4=17 + len(rows))
    check(all(summary[k] == v for k, v in expected.items()), 'Incorrect continuation summary.')
    return envs, observed


def counts(rows):
    return dict(recorded_cases=len(rows), completed_solves=sum('true_relative_residual' in r for r in rows),
                converged=sum(bool(r.get('residual_success')) for r in rows))


def events(cell):
    text = ''.join(''.join(o.get('text', '')) for o in cell.get('outputs', []) if o.get('name', 'stdout') == 'stdout')
    lines = iter(text.splitlines())
    header = None
    for line in lines:
        if line.startswith('{'):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # Incomplete final line from a running notebook.
            if event.get('event') == 'continuation_archive':
                header = event
            else:
                yield event, None
        elif line.strip() == 'SCALING_CONTINUATION_BASE64_BEGIN':
            check(header is not None, 'Missing archive declaration.')
            chunks = []
            for line in lines:
                if line.strip() == 'SCALING_CONTINUATION_BASE64_END':
                    raw = base64.b64decode(''.join(chunks), validate=True)
                    check(len(raw) == header['bytes'] and hashlib.sha256(raw).hexdigest() == header['sha256'],
                          'Incorrect ZIP size or SHA-256.')
                    yield header, raw
                    header = None
                    break
                chunks.append(line.strip())
            else:
                yield dict(event='partial_archive'), None


def recover(notebook=NOTEBOOK, destination=HERE / 'continuation', verify_only=False):
    local = HELPER.read_rows(HERE / 'results_L4', CASES)
    check({k: HELPER.semantic_hash(local[k]) for k, _ in CASES[:17]} == HELPER.ORIGINAL_RECORD_HASHES,
          'Original 17 L4 rows changed.')
    cells = HELPER.read_json(notebook)['cells']
    gpu, env, partial = None, None, False
    rows, files, envs, archives = {}, {}, {}, {}
    index = destination / 'inventory.json'
    if index.exists():
        previous = HELPER.read_json(index)
        rows.update({r['case_number']: r for r in previous['observations']})
        envs.update(previous['environments'])
        archives.update({h['sha256']: h for h in previous['archives']})

    def add(item):
        i = item['case_number']
        old = rows.get(i)
        if old:
            check(old['batch'] == item['batch'] and old['row'] == item['row'], f'Conflicting case {i}.')
        if not old or item['source'] == 'archived':
            rows[i] = item

    for cell in cells:
        name = cell.get('metadata', {}).get('id', cell.get('id'))
        if name not in ('scaling-continue-gpu', 'scaling-continue-run'):
            continue
        for event, raw in events(cell):
            kind = event.get('event')
            if name == 'scaling-continue-gpu':
                if 'actual_gpu' in event:
                    gpu = event
            elif kind == 'hardware_verified':
                env = {k:v for k,v in event.items() if k != 'event'}
                if gpu:
                    check((gpu['actual_gpu'], gpu['torch'], gpu['cuda'], gpu['memory_GiB']) ==
                          (env['gpu'], env['torch'], env['cuda'], env['gpu_total_bytes'] / 2**30),
                          'GPU check and runtime disagree.')
                envs[batch_name(env)] = env
            elif kind == 'recorded':
                check(env and event['actual_gpu'] == env['gpu'], 'Unverified terminal GPU.')
                row = {k:v for k,v in event.items() if k not in ('event', 'case_number', 'actual_gpu')}
                add(observation(event['case_number'], row, env, False))
            elif kind == 'partial_archive':
                partial = True
            elif raw is not None:
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / 'continuation'
                    batches, observed = verify_archive(root, raw)
                    check(not env or batch_name(env) in batches, 'Archive lacks the active GPU batch.')
                    envs.update(batches)
                    for item in observed:
                        add(item)
                    archives[event['sha256']] = dict(event, cases=[r['case_number'] for r in observed])
                    for path in root.glob('results_*/**/*'):
                        if path.is_file():
                            rel, data = path.relative_to(root), path.read_bytes()
                            check(rel not in files or files[rel] == data, 'Conflicting archive file: ' + str(rel))
                            files[rel] = data
    ordered = [rows[i] for i in sorted(rows)]
    inventory = dict(prior_L4_terminal_records=17, solution_arrays_available=False,
                     environments=envs, archives=list(archives.values()), partial_archive=partial,
                     archived=[i for i in sorted(rows) if rows[i]['source'] == 'archived'],
                     terminal_only=[i for i in sorted(rows) if rows[i]['source'] == 'terminal_only'],
                     missing=[i for i in range(18, 31) if i not in rows], observations=ordered)
    for rel, data in files.items():
        target = destination / rel
        check(not target.exists() or target.read_bytes() == data, 'Local raw data conflict: ' + str(rel))
    if not verify_only and (rows or archives):
        destination.mkdir(parents=True, exist_ok=True)
        for rel, data in files.items():
            target = destination / rel
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(data)
        RUNNER.json_write(index, inventory)
    return inventory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', type=Path, default=NOTEBOOK)
    parser.add_argument('--destination', type=Path, default=HERE / 'continuation')
    parser.add_argument('--verify-only', action='store_true')
    result = recover(**vars(parser.parse_args()))
    print(json.dumps({k:v for k,v in result.items() if k != 'observations'}, ensure_ascii=False, indent=2))
