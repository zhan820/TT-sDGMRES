"""Build an extra Colab cell for cases 18–30 after loss of the original VM.

Local: python continue_scaling.py --cell --expected-gpu L4 --through 30
Colab: run scaling-install, then the generated cell. Never run scaling-run.
Only the new observations are archived. The 17 original L4 rows stay local.
"""
import argparse
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import zipfile
import zlib

HERE = Path(__file__).resolve().parent
STOPS = (20, 25, 30)
GPUS = ('L4', 'A100', 'T4')


def module(name):
    spec = importlib.util.spec_from_file_location('_scaling_' + name, HERE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def checked_sources():
    helper = module('resume_t4')
    for name, expected in helper.EXPECTED_SOURCE_HASHES.items():
        path = HERE / name
        if name == 'tt_ops.py' and not path.exists():
            path = HERE.parent / 'drazin_correctness' / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError('Frozen source changed: ' + name)
    runner = module('run_experiment')
    plan = runner.plan(False)
    cases = [(runner.key(c), c) for c in plan['cases']]
    if cases != helper.expected_cases() or set(helper.ORIGINAL_RECORD_HASHES) != {k for k, _ in cases[:17]}:
        raise RuntimeError('Original case list changed.')
    return helper, runner, plan, cases


def memory_skip(case, key, plan, env):
    estimate = 8 * case['N'] * (plan['settings']['m'] + case['index'] + 1 + 12)
    budget = int(env['gpu_total_bytes'] * plan['memory_budget_fraction'])
    if case['method'] == 'dgmres' and estimate > budget:
        return dict(case, run_key=key, status='skipped_memory_budget',
                    estimated_full_vector_bytes=estimate, memory_budget_bytes=budget,
                    performance_timing_eligible=False)


def collect(root, helper, plan, cases):
    """Read only the continuation batches. Never write into results_L4."""
    saved = {}
    for folder in sorted(root.glob('results_*')):
        manifest = helper.read_json(folder / 'manifest.json')
        env = manifest['environment']
        if manifest != dict(plan, environment=env, formal_execution_started=True):
            raise RuntimeError('Different settings in ' + str(folder))
        if folder.name.split('_')[-1] != helper.semantic_hash(env)[:16]:
            raise RuntimeError('Changed GPU environment in ' + str(folder))
        for key, row in helper.read_rows(folder, cases).items():
            if key in helper.ORIGINAL_RECORD_HASHES or key in saved:
                raise RuntimeError('Duplicate configuration: ' + key)
            if 'true_relative_residual' in row:
                history = helper.read_json(folder / 'histories' / (key + '.json'))
                if history['case'] != dict(cases)[key] or history['config'] != plan['settings']:
                    raise RuntimeError('Mismatched case history: ' + key)
            saved[key] = (folder, env['gpu'], row)
    return saved


def report(root, runner, cases, saved):
    rows = [dict(case_number=i, actual_gpu=saved[k][1], batch=saved[k][0].name,
                 **saved[k][2]) for i, (k, _) in enumerate(cases, 1) if k in saved]
    missing = [i for i, (k, _) in enumerate(cases, 1) if i >= 18 and k not in saved]
    path = root / 'results.jsonl'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows), encoding='utf-8')
    tmp.replace(path)
    summary = dict(scope='cases 18-30 only; compare timings within one GPU model',
                   planned_runs=13, recorded_cases=len(rows), missing_cases=missing,
                   completed_solves=sum('true_relative_residual' in r for r in rows),
                   converged=sum(bool(r.get('residual_success')) for r in rows),
                   all_cases_recorded=not missing, total_with_prior_L4=17 + len(rows))
    runner.json_write(root / 'summary.json', summary)
    print(json.dumps(dict(event='continuation_status', **summary)), flush=True)


def archive(root, stop, emit):
    """Cumulative, atomic snapshot. Exclude solution arrays and orphaned files."""
    target = root.parent / f'storage_scaling_through_{stop}.zip'
    temp = target.with_suffix('.tmp')
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(root.rglob('*')):
            rel = path.relative_to(root)
            if not path.is_file() or 'solutions' in rel.parts or path.suffix not in ('.json', '.jsonl', '.py', '.log'):
                continue
            if path.parent.name in ('histories', 'warmup') and not (path.parent.parent/'records'/path.name).exists():
                continue
            z.write(path, arcname='continuation/' + rel.as_posix())
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:
            raise RuntimeError('Archive integrity check failed.')
    temp.replace(target)
    raw = target.read_bytes()
    print(json.dumps(dict(event='continuation_archive', archive=str(target), bytes=len(raw),
                          sha256=hashlib.sha256(raw).hexdigest())), flush=True)
    if emit:
        print('SCALING_CONTINUATION_BASE64_BEGIN', base64.b64encode(raw).decode('ascii'),
              'SCALING_CONTINUATION_BASE64_END', sep='\n', flush=True)
    return target


def run_one(folder, number, key, case, gpu, plan, env, helper):
    record = folder / 'records' / (key + '.json')
    if record.exists():
        raise RuntimeError('A saved record appeared: ' + key)
    skip = memory_skip(case, key, plan, env)
    if skip:
        helper.write_new_record(folder, key, skip)
        return
    command = [sys.executable, str(HERE / 'run_experiment.py'), '--run', '--device', 'cuda',
               '--expected-gpu', gpu, '--output', str(folder), '--single-case', str(number - 1)]
    log = folder / 'logs' / (key + '.log')
    with log.open('a', encoding='utf-8') as stream:
        try:
            process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                     timeout=1500, check=False)
        except subprocess.TimeoutExpired:
            if not record.exists():
                helper.write_new_record(folder, key, dict(case, run_key=key,
                    status='process_time_limit', time_limit_seconds=1500, performance_timing_eligible=False))
            return
    if not record.exists():
        helper.write_new_record(folder, key, dict(case, run_key=key, status='execution_failed',
            error='Child process exit ' + str(process.returncode), performance_timing_eligible=False))
        print(log.read_text(encoding='utf-8')[-2000:], flush=True)
        raise RuntimeError('Child failed. Check the GPU and log before continuing.')


def resume(gpu='L4', through=30, start=18, emit=True):
    """Colab only. Start/end are inclusive, with one-based case numbering."""
    import fcntl
    if gpu not in GPUS or through not in STOPS or not 18 <= start <= through:
        raise ValueError('Invalid GPU or case range.')
    helper, runner, plan, cases = checked_sources()
    if HERE != helper.WORK:
        raise RuntimeError('Run the generated cell in /content/storage_scaling after scaling-install.')
    with (HERE / 'continuation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        helper.require_idle()
        # Additional records in the original runtime must not be repeated.
        for folder in HERE.glob('results_*'):
            for key, row in helper.read_rows(folder, cases).items():
                if helper.semantic_hash(row) != helper.ORIGINAL_RECORD_HASHES.get(key):
                    raise RuntimeError('Extra or conflicting record outside continuation: ' + key)
        env = runner.configure('cuda', gpu)
        print(json.dumps(dict(event='hardware_verified', **env)), flush=True)
        root = HERE / 'continuation'
        root.mkdir(exist_ok=True)
        prior = dict(origin='scaling-run terminal rows only, held locally; no original VM checkpoint',
                     actual_gpu='NVIDIA L4', record_hashes=helper.ORIGINAL_RECORD_HASHES)
        index = root / 'prior.json'
        if index.exists() and helper.read_json(index) != prior:
            raise RuntimeError('Original L4 inventory differs.')
        runner.json_write(index, prior)
        saved = collect(root, helper, plan, cases)
        folder = root / ('results_' + gpu + '_' + helper.semantic_hash(env)[:16])
        folder.mkdir(exist_ok=True)
        for sub in ('records', 'histories', 'solutions', 'warmup', 'source', 'logs'):
            (folder / sub).mkdir(exist_ok=True)
        runner.json_write(folder / 'manifest.json', dict(plan, environment=env, formal_execution_started=True))
        for name in runner.SOURCE_NAMES:
            (folder / 'source' / name).write_bytes((HERE / name).read_bytes())
        report(root, runner, cases, saved)
        for number in range(start, through + 1):
            key, case = cases[number - 1]
            stop = next(s for s in STOPS if number <= s)
            if key in saved:
                print(f'Already recorded: {number}, {saved[key][1]}, {saved[key][2]["status"]}', flush=True)
                continue
            helper.require_idle()
            print(json.dumps(dict(event='case_start', case_number=number, gpu=env['gpu'], **case)), flush=True)
            try:
                run_one(folder, number, key, case, gpu, plan, env, helper)
            finally:
                after = collect(root, helper, plan, cases)
                if any(after.get(k) != v for k, v in saved.items()):
                    raise RuntimeError('A previous observation changed.')
                saved = after
                if key in saved:
                    print(json.dumps(dict(event='recorded', case_number=number, actual_gpu=env['gpu'],
                                          **saved[key][2])), flush=True)
                report(root, runner, cases, saved)
                archive(root, stop, emit and (number == stop or sys.exc_info()[0] is not None))
        print(f'Finished requested range {start}–{through}. See summary for missing cases.', flush=True)


def build_cell(gpu, through, start, emit):
    helper, _, _, cases = checked_sources()
    rows = helper.read_rows(HERE / 'results_L4', cases)
    hashes = {k: helper.semantic_hash(rows[k]) for k, _ in cases[:17]}
    if hashes != helper.ORIGINAL_RECORD_HASHES:
        raise RuntimeError('The first 17 local L4 observations have changed.')
    if not 18 <= start <= through:
        raise ValueError('Invalid range.')
    sources = {name: (HERE / name).read_text(encoding='utf-8')
               for name in ('continue_scaling.py', 'resume_t4.py')}
    payload = json.dumps(sources).encode()
    data = base64.b64encode(zlib.compress(payload, 9)).decode('ascii')
    return f"""# Experiment 2 continuation. Run scaling-install first. Keep the original scaling-run output.
from pathlib import Path
import base64, hashlib, json, runpy, zlib
SCALING_WORK = Path('/content/storage_scaling')
assert (SCALING_WORK/'run_experiment.py').is_file(), 'Run scaling-install first.'
scaling_code = zlib.decompress(base64.b64decode({data!r}))
assert hashlib.sha256(scaling_code).hexdigest() == {hashlib.sha256(payload).hexdigest()!r}
for name, code in json.loads(scaling_code).items():
    path = SCALING_WORK / name
    if path.exists() and path.read_text(encoding='utf-8') != code:
        raise RuntimeError('Different continuation code already exists: ' + name)
    if not path.exists():
        path.write_text(code, encoding='utf-8')
scaling_controller = runpy.run_path(str(SCALING_WORK / 'continue_scaling.py'))
scaling_controller['resume'](gpu={gpu!r}, through={through}, start={start}, emit={emit!r})
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cell', action='store_true', help='print the Colab cell without running it')
    parser.add_argument('--expected-gpu', choices=GPUS, default='L4')
    parser.add_argument('--through', type=int, choices=STOPS, default=30)
    parser.add_argument('--start', type=int, default=18)
    parser.add_argument('--no-embed', action='store_true', help='save zip files without printing base64')
    args = parser.parse_args()
    if args.cell:
        print(build_cell(args.expected_gpu, args.through, args.start, not args.no_embed))
    else:
        parser.print_help()
