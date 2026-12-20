"""T4 continuation of a sealed L4 batch; saved configurations are never rerun."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time

WORK = Path('/content/storage_scaling')
OUTPUT = WORK / 'results_L4'
EXPECTED_SOURCE_HASHES = {'problem.py': '3426dc817246e497c7bbec7698c9cf399571cc629ac88ebe67633274c93144e3', 'solver.py': '39e854e9b3195bd4a52f008bbb9732a02f66eba6908872eae547b9e62d298661', 'tt_ops.py': '93201ded63ec91b22b2f5345c2d4ce45c44776f2902b08e3cbead0ad721a3061', 'run_experiment.py': 'dd77f095e425d3f634d282b46883e02dc0c69084e21a7ec5b4c65dddc04ea880', 'plot_results.py': '66179a881ce0c74fbb76c4aaa52a97f41788338f7748f04e6e4bc0ee956815e1'}
ORIGINAL_RECORD_HASHES = {'01b147a8b85eabb6': 'dbc3be1e6b08fb1399f65da76ec34e831ebcb35964cf981f5ccee00ee784b100', '07b26f1ff255b562': '472ba4a683f951d1f4bb74ebd3735fd1eded446606ca8a1a32f76bd1032f230b', '0e3932badd2b0aa0': '857aaab4848c90b36cbf92f3b9aaeaa64c430dafeac940cec92a7624a4867230', '19c842a79728533e': '283989eec057576cdc74b3fa2103fa7c169c5494b7344c7790f99940e4f0c806', '25373b6adb9616a7': 'd4ba03a24f61868b1b6294049972437ef06c3368f5ac8eae4f3d3a293ca4f956', '4b527dda32b6ab6f': 'ac5a830b82769f9e4ae7bd06662e9137e01fa611a3fdb4c7f61046d816c85c56', '4eef03f6420f95df': '703bfdf3531212d6a4f1f2c6fe253ea7c09e8b3f51d8c2a73fab0280a4b1105c', '52483e0340c85bef': 'c15ee18b34af343175195e87555f9a7716353b1630cd6f79c8333e78e63b53d1', '8e050f8b2f3cf455': '3174f5f75b184eb975cd1731db7f0b7dfeaa11ebed2f9c9b0cf11a9593cbc4ab', '9afeac1705e5278b': 'b91c3b8b3b2f9fb253ddf383fc88e9abc568ff2c98f16f1f1e72c08592502aa9', '9d9ca9f9235821d5': '111bc7ab28a0c3704ac7fb08a355d2bc503a6584c897faeb55c159486cbed664', 'a4c62fae84b65587': '8309067fa8273353ac1e7a0a76e02641bca241ec70842209adcf97347106d76d', 'be13fe6e161f9482': 'f8e54e3553b94fabbb496bfb0096f0fb2488ebca5ab3f64866f38d3f00fc537f', 'c68c116f99ca14dc': '327f4366f3b9c87ea9d0b6d57128e245f7f5e75ac10cbeafe1af354d24bf76cb', 'd514eff74fdcfc96': 'fc96da714bcada59e67d9028cea80426021ec3ec7bc896c9e91e5c53581d2358', 'e2a542899c434919': 'fd696511b772084a09734f10dd440ea918015f85fb413af5f5fd88ad970b424f', 'f6bce5229a6c9d98': 'd9fdcb11e9a7da371471fd4f0ec38943d51b0e9f21dc012ddb5ec2089ff2130d'}


def read_json(path):
    def reject(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=reject)


def semantic_hash(value):
    text = json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def process_info(proc):
    """Read Linux process metadata; vanished processes are ignored."""
    try:
        fields = (proc / 'stat').read_text().rsplit(') ', 1)[1].split()
        arguments = (proc / 'cmdline').read_bytes().split(b'\0')
        return dict(pid=int(proc.name), state=fields[0], pgrp=int(fields[2]),
                    session=int(fields[3]), args=[a.decode(errors='replace')
                                                for a in arguments if a])
    except (FileNotFoundError, ProcessLookupError):
        return None


def processes():
    if not Path('/proc').is_dir() or sys.platform != 'linux':
        raise RuntimeError('Run this helper in the original Colab Linux runtime.')
    return [info for proc in Path('/proc').iterdir() if proc.name.isdigit()
            if (info := process_info(proc)) is not None]


def require_idle():
    runner = str(WORK / 'run_experiment.py')
    active = [p for p in processes() if p['pid'] != os.getpid()
              and p['state'] != 'Z' and runner in p['args']]
    if active:
        print(json.dumps(dict(event='resume_blocked_active_processes',
                              processes=active)), flush=True)
        raise RuntimeError('The original batch still has active processes; '
                           'no second runner was started.')


def expected_cases():
    cases = []
    for order in range(3, 9):
        for method in ('dgmres', 'tt_dgmres', 'tt_sdgmres'):
            for seed in ((0, 1, 2) if method == 'tt_sdgmres' else (0,)):
                case = dict(n=12, order=order, N=12**order, method=method,
                            seed=seed, problem_seed=1729, index=1, cp_rank=4)
                key = hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]
                cases.append((key, case))
    return cases


def validate_files():
    """All checks here are stdlib-only and precede importing torch."""
    if not (OUTPUT / 'manifest.json').is_file():
        raise RuntimeError('The original L4 manifest is missing; nothing was reconstructed or launched.')
    manifest = read_json(OUTPUT / 'manifest.json')
    if manifest.get('sources') != EXPECTED_SOURCE_HASHES:
        raise RuntimeError('Manifest source hashes differ from the frozen experiment.')
    for name, expected in EXPECTED_SOURCE_HASHES.items():
        for path in (WORK / name, OUTPUT / 'source' / name):
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError('Missing or changed frozen source: ' + str(path))
    planned = expected_cases()
    if manifest.get('cases') != [case for _, case in planned]:
        raise RuntimeError('The manifest case list differs from the original 30 cases.')
    by_key = dict(planned)
    rows = {}
    for path in sorted((OUTPUT / 'records').glob('*.json')):
        row = read_json(path)
        key = path.stem
        if key not in by_key or row.get('run_key') != key:
            raise RuntimeError('Unknown or mismatched record key: ' + str(path))
        if any(row.get(field) != value for field, value in by_key[key].items()):
            raise RuntimeError('Record case fields differ: ' + key)
        if not isinstance(row.get('status'), str) or not row['status']:
            raise RuntimeError('Record status is missing: ' + key)
        rows[key] = row
    for key, expected in ORIGINAL_RECORD_HASHES.items():
        if key not in rows:
            raise RuntimeError('An original saved record is missing: ' + key
                               + '. No completed cases will be recreated or rerun.')
        if semantic_hash(rows[key]) != expected:
            raise RuntimeError('An original saved record has changed: ' + key)
    missing = [dict(case_number=i+1, run_key=key, **case)
               for i, (key, case) in enumerate(planned) if key not in rows]
    print(json.dumps(dict(event='resume_inventory', planned_cases=30,
                          saved_records=len(rows),
                          saved=[dict(case_number=i+1, run_key=key,
                                      status=rows[key]['status'])
                                 for i, (key, _) in enumerate(planned) if key in rows],
                          missing=missing)), flush=True)
    return manifest, rows, missing


def group_members(group):
    return [p for p in processes() if p['pgrp'] == group and p['session'] == group
            and p['state'] != 'Z']


def stop_owned_group(process):
    """Stop only the process group created by this helper, including children."""
    previous_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        for sig, seconds in ((signal.SIGINT, 10), (signal.SIGTERM, 10),
                             (signal.SIGKILL, 5)):
            if not group_members(process.pid):
                break
            print(json.dumps(dict(event='stopping_owned_batch',
                                  process_group=process.pid, signal=sig.name)), flush=True)
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline and group_members(process.pid):
                time.sleep(0.2)
        process.wait(timeout=2)
        if group_members(process.pid):
            raise RuntimeError('The owned batch group has not exited; do not launch a duplicate.')
    finally:
        signal.signal(signal.SIGINT, previous_handler)



def read_rows(folder, planned):
    by_key = dict(planned)
    rows = {}
    for path in sorted((folder / 'records').glob('*.json')):
        row = read_json(path)
        key = path.stem
        if key not in by_key or row.get('run_key') != key:
            raise RuntimeError('Unknown or inconsistent saved record: ' + str(path))
        if any(row.get(k) != v for k, v in by_key[key].items()):
            raise RuntimeError('Saved record belongs to a different configuration: ' + key)
        if not isinstance(row.get('status'), str) or not row['status']:
            raise RuntimeError('Saved record has no status: ' + key)
        rows[key] = row
    return rows


def validate_checkpoint():
    manifest, prior, _ = validate_files()
    seal_path = OUTPUT / 'checkpoint_seal.json'
    if not seal_path.is_file():
        raise RuntimeError('The complete L4 checkpoint seal is missing. '
                           'The 17 records recovered from notebook output alone are insufficient.')
    seal = read_json(seal_path)
    if (seal.get('format') != 'storage_scaling_checkpoint_v1'
            or seal.get('records_complete_snapshot') is not True
            or seal.get('no_active_runner') is not True):
        raise RuntimeError('The L4 checkpoint was not sealed after its runner stopped.')
    if hashlib.sha256((OUTPUT / 'manifest.json').read_bytes()).hexdigest() != seal.get('manifest_sha256'):
        raise RuntimeError('The checkpoint manifest does not match its seal.')
    if {key: semantic_hash(row) for key, row in prior.items()} != seal.get('record_hashes'):
        raise RuntimeError('The restored L4 record set differs from the complete checkpoint.')
    files = seal.get('files')
    if not isinstance(files, dict) or not files:
        raise RuntimeError('The L4 checkpoint file inventory is missing.')
    required = {'manifest.json'} | {'records/' + key + '.json' for key in prior}
    required |= {'source/' + name for name in EXPECTED_SOURCE_HASHES}
    if not required.issubset(files):
        raise RuntimeError('The checkpoint does not cover every original record and source.')
    for relative, expected in files.items():
        path = (OUTPUT / relative).resolve()
        if OUTPUT.resolve() not in path.parents:
            raise RuntimeError('Unsafe checkpoint path: ' + relative)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError('Missing or changed checkpoint file: ' + relative)
    return manifest, prior, seal


def write_new_record(folder, key, row):
    target = folder / 'records' / (key + '.json')
    # Exclusive creation is deliberate: the frozen child may have completed
    # just before a timeout/interrupt, and that observation takes precedence.
    with target.open('x', encoding='utf-8') as stream:
        json.dump(row, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def save_status(runner, folder, manifest, prior, current):
    planned = expected_cases()
    if set(prior) & set(current):
        raise RuntimeError('A configuration appears in both the L4 and T4 records.')
    rows = [current[key] for key, _ in planned if key in current]
    (folder / 'results.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    summary = dict(planned_runs=30-len(prior), recorded_cases=len(current),
                   completed_solves=sum('true_relative_residual' in row for row in rows),
                   converged=sum(bool(row.get('residual_success')) for row in rows),
                   all_cases_recorded=len(prior)+len(current)==30,
                   environment=manifest['environment'],
                   prior_L4_records=len(prior), total_planned_runs=30,
                   total_recorded_cases=len(prior)+len(current),
                   timing_comparison='Keep L4 and T4 timing results separate.')
    runner.json_write(folder / 'summary.json', summary)
    import csv
    columns = ['case_number', 'order', 'N', 'method', 'seed', 'actual_gpu', 'status',
               'iterations', 'solve_call_seconds', 'peak_basis_bytes',
               'peak_gpu_allocated_bytes', 'true_relative_residual', 'relative_solution_error']
    with (WORK / 'hardware_inventory.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for number, (key, _) in enumerate(planned, 1):
            if key not in prior and key not in current:
                continue
            row = prior.get(key, current.get(key))
            gpu = PRIOR_GPU if key in prior else manifest['environment']['gpu']
            writer.writerow(dict({name:row.get(name, '') for name in columns},
                                 case_number=number, actual_gpu=gpu))
    print(json.dumps(dict(event='T4_continuation_status', **summary)), flush=True)


def main():
    require_idle()
    prior_manifest, prior, seal = validate_checkpoint()
    spec = importlib.util.spec_from_file_location('_storage_scaling_T4_runner',
                                                WORK / 'run_experiment.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    plan = runner.plan(False)
    original_plan = {key:value for key, value in prior_manifest.items()
                     if key not in ('environment', 'formal_execution_started')}
    if plan != original_plan or prior_manifest.get('formal_execution_started') is not True:
        raise RuntimeError('The original experiment plan or parameters changed.')
    global PRIOR_GPU
    PRIOR_GPU = prior_manifest['environment'].get('gpu')
    if not PRIOR_GPU or 'L4' not in PRIOR_GPU:
        raise RuntimeError('The prior checkpoint does not identify the L4 GPU.')
    environment = runner.configure('cuda', 'T4')
    manifest = dict(plan, environment=environment, formal_execution_started=True)
    folder = WORK / 'results_T4'
    folder.mkdir(exist_ok=True)
    # One continuation controller per runtime; the lock is released on exit.
    import fcntl
    with (WORK / 'continuation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another continuation controller is running.') from exc
        require_idle()
        for name in ('records', 'source', 'histories', 'solutions', 'warmup', 'logs'):
            (folder / name).mkdir(exist_ok=True)
        if (folder / 'manifest.json').exists():
            if read_json(folder / 'manifest.json') != manifest:
                raise RuntimeError('Existing T4 manifest differs; nothing was overwritten.')
        elif any((folder / 'records').glob('*.json')):
            raise RuntimeError('T4 records exist without their manifest.')
        else:
            runner.json_write(folder / 'manifest.json', manifest)
        continuation = dict(format='storage_scaling_T4_continuation_v1',
                            prior_directory='results_L4', result_directory='results_T4',
                            prior_manifest_sha256=seal['manifest_sha256'],
                            prior_record_hashes=seal['record_hashes'],
                            prior_gpu=PRIOR_GPU, current_gpu=environment['gpu'],
                            scope='Only cases absent from both saved record sets',
                            timing_comparison='Separate hardware groups; no cross-GPU speedup.')
        if (folder / 'continuation.json').exists():
            if read_json(folder / 'continuation.json') != continuation:
                raise RuntimeError('The original continuation provenance changed.')
        else:
            runner.json_write(folder / 'continuation.json', continuation)
        for name, expected in EXPECTED_SOURCE_HASHES.items():
            target = folder / 'source' / name
            if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise RuntimeError('Existing T4 source snapshot differs: ' + name)
            if not target.exists():
                target.write_bytes((WORK / name).read_bytes())
        planned = expected_cases()
        current = read_rows(folder, planned)
        if set(current) & set(prior):
            raise RuntimeError('A saved configuration appears in both GPU batches.')
        preserved = {key:semantic_hash(row) for key, row in current.items()}
        print(json.dumps(dict(event='T4_hardware_verified', **environment)), flush=True)
        save_status(runner, folder, manifest, prior, current)
        for index, (key, case) in enumerate(planned):
            if key in prior or key in current:
                continue
            require_idle()
            if (OUTPUT / 'records' / (key + '.json')).exists() or (folder / 'records' / (key + '.json')).exists():
                raise RuntimeError('A new saved record appeared; restart validation before continuing.')
            estimate = 8*case['N']*(plan['settings']['m']+case['index']+1+12)
            budget = int(environment['gpu_total_bytes']*plan['memory_budget_fraction'])
            print(json.dumps(dict(event='T4_case_start', case_number=index+1,
                                  run_key=key, **case)), flush=True)
            if case['method']=='dgmres' and estimate>budget:
                row = dict(case, run_key=key, status='skipped_memory_budget',
                           estimated_full_vector_bytes=estimate, memory_budget_bytes=budget,
                           performance_timing_eligible=False)
                write_new_record(folder, key, row)
            else:
                command = [sys.executable, str(WORK / 'run_experiment.py'), '--run',
                           '--device', 'cuda', '--expected-gpu', 'T4', '--output', str(folder),
                           '--single-case', str(index)]
                log = folder / 'logs' / (key + '.log')
                interrupted = False
                timeout = False
                returncode = None
                with log.open('a', encoding='utf-8') as stream:
                    process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                               text=True, start_new_session=True)
                    try:
                        returncode = process.wait(timeout=1500)
                    except subprocess.TimeoutExpired:
                        timeout = True
                    except KeyboardInterrupt:
                        interrupted = True
                    finally:
                        if group_members(process.pid):
                            stop_owned_group(process)
                print(log.read_text(encoding='utf-8'), end='', flush=True)
                record = folder / 'records' / (key + '.json')
                if not interrupted and not record.exists():
                    row = dict(case, run_key=key, performance_timing_eligible=False)
                    if timeout:
                        row.update(status='process_time_limit', time_limit_seconds=1500)
                    else:
                        row.update(status='execution_failed', error='Child process exit '+str(returncode))
                    write_new_record(folder, key, row)
                if interrupted:
                    current = read_rows(folder, planned)
                    save_status(runner, folder, manifest, prior, current)
                    raise KeyboardInterrupt('T4 continuation interrupted; saved observations retained.')
            current = read_rows(folder, planned)
            for saved_key, expected in preserved.items():
                if semantic_hash(current[saved_key]) != expected:
                    raise RuntimeError('A previously saved T4 result changed: ' + saved_key)
            preserved = {saved_key:semantic_hash(row) for saved_key,row in current.items()}
            save_status(runner, folder, manifest, prior, current)
        # Validate the seal again: every original L4 observation must be intact.
        _, after_prior, _ = validate_checkpoint()
        if after_prior != prior:
            raise RuntimeError('The original L4 results changed during T4 continuation.')
        if len(prior)+len(current)!=30:
            raise RuntimeError('Some configurations are still missing.')
        print('All 30 configurations have records. L4 and T4 timings remain separate.', flush=True)


if __name__ == '__main__':
    main()
