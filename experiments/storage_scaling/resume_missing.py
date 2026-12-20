"""Resume the interrupted L4 batch without rerunning saved configurations.

Paste this file into one Colab code cell in the original runtime.  It deliberately
refuses a replacement runtime or missing original records.  It does not alter
the frozen solver, runner, settings, or saved observations.
"""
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


def main():
    require_idle()
    manifest, before, missing = validate_files()
    # The verified runner imports only stdlib at module load time.  configure
    # below is the first call that imports torch and checks the actual GPU.
    spec = importlib.util.spec_from_file_location('_storage_scaling_resume_runner',
                                                WORK / 'run_experiment.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    environment = runner.configure('cuda', 'L4')
    current_manifest = dict(runner.plan(False), environment=environment,
                            formal_execution_started=True)
    if current_manifest != manifest:
        raise RuntimeError('The full runtime environment or experiment plan differs '
                           'from the original manifest. Nothing was launched.')
    print(json.dumps(dict(event='resume_hardware_verified', **environment)), flush=True)
    require_idle()
    if not missing:
        print(json.dumps(dict(event='all_cases_already_recorded', recorded_cases=30,
                              converged=sum(bool(r.get('residual_success'))
                                            for r in before.values()))), flush=True)
        return
    command = [sys.executable, str(WORK / 'run_experiment.py'), '--run',
               '--device', 'cuda', '--expected-gpu', 'L4', '--output', str(OUTPUT)]
    print(json.dumps(dict(event='resuming_missing_only', preserved_records=len(before),
                          missing_cases=len(missing), command=command)), flush=True)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1, start_new_session=True)
    interrupted = False
    returncode = None
    try:
        for line in process.stdout:
            print(line, end='', flush=True)
        returncode = process.wait()
    except KeyboardInterrupt:
        interrupted = True
        print('\nResume interrupted; preserving saved records and stopping this batch group.',
              flush=True)
    finally:
        if group_members(process.pid):
            stop_owned_group(process)
        if process.stdout is not None:
            process.stdout.close()
    _, after, remaining = validate_files()
    for key, row in before.items():
        if after.get(key) != row:
            raise RuntimeError('A previously saved record changed during resume: ' + key)
    print(json.dumps(dict(event='resume_status', interrupted=interrupted,
                          runner_returncode=returncode, recorded_cases=len(after),
                          remaining_cases=len(remaining), all_cases_recorded=not remaining,
                          converged=sum(bool(r.get('residual_success')) for r in after.values()),
                          completed_solves=sum('true_relative_residual' in r
                                               for r in after.values()))), flush=True)
    if interrupted or returncode != 0 or remaining:
        raise RuntimeError('The batch is incomplete or its runner was interrupted; '
                           'saved records are retained. Review resume_status before continuing.')


if __name__ == '__main__':
    main()
