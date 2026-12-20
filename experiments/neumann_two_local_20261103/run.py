"""Run the two requested Neumann comparators sequentially on the local computer."""
from datetime import datetime
from pathlib import Path
import argparse
import json
import math
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL', MPLBACKEND='Agg', PYTHONIOENCODING='utf-8')
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TT_THREADS'):
    os.environ[key] = '1'
if (ROOT / 'vendor/tt_core').is_dir():
    os.environ['TT_CORE_DIR'] = str(ROOT / 'vendor/tt_core')

METHODS = ['tt_dgmres_restarted', 'paper_kr_sdgmres']


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'item'):
        return clean(value.item())
    return value


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def validate(c):
    if c.get('case') != 'neumann' or c.get('preconditioner') != 'none':
        raise ValueError('本次为无预条件的 Neumann 对照。')
    if c.get('methods') != METHODS:
        raise ValueError('只启用重启 TT-DGMRES 与原文路径 KR TT-sDGMRES 两种方法。')
    for key in ('d', 'maxit', 'rank_cap', 'restart_length', 'rows', 'workspace_mib',
                'basis_mib', 'sketch_workspace_mib', 'stta_rank'):
        if type(c.get(key)) is not int or c[key] < 1:
            raise ValueError(key + ' 必须是正整数。')
    if c['d'] < 2 or c['rank_cap'] > 300 or c['restart_length'] < 2 or c['maxit'] < 2:
        raise ValueError('要求 d≥2、秩上限≤300、重启周期和总步数≥2。')
    if c['rows'] < 2 * c['maxit']:
        raise ValueError('KR 草图行数至少为总迭代步数的两倍。')
    if (not c.get('sizes') or len(c['sizes']) > 4 or len(set(c['sizes'])) != len(c['sizes'])
            or any(type(n) is not int or n < 3 for n in c['sizes'])):
        raise ValueError('请选择 1 至 4 个不同的 n≥3 的整数规模。')
    if 'size_enabled' in c:
        switches = c['size_enabled']
        if (set(switches) != {'108', '256', '512', '1024'}
                or any(type(v) is not bool for v in switches.values())
                or c['sizes'] != [int(n) for n, enabled in switches.items() if enabled]):
            raise ValueError('sizes 必须与维度开关一致。')
    if (not c.get('seeds') or len(set(c['seeds'])) != len(c['seeds'])
            or any(type(s) is not int or s < 0 for s in c['seeds'])):
        raise ValueError('seeds 必须为不同的非负整数。')
    for key in ('target', 'round_eps', 'update_eps', 'paper_eta'):
        if isinstance(c.get(key), bool) or not 0 < float(c[key]) < 1:
            raise ValueError(key + ' 必须在 (0,1) 内。')
    if not math.isclose(c['round_eps'], c['paper_eta'] * c['target'], rel_tol=1e-12):
        raise ValueError('round_eps 应为 paper_eta * target。')
    if not math.isclose(c['update_eps'], c['round_eps'], rel_tol=1e-12):
        raise ValueError('解恢复与基截断采用相同的 η·tol。')
    if type(c.get('stta_oversampling')) is not int or c['stta_oversampling'] < 0:
        raise ValueError('STTA oversampling 必须为非负整数。')
    if not 0 <= float(c.get('stta_cache_mib', 64)) < float('inf'):
        raise ValueError('STTA 内存缓存必须为有限非负数。')
    if not 0 < float(c['max_seconds']) < float('inf'):
        raise ValueError('时间预算必须为有限正数。')
    if c.get('reuse_method_runs') or c.get('reuse_baseline_run'):
        raise ValueError('本次两种方法均重新测量。')
    from experiments.neumann_three_pc_20261029.solver import validate_actual_check_config
    validate_actual_check_config(c)
    return c


def worker(c, n, method, seed, out):
    import psutil
    from experiments.neumann_large_pc_20261029.tt_problem import build
    from .restarted_solver import solve_restarted
    from .paper_kr_solver import solve_paper_kr
    c = dict(c, n=n, seed=seed)
    out.mkdir(parents=True, exist_ok=False)
    c['_stta_spill_dir'] = str(out / 'stta_cache')
    begun = time.perf_counter()
    problem = build(n, c['d'], seed=c['problem_seed'], config=c)
    assembly = time.perf_counter() - begun
    with (out / 'history.jsonl').open('w', encoding='utf-8', buffering=1) as stream:
        def hook(row):
            row = clean(row)
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            print(f"{method} n={n} j={row['iteration']} cycle={row.get('cycle', 0)} "
                  f"t={row['algorithm_seconds']:.3f}s basis_rank={row.get('basis_rank')} "
                  f"projected={row.get('model_relative_residual')} "
                  f"actual_eta={row.get('backward_error')} "
                  f"verified={row.get('actual_error_evaluated', False)}", flush=True)
        solver = solve_restarted if method == 'tt_dgmres_restarted' else solve_paper_kr
        result = solver(problem, c, hook)
    result.pop('solution', None)
    result['problem'] = problem['metadata']
    memory = psutil.Process().memory_info()
    result['summary'].update(common_problem_setup_seconds=assembly,
                             worker_wall_seconds=time.perf_counter() - begun,
                             peak_process_rss_bytes=getattr(memory, 'peak_wset', None),
                             final_process_rss_bytes=memory.rss)
    write(out / 'result.json', result)


def plot_safely(out):
    from .plot import main as plot
    try:
        plot(out)
    except Exception as exc:
        with (Path(out) / 'plot_errors.log').open('a', encoding='utf-8') as stream:
            stream.write(repr(exc) + '\n')


def run(c, out):
    import platform
    import psutil
    validate(c)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'config.json', c)
    # The streaming comparator runs first; legend order remains black then blue.
    jobs = [dict(n=n, method=m, seed=s, directory=f'n{n}/{m}_seed{s}')
            for n in c['sizes'] for m in reversed(METHODS)
            for s in (c['seeds'] if m == 'paper_kr_sdgmres' else [c['seeds'][0]])]
    state = dict(config=c, jobs=jobs, completed=[], status='running', active=None,
                 machine=dict(platform=platform.platform(), python=platform.python_version(),
                              total_ram_bytes=psutil.virtual_memory().total, solver_threads=1))
    write(out / 'status.json', state)
    plot_safely(out)
    for job in jobs:
        state['active'] = job
        write(out / 'status.json', state)
        folder = out / job['directory']
        folder.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', '-m', 'experiments.neumann_two_local_20261103.run',
                   '--config', str(out / 'config.json'), '--worker', job['method'],
                   '--n', str(job['n']), '--seed', str(job['seed']), '--out', str(folder)]
        print('START ' + json.dumps(job), flush=True)
        with folder.with_suffix('.log').open('w', encoding='utf-8') as log:
            child = subprocess.Popen(command, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
            state['active_pid'] = child.pid
            write(out / 'status.json', state)
            deadline = time.monotonic() + c['max_seconds'] + 300
            refresh_at = time.monotonic() + 60
            while child.poll() is None:
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
                if time.monotonic() >= deadline and child.poll() is None:
                    child.kill()
                    child.wait()
                    break
                if time.monotonic() >= refresh_at:
                    plot_safely(out)
                    refresh_at = time.monotonic() + 60
        resultfile = folder / 'result.json'
        if resultfile.exists():
            result = json.loads(resultfile.read_text(encoding='utf-8'))
        else:
            history = []
            hfile = folder / 'history.jsonl'
            if hfile.exists():
                for line in hfile.read_text(encoding='utf-8').splitlines():
                    try:
                        history.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
            verified = next((r for r in reversed(history) if r.get('actual_error_evaluated')), None)
            result = dict(history=history, summary=dict(method=job['method'], seed=job['seed'],
                status='worker_failed', failure=f'Worker exit {child.returncode}; see job log.',
                iterations=history[-1]['iteration'] if history else 0, final_metrics=verified,
                actual_accuracy_target_met=False))
            folder.mkdir(exist_ok=True)
            write(resultfile, result)
        state['completed'].append(dict(job, exit_code=child.returncode, summary=result['summary']))
        state['active'] = None
        state.pop('active_pid', None)
        write(out / 'status.json', state)
        print('END ' + job['method'] + ' ' + result['summary']['status'], flush=True)
        plot_safely(out)
    state['status'] = 'completed'
    write(out / 'status.json', state)
    plot_safely(out)
    print('ALL_JOBS_COMPLETED', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--worker', choices=METHODS)
    parser.add_argument('--n', type=int)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    c = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    validate(c)
    if args.worker:
        worker(c, args.n, args.worker, args.seed, Path(args.out))
    else:
        run(c, Path(args.out))


if __name__ == '__main__':
    main()
