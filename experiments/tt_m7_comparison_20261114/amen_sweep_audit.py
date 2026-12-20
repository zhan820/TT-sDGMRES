"""Replay the d=16 AMEn sweeps, keeping the original first-hit series intact."""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter as now

HERE = Path(__file__).resolve().parent


def launch(formal):
    import amen_scale_pc as pc
    root = pc.base.DEST
    files, _ = pc.scaled('neumann', False)
    cfg = json.loads((root/'gap/matched/neumann_n20_d16_amen_20261114.json').read_text())['config']
    sha = hashlib.sha256()
    for name in sorted(files):
        sha.update(files[name].encode())
    for name in ('amen_scale.py', 'amen_scale_worker.py', 'amen20_worker.py', 'amen20_reference.py'):
        sha.update((HERE/name).read_bytes())
    assert sha.hexdigest() == cfg['source_sha256'], 'Changed solver bundle'
    # Let TorchTT execute its own final sweep. Count each visited core in both directions.
    code = files['scale_amen_impl.py']
    stop = '        if eta <= tol:\n            raise _StopAMEn("converged")'
    guard = '        left, _, right = x_cores[k].shape'
    assert code.count(stop) == code.count(guard) == 1
    files['scale_amen_impl.py'] = code.replace(stop, '').replace(
        guard, '        job["visits"].append((sweep+1, phase, k))\n' + guard)
    out = root/'sweep_audit'
    if not formal:
        out = out/'check'
    out.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', PYTHONIOENCODING='utf8')
    with tempfile.TemporaryDirectory(prefix='amen_sweeps_') as folder:
        for key, source in files.items():
            target = (Path(folder)/key).resolve()
            assert Path(folder).resolve() in target.parents
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(source.encode())
        Path(folder, 'job.json').write_text(json.dumps(cfg))
        subprocess.run([sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--worker',
                        str(out)] + (['--formal'] if formal else []), check=True, env=env, cwd=folder)


def worker(dest, formal):
    sys.path.insert(0, str(Path.cwd()))
    from amen_scale_worker import core, torch, stable_norm, reference, problem, project, run_amen, store
    cfg = json.loads(Path('job.json').read_text())
    core.configure_tt('cpu')
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.set_grad_enabled(False)
    assert cfg['device'] == 'cpu' and cfg['case'] == 'neumann'
    n, d = (20, 16) if formal else (4, 3)
    p, pi, one, ref = problem('neumann', 4, 3)
    run_amen(p, pi, core.ttn_round(project(p['b'], one, pi), 1.e-14),
             dict(cfg, n=4, d=3, visits=[], seed=137, nswp=1), lambda x: {'eta': 1.})
    p, pi, one, ref = problem('neumann', n, d)
    ref, check = reference('neumann', p, pi, one, ref, not formal)
    norm = stable_norm(ref)
    expected = [('backward', k) for k in range(d-1, 0, -1)] + [('forward', k) for k in range(d)]
    rows = []
    for seed in cfg['seeds'] if formal else cfg['seeds'][:1]:
        visits, observations = [], []
        def monitor(x):
            start = now()
            shifted = core.ttn_axpy(ref, one, float(core.ttn_inner(pi, x)), eps=None)
            err = stable_norm(core.ttn_axpy(x, shifted, -1., eps=None)) / norm
            # The callback's scaled tensors own their cores. Project them offline.
            observations.append((x, now()-start))
            return {'eta': err}
        gc.collect()
        start = now()
        rhs = core.ttn_round(project(p['b'], one, pi), 1.e-14)
        prep = now()-start
        result = run_amen(p, pi, rhs, dict(cfg, n=n, d=d, visits=visits, seed=seed), monitor)
        result.pop('_solution')
        assert result['status'] == 'native_stop', result['status']
        assert len(observations) == len(result['trace']) == result['steps']+1
        assert visits == [(i, phase, k) for i in range(1, result['steps']+1) for phase, k in expected]
        elapsed_check = previous = 0.
        for t, (x, overhead) in zip(result['trace'], observations):
            elapsed_check += overhead
            elapsed = prep + t['seconds'] - elapsed_check
            start = now()
            y = project(x, one, pi)
            projection = now()-start
            err = stable_norm(core.ttn_axpy(y, ref, -1., eps=None)) / norm
            assert abs(err-t['eta']) <= max(5e-11, err*1.e-10)
            step = t['step']
            row = dict(seed=seed, sweep=step, backward=d-1 if step else 0, forward=d if step else 0,
                       rank=t['rank'], solution_rel=err, sweep_s=elapsed-previous if step else 0.,
                       net_s=elapsed+projection, projection_s=projection, check_s=elapsed_check,
                       monitored_s=prep+t['seconds']+projection, native_last=t.get('native_last',False))
            rows.append(row)
            previous = elapsed
            print(seed, step, f"{err:.4e}", f"{row['net_s']:.4f}s", t['rank'], flush=True)
        first = next(t['step'] for t in result['trace'] if t['eta'] <= cfg['tol'])
        result.update(first_hit=first, n=n, d=d, case='neumann', visits=visits, ref_checks=check,
                      tol=cfg['tol'], source_bundle=cfg['source_sha256'], setup_rhs_s=prep,
                      cpu=cfg['hardware'], threads=torch.get_num_threads(), precision='FP64',
                      measured=[r for r in rows if r['seed']==seed])
        store(dest/f'neumann_n{n}_d{d}_amen_{seed}.json',result)
    tmp = dest/'sweeps.part'
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest/'sweeps.csv')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    cli.add_argument('--formal', action='store_true')
    args = cli.parse_args()
    if args.worker:
        worker(args.worker, args.formal)
    else:
        launch(args.formal)
