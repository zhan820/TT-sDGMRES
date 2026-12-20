"""Restart the archived full-vector overflow sDGMRES every 30 directions.

python -B overflow_restart_dense.py --check   # CPU only, 6**4 states
For Colab append code(False) to the host notebook. It returns dense_record
and prints one self-contained DENSE_RECORD line followed by DENSE_DONE.
"""
import base64
import hashlib
import inspect
import json
import sys
import zlib

_argv = sys.argv[:]
import chains_same_gpu as previous
sys.argv[:] = _argv


def run_restarted(p, cfg, tiny=False):
    """Same full-vector matvec, sketches, selector, reconstruction and timing."""
    shape = tuple(p['shape'])
    assert p['index'] == 1 and p['metadata']['family'] == 'overflow'
    assert tiny or shape == (12,) * 7
    b = tt.to_dense(p['b'].cores).contiguous()
    assert b.dtype == torch.float64
    A = p['A_operator']
    warm = warm_stencil(A, b)
    if b.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    start = _stamp()
    apply = make_matvec(A, b)
    seed = cfg['seeds'][0]
    maps = []
    for delta in (31, 59):
        m = make_bounded_sketch('otts_r8', shape, cfg['rows'], seed + delta,
                                max_workspace_bytes=64 * 1024**2)
        m.cores = tuple(c.to(b.device) for c in m.cores)
        maps.append(m)
    S, theta = [make_full_stack(sk, b.device) for sk in maps]
    timer = common._Timer()
    norm = torch.linalg.vector_norm
    g = apply(b)
    gn = float(norm(g))
    sg0 = common._as_numpy(S(g))
    sgn = float(la.norm(sg0))
    assert min(gn, sgn) > 0
    limit, restart = cfg['maxit'], cfg['restart']
    capacity = min(limit, restart)
    unit = b.numel() * b.element_size()
    if b.is_cuda and torch.cuda.mem_get_info(b.device)[0] < capacity * unit + 5 * 2**30:
        raise RuntimeError('Insufficient free memory for 30 directions and workspace')
    store = BasisStore(b, capacity, capacity)
    tr = [dict(step=0, cycle=0, correction_dim=0, seconds=0., residual=1.,
               sketch_residual=1., kind='initial')]
    times = dict(images=0., projection_ls=0., select=0., reconstruct_check=0., restart=0.)
    x = anchor = None
    selected, cycle_lengths = [], []
    svd_count = done = 0
    status = 'iteration_limit'
    for cycle in range(1, (limit + restart - 1) // restart + 1):
        t = _stamp()
        store.items.clear()
        orth = SketchSelectOrthogonalizer(common, SelectorMap(theta), budget=4)
        sg = sg0 if cycle == 1 else common._as_numpy(S(g))
        # initialize scales the full vector in place, after Sg has been saved.
        store.append(orth.initialize(Vector(g), timer))
        del g
        if cycle == 1:
            theta0 = orth.cache.columns[0] * orth.metadata['initial_sketch_norm']
            setup = _stamp() - start
        else:
            times['restart'] += _stamp() - t
        cols = []
        mc = min(restart, limit - done)
        for j in range(1, mc + 1):
            k = done + j
            t = _stamp()
            av = apply(store.items[-1].data)
            cols.append(common._as_numpy(S(apply(av))))
            times['images'] += _stamp() - t
            t = _stamp()
            W = np.column_stack(cols)
            y = la.lstsq(W, sg, cond=None, check_finite=False, lapack_driver='gelsd')[0]
            sk = float(la.norm(W @ y - sg) / sgn)
            times['projection_ls'] += _stamp() - t
            if j == mc or k % cfg['period'] == 0 or sk <= cfg['tol'] or _stamp()-start >= cfg['seconds']:
                t = _stamp()
                x = store.reconstruct(y)
                if anchor is not None:
                    x.add_(anchor)
                g = apply(b - apply(x))
                rel = float(norm(g)) / gn
                if not math.isfinite(rel + sk):
                    raise ArithmeticError('Nonfinite residual')
                elapsed = _stamp() - start
                times['reconstruct_check'] += _stamp() - t
                tr.append(dict(step=k, cycle=cycle, correction_dim=j, seconds=elapsed,
                               residual=rel, sketch_residual=sk,
                               kind='restart' if j == mc else 'check'))
                print('SD_CHECK', k, round(elapsed, 4), rel, sk, 'cycle', cycle, flush=True)
                if tiny:
                    # The physical iterate must reproduce the current small problem.
                    rho = float(norm(A @ (b - A @ x)) / norm(A @ b))
                    actual = float(la.norm(common._as_numpy(S(g))) / sgn)
                    assert abs(rho - rel) < 5e-12 and abs(actual - sk) < 1e-9
                if max(rel, sk) <= cfg['tol']:
                    status = 'converged'
                    break
                if elapsed >= cfg['seconds']:
                    status = 'time_limit'
                    break
                if j < mc:
                    del g
            if j == mc:
                break
            t = _stamp()
            v, wn = orth(Vector(av), store.items, store, 0., 'pure_rr', timer)
            if v is None:
                raise ArithmeticError(('Auxiliary sketch breakdown', cycle, j, wn))
            store.append(v)
            del av, v
            times['select'] += _stamp() - t
        done += j
        assert store.off == 0 and len(store.items) == j and tr[-1]['step'] == done
        selected.extend(step['selected_indices'] for step in orth.steps)
        svd_count += orth.cache.svd_solves
        cycle_lengths.append(j)
        del av
        if done == limit or status != 'iteration_limit':
            break
        anchor = x  # reuse g = A(b-Ax) from this cycle's terminal check
    online = _stamp() - start
    tr[-1].update(kind='solver_check', seconds=online)
    peak = torch.cuda.max_memory_allocated() if b.is_cuda else 0
    meta = orth.metadata
    del store, orth, g, anchor
    t = _stamp()
    errors = []
    ab = p['action'](p['b'])
    for skmap, arr in zip(maps, (sg0, theta0)):
        ref = common._as_numpy(skmap.apply(ab))
        errors.append(float(la.norm(arr-ref) / la.norm(ref)))
    dense = float(norm(A @ (b - A @ x)) / norm(A @ b))
    verification = _stamp() - t
    assert max(errors) < 1e-11 and abs(dense - rel) < 5e-12
    assert status != 'converged' or max(dense, sk) <= cfg['tol']
    rows = max(cycle_lengths)
    return dict(method='sdgmres', steps=done, correction_directions=done, seed=seed,
        status=status, online=online, extra=0., wall=online, verification_seconds=verification,
        residual=rel, dense_check=dense, rel_error=None, peak_allocated_bytes=peak,
        peak_basis_bytes=rows*unit, peak_rank=0, trace=tr, setup_seconds=setup,
        timings=times, stencil=warm, cycles=cycle, cycle_lengths=cycle_lengths,
        sketch=dict(method='otts_r8', seeds=[seed+31, seed+59], rows=cfg['rows'], block_rank=8,
                    cached_bytes=S.storage_bytes+theta.storage_bytes, verification=errors),
        selection=dict(q=4, algorithm=meta['method'], rule=meta['coefficient_rule'],
                       normalization=meta['normalization'], svd_solves=svd_count,
                       indices=selected, index_scope='cycle_local_zero_based'),
        restart=restart, tt_rounds=0, acceptance_checks=len(tr)-1, sketch_residual=sk,
        memory=dict(gpu_basis_rows=rows if b.is_cuda else 0, host_basis_rows=0,
                    gpu_basis_bytes=rows*unit if b.is_cuda else 0, host_basis_bytes=0,
                    cpu_capacity_bytes=0, file_backed_bytes=0, host_mode='unused',
                    loaded_rows=0, transfer_and_staging_seconds=0., capacity=capacity,
                    vector_bytes=unit), device=str(b.device))


def worker(gpu):
    from full_sdgmres import run_restarted
    cfg = json.loads((root / 'config.json').read_text())
    dev = cfg['device']
    tiny = dev == 'cpu'
    assert tiny or (gpu == torch.cuda.get_device_name() and 'L4' in gpu)
    warm = build('overflow', 4, 3, dev)
    precheck(warm)
    run_restarted(warm, dict(cfg, maxit=5), tiny=True)
    del warm
    p = build('overflow', cfg['n'], cfg['d'], dev)
    audit = precheck(p)
    if not tiny:
        assert p['metadata']['operator_hash'] == '2d6a0255cddcf327017383591ff484bac3bacdf420052744a284c559f87b3ead'
        assert p['metadata']['rhs_hash'] == '18533c5ceb11c371ce74c89487ebc67c9641cfc81940be5f87924b4a24a5ad0f'
    gc.collect()
    if not tiny:
        torch.cuda.empty_cache()
    print('DENSE_START', gpu, cfg['N'], 'restart', cfg['restart'], flush=True)
    r = run_restarted(p, cfg, tiny)
    if tiny:
        assert r['cycle_lengths'] == [30, 30, 7]
        ref = run_full(p, dict(cfg, maxit=30), tiny=True)
        for before, after in zip(ref['trace'], r['trace']):
            assert before['step'] == after['step']
            assert abs(before['residual'] - after['residual']) < 5e-11
        assert ref['selection']['indices'] == r['selection']['indices'][:29]
        print('DENSE_CPU_RESTART_CHECK', r['cycle_lengths'], flush=True)
    r.update(case='overflow', strategy='sdgmres30', problem=p['metadata'], config=cfg,
             precheck=audit, maxit=cfg['maxit'], seconds_limit=cfg['seconds'],
             env=dict(gpu=gpu, torch=str(torch.__version__), cuda=torch.version.cuda,
                      dtype=str(p['b'].dtype), threads=torch.get_num_threads()))
    raw = json.dumps(r, separators=(',', ':'), allow_nan=False).encode()
    print('DENSE_RECORD', 'overflow', 'sdgmres30', hashlib.sha256(raw).hexdigest(),
          base64.b64encode(zlib.compress(raw, 9)).decode(), flush=True)


def build(small):
    device = 'cpu' if small else 'cuda'
    files = previous.full_payload(device)['files']
    files['full_sdgmres.py'] += '\n@torch.inference_mode()\n' + inspect.getsource(run_restarted)
    files['chain_runner.py'] = (files['chain_runner.py'].split('def tensor(p,cfg):')[0]
        + inspect.getsource(worker) + "\nif __name__ == '__main__':\n    torch.inference_mode()(worker)(sys.argv[1])\n")
    for name, src in files.items():
        compile(src, name, 'exec')
    n, d = (6, 4) if small else (12, 7)
    cfg = dict(device=device, n=n, d=d, N=n**d, seeds=[20261114], problem_seed=20261121,
               maxit=67 if small else 300, seconds=1000., rows=480, tol=1e-8, period=10,
               initial_guess='zero', restart=30, q=4)
    return dict(files=files, config=cfg)


def run_dense(blob, sha):
    import base64, hashlib, json, os, subprocess, sys, tempfile, zlib
    from pathlib import Path
    raw = zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(raw).hexdigest() == sha
    obj = json.loads(raw)
    cfg = obj['config']
    small = cfg['device'] == 'cpu'
    gpu = 'CPU check'
    if not small:
        info = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total',
                                        '--format=csv,noheader'], text=True).strip()
        gpu = info.split(',')[0].strip()
        print('DENSE_DEVICE', info, flush=True)
        assert '\n' not in info and 'L4' in gpu and cfg['N'] == 12**7 and cfg['maxit'] == 300
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_THREADING_LAYER='SEQUENTIAL', PYTHONUTF8='1',
               PYTORCH_ALLOC_CONF='expandable_segments:True')
    if small:
        env['CUDA_VISIBLE_DEVICES'] = ''
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, src in obj['files'].items():
            path = folder / name
            assert folder.resolve() in path.resolve().parents
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(src, encoding='utf8')
        (folder/'config.json').write_text(json.dumps(cfg), encoding='utf8')
        cmd = [sys.executable, '-B', '-u', 'chain_runner.py', gpu]
        r = None
        with subprocess.Popen(cmd, cwd=tmp, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding='utf8') as proc:
            for line in proc.stdout:
                if line.startswith('DENSE_RECORD '):
                    _, case, strategy, digest, buf = line.split()
                    raw = zlib.decompress(base64.b64decode(buf))
                    assert r is None and (case, strategy) == ('overflow', 'sdgmres30')
                    assert hashlib.sha256(raw).hexdigest() == digest
                    r = json.loads(raw)
                    if small:
                        continue
                print(line, end='', flush=True)
            assert proc.wait() == 0 and r
    assert r['env']['gpu'] == gpu and r['config'] == cfg
    assert r['steps'] == sum(r['cycle_lengths']) <= cfg['maxit']
    assert all(k == 30 for k in r['cycle_lengths'][:-1]) and 1 <= r['cycle_lengths'][-1] <= 30
    assert r['status'] in ('converged', 'iteration_limit', 'time_limit')
    assert abs(r['dense_check'] - r['residual']) < 5e-12 and r['tt_rounds'] == 0
    assert r['trace'][-1]['step'] == r['steps'] and r['memory']['host_basis_rows'] == 0
    print('DENSE_DONE', gpu, r['status'], r['steps'], 'cycles', r['cycles'],
          'seconds', r['online'], 'residual', r['residual'], 'dense', r['dense_check'], flush=True)
    return r


def code(small):
    raw = json.dumps(build(small), ensure_ascii=False, separators=(',', ':')).encode()
    blob = base64.b64encode(zlib.compress(raw, 9)).decode()
    return inspect.getsource(run_dense) + '\ndense_record=run_dense(' + repr(blob) + ',' + repr(hashlib.sha256(raw).hexdigest()) + ')\n'


if __name__ == '__main__':
    if sys.argv[1:] != ['--check']:
        raise SystemExit('Use --check for the CPU check or code(False) for Colab.')
    exec(code(True), {})
