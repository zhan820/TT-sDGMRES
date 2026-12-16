"""Shared four-problem TT-sDGMRES worker. Build with chain_rows.payload(small).

The module has no accelerator-side imports until tensor() is called. This lets
the notebook builder package exactly the same rounders and selection code as
the single-purpose chain studies. No global dense vector enters the solve.
"""
import math
from pathlib import Path


def add_solver_files(files, small):
    """Augment a fresh chain_rows payload in place, retaining its wide QR."""
    import inspect
    from chain_recent import RecentTTOrthogonalizer
    from chain_twosided import candidate_indices, CACHE
    import chain_rounding_comparison as legacy

    def edit(key, old, new):
        if files[key].count(old) != 1:
            raise ValueError(f'Unexpected {key} source at {old[:60]!r}')
        files[key] = files[key].replace(old, new)

    old = legacy.payload(small)['files']
    files['original_krp.py'] = old['original_krp.py']
    files['chain_rounders.py'] = old['chain_rounders.py']
    # Only override a rejected user limit, not a natural-rank or arithmetic
    # failure. The existing code below this loop keeps the entire prefix q.
    edit('original_krp.py', '                if q.shape[1] >= cap:', '''                if q.shape[1] == cap == self.max_rank:
                    if self.stats.get("last_forced_call") != self.stats["calls"]:
                        self.stats["last_forced_call"] = self.stats["calls"]
                        self.stats["forced_calls"] += 1
                    self.stats["forced_splits"] += 1
                    estimates.append(estimate)
                    break
                if q.shape[1] >= cap:''')
    edit('original_krp.py', 'No silent deterministic-rounding fallback or rank-cap acceptance occurs.',
         'A rejected user rank cap is retained and logged. There is no SVD fallback.')
    edit('chain_rounders.py', 'self.core.ttn_combine(vectors, coeffs, eps=float(eps), strategy="qr")',
         '_qr_sum(self, vectors, coeffs, float(eps))')
    files['chain_rounders.py'] += '\n' + inspect.getsource(_qr_sum)
    mod, = (k for k in files if k.endswith('/orthogonalization.py'))
    if 'len(self.columns)>=column.size' not in files[mod]:
        raise ValueError('Use chain_rows.payload(small) for wide auxiliary QR')
    # Apply exactly the two-sided selection patch to the wide QR variant.
    edit(mod, 'class SketchSelectOrthogonalizer:',
         inspect.getsource(candidate_indices) + CACHE + 'class SketchSelectOrthogonalizer:')
    edit(mod, 'def __init__(self, common, sketch, budget=2):',
         'def __init__(self, common, sketch, budget=2, p=0, sample_seed=None):')
    edit(mod, 'self.cache = IncrementalSketchQR()', 'self.cache = SampledSketchQR(p,sample_seed)')
    edit(mod, '            selected = coeff[ids].copy()', '''            selected = coeff[ids].copy()
            candidates = self.cache.draws[-1]
            if candidates is not None:
                ids = np.asarray(candidates, dtype=int)[ids]''')
    files['suite_recent.py'] = ('import math\nimport numpy as np\nfrom engine import core,stable_norm\n'
                                + inspect.getsource(RecentTTOrthogonalizer))
    files['suite_solver.py'] = Path(__file__).read_text(encoding='utf8')
    for name in (mod, 'suite_recent.py', 'original_krp.py', 'chain_rounders.py', 'suite_solver.py'):
        compile(files[name], name, 'exec')
    return files


def _qr_sum(rr, vectors, coeffs, eps):
    """Original exact QR accumulation and right SVD, with a per-bond cap."""
    import torch
    core = rr.core
    x = core.ttn_combine(vectors, coeffs, eps=None, strategy='qr')
    cores = core._ttn_left_qr(core._ttn_copy_cores64(x))
    total = core._stable_norm(cores[-1])
    if not math.isfinite(total):
        raise FloatingPointError('Nonfinite QR norm')
    if total == 0 or len(cores) < 2:
        return x if total else core._ttn_zero(x.shape, device=x.device)
    threshold = eps * total / math.sqrt(len(cores) - 1)
    forced = 0
    for i in reversed(range(1, len(cores))):
        left, n, right = cores[i].shape
        u, s, vh = torch.linalg.svd(cores[i].reshape(left, -1), full_matrices=False)
        r = core._ttn_tail_rank(s, threshold)
        if rr.max_rank is not None and r > rr.max_rank:
            forced += 1
            r = rr.max_rank
        cores[i] = vh[:r].reshape(r, n, right).clone()
        cores[i-1] = torch.tensordot(cores[i-1], u[:, :r] * s[:r], dims=([2], [0]))
    rr.stats['forced_calls'] += int(forced > 0)
    rr.stats['forced_splits'] += forced
    return core.TTN(cores)


def settings(strategy):
    """Named arms are changes to the same 480/480, q=4 predictive baseline."""
    r = dict(rounding='predictive', main_rows=480, aux_rows=480, candidate_size=0,
             projection=None, recent=False)
    if strategy == 'q4':
        pass
    elif strategy in ('det', 'orig', 'hist', 'l2'):
        r.update(recent=True, aux_rows=0,
                 rounding={'det':'qr_svd', 'orig':'krp'}.get(strategy, 'predictive'))
    elif strategy in ('two8', 'two16', 'two32'):
        r.update(candidate_size=int(strategy[3:]))
    elif strategy in ('aux100', 'both100'):
        r.update(aux_rows=100, main_rows=100 if strategy=='both100' else 480)
    elif strategy[0] in ('p', 'x') and strategy[1:].isdigit():
        r.update(projection=strategy)
    else:
        raise ValueError('Unknown TT strategy ' + strategy)
    return r


def _power(p, x, exponent):
    if exponent == 0:
        return x
    if exponent > 1 and 'power' in p:
        return p['power'](x, exponent)
    for _ in range(exponent):
        x = p['action'](x)
    return x


def tensor(p, cfg, build_projection=None):
    import torch
    with torch.inference_mode():
        return _solve(p, cfg, build_projection)


def _solve(original, cfg, build_projection):
    import numpy as np
    import scipy.linalg as la
    import torch
    from engine import (core, common, _stamp, stable_norm, make_bounded_sketch, trim_map,
                        apply_operator_chain, SketchSelectOrthogonalizer)
    from chain_rounders import make_factory
    from suite_recent import RecentTTOrthogonalizer
    from product_space import lift
    from suite_models import power_mpo, _digest
    strategy = cfg['strategy']
    arm = settings('two16' if strategy=='krp16' else strategy)
    seed = cfg.get('seed', cfg.get('seeds', [20261114])[0])
    cap = int(cfg['rank_cap'])
    period = int(cfg.get('period', 10))
    limit = int(cfg['maxit'])
    seconds = float(cfg['seconds'])
    tol = float(cfg['tol'])
    eps = float(cfg['round_eps'])
    solution_eps = float(cfg.get('solution_eps', eps))
    a = int(original['index'])
    if min(period, limit, cap) < 1 or a < 0 or cfg.get('restart') is not None:
        raise ValueError('Expected positive budgets, index >= 0 and no restart')
    use_gpu = original['b'].device.type == 'cuda'
    if use_gpu:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    start = _stamp()
    offline = 0.
    def elapsed():
        return _stamp() - start - offline

    p = original
    U = None
    proj = dict(width=p['shape'][0], reduced_dims=list(p['shape']),
                reduced_N=math.prod(p['shape']), projection_bytes=0, setup_s=0.,
                lift_s=0., rhs_error=0., orth_error=0.)
    if arm['projection']:
        ts = _stamp()
        U, p, proj = build_projection(original, arm['projection'])
        if int(p.get('index', a)) != a:
            raise ValueError('Projection changed the index')
        original_gn = stable_norm(_power(original, original['b'], a))
        proj.update(setup_s=_stamp()-ts, lift_s=0.)
    timer = common._Timer()
    # Each problem is a Kronecker sum or its gated Jordan analogue.
    # The exact (a+2)-bond MPO for the image avoids the 2**(a+1)
    # intermediate environment of the repeated, uncompressed MPO.
    image = p.get('powers', {}).get(a + 1)
    if image is None:
        image = power_mpo(p['local'], a+1, p.get('gate'))
    factory = make_factory(arm['rounding'], core, common.KRPRounder)
    local, final = factory(seed, cap), factory(seed + 1000003, cap)
    for rr in (local, final):
        rr.stats.update(forced_splits=0, forced_calls=0, at_limit_calls=0)

    def sketch(rows, offset):
        m = make_bounded_sketch('ttstack_r1' if strategy=='krp16' else 'otts_r8', p['shape'], 480, seed + offset,
                                max_workspace_bytes=64 * 1024**2)
        assert m.rows==rows==480
        m.cores = tuple(t.to(p['b'].device) for t in m.cores)
        m.metadata['device'] = str(p['b'].device)
        return m
    S = sketch(arm['main_rows'], 31)
    if arm['recent']:
        orth = RecentTTOrthogonalizer()
    else:
        theta = sketch(arm['aux_rows'], 59)
        orth = SketchSelectOrthogonalizer(common, theta, budget=4, p=arm['candidate_size'],
                                          sample_seed=cfg.get('sample_seed', 20261214))
    g = _power(p, p['b'], a)
    gn = stable_norm(g)
    if U is None:
        original_gn = gn
    tm = _stamp()
    sg = common._as_numpy(S.apply(g))
    sgn = float(la.norm(sg))
    if len(sg) != arm['main_rows'] or min(gn, original_gn, sgn) <= 0:
        raise ValueError('Degenerate transformed right-hand side or sketch')
    map_s = _stamp() - tm
    basis = [g.scaled(1. / gn) if arm['recent'] else orth.initialize(g, timer)]
    setup_s = elapsed()
    basis_bytes = basis[0].storage * 8
    peak_basis_rank = max(basis[0].ranks)
    peak_solution_rank = 0
    columns = []
    replay=[]
    saved=None
    def snapshot():
        return (final.generator.get_state() if final.generator is not None else None,
                dict(final.previous))
    trace = [dict(step=0, seconds=0., residual=1., sketch_residual=1., reduced_residual=1.,
                  kind='initial', rank=0, basis_bytes=0, solution_rank=0)]
    ls_s = check_s = reconstruction_s = 0.
    status = 'iteration_limit'
    last_full = None

    def true_residual(problem, xx, denominator):
        residual = core.ttn_axpy(problem['b'], problem['action'](xx), -1., eps=None)
        return stable_norm(_power(problem, residual, a)) / denominator

    def checkpoint(k, kind):
        nonlocal last_full, offline, check_s, reconstruction_s, peak_solution_rank
        ti = _stamp()
        x = final.sum_round(basis[:k], y.tolist(), solution_eps)
        peak_solution_rank = max(peak_solution_rank, max(x.ranks))
        reconstruction_s += _stamp() - ti
        if U is not None:
            ti = _stamp()
            last_full = lift(U, x)
            proj['lift_s'] += _stamp() - ti
        else:
            last_full = x
        ti = _stamp()
        actual = true_residual(original, last_full, original_gn)
        check_s += _stamp() - ti
        reduced = actual
        if U is not None:
            ti = _stamp()
            reduced = true_residual(p, x, gn)
            offline += _stamp() - ti
        if not math.isfinite(actual) or not math.isfinite(reduced):
            raise FloatingPointError('Nonfinite transformed residual')
        trace.append(dict(step=k, seconds=elapsed(), residual=actual, reduced_residual=reduced,
                          sketch_residual=sk, kind=kind, rank=peak_basis_rank,
                          last_basis_rank=max(basis[k-1].ranks), basis_bytes=basis_bytes,
                          solution_rank=max(x.ranks), n_checks=len(trace),
                          forced_calls=local.stats['forced_calls'],
                          forced_splits=local.stats['forced_splits'],
                          final_forced_calls=final.stats['forced_calls'],
                          final_forced_splits=final.stats['forced_splits'],
                          main_map_s=map_s, aux_map_s=timer.times['selection_sketch'],
                          selector_s=timer.times['selection_small'], main_ls_s=ls_s,
                          check_s=check_s, reconstruction_s=reconstruction_s,
                          ls_rank=int(ls_rank), sv_ratio=float(svs[-1]/svs[0]) if svs[0] else 0.))
        return actual

    for j in range(limit):
        k = j + 1
        tm = _stamp()
        projected = apply_operator_chain(S, image, basis[j], 1)
        column = common._as_numpy(projected[:arm['main_rows']])
        if column.shape != sg.shape or not np.all(np.isfinite(column)):
            raise FloatingPointError('Invalid transformed sketch column')
        columns.append(column)
        map_s += _stamp() - tm
        tm = _stamp()
        W = np.column_stack(columns)
        y, _, ls_rank, svs = la.lstsq(W, sg, cond=None, check_finite=False, lapack_driver='gelsd')
        sk = float(la.norm(W @ y - sg) / sgn)
        ls_s += _stamp() - tm
        if k % period == 0 or sk <= tol or k == limit or elapsed() >= seconds:
            actual = checkpoint(k, 'solver_check')
            saved=None
            if max(sk, actual) <= tol:
                status = 'converged'
                break
        else:
            if saved is None:
                saved=snapshot()
            replay.append((k,elapsed(),sk,y.copy(),saved))
        if elapsed() >= seconds:
            status = 'time_limit'
            break
        if k == limit:
            break
        av = p['action'](basis[j])
        if strategy == 'l2':
            vi, _ = common._next_basis(av, basis, local, eps, 2, timer)
            orth.steps.append(dict(selected_indices=list(range(max(0, k-2), k))))
        else:
            vi, _ = orth(av, basis, local, eps, 'pure_rr', timer)
        del av
        if vi is None:
            status = 'basis_breakdown'
            break
        if elapsed() >= seconds:
            status = 'time_limit'
            break
        basis.append(vi)
        basis_bytes += vi.storage * 8
        peak_basis_rank = max(peak_basis_rank, max(vi.ranks))
    if trace[-1]['step'] < len(columns):
        # A breakdown during extension leaves a valid preceding LS candidate.
        # Preserve that candidate, charging its reconstruction and full check.
        actual = checkpoint(len(columns), 'terminal_candidate')
        if max(sk, actual) <= tol:
            status = 'converged'
    online = elapsed()
    wall = _stamp() - start
    peak = torch.cuda.max_memory_allocated() if use_gpu else 0
    trace[-1]['seconds'] = online
    residual = trace[-1]['residual']
    stats = dict(setup_seconds=setup_s, local_round_stats=dict(local.stats),
                 final_round_stats=dict(final.stats), tt_rounds=local.stats['calls'] + final.stats['calls'],
                 selected_indices=[s['selected_indices'] for s in orth.steps],
                 candidate_indices=[] if arm['recent'] else orth.cache.draws,
                 projection_seconds=proj['setup_s'] + proj['lift_s'],
                 main_map_s=map_s, aux_map_s=timer.times['selection_sketch'],
                 selector_s=timer.times['selection_small'], main_ls_s=ls_s,
                 check_s=check_s, reconstruction_s=reconstruction_s, n_checks=len(trace)-1,
                 attempted_iterations=len(columns), online_seconds=online, offline_audit_seconds=offline,
                 total_wall_seconds=wall, failure=None, global_dense_allocations=False)
    extra_trace=[]
    audit_clock=_stamp()
    known={t['step'] for t in trace}
    for it,ts,estimate,coeffs,(state,previous) in replay:
        if it in known:
            continue
        rr=factory(seed+1000003,cap)
        rr.stats.update(forced_splits=0,forced_calls=0,at_limit_calls=0)
        rr.previous=dict(previous)
        if state is not None:
            rr.generator=torch.Generator(device=original['b'].device)
            rr.generator.set_state(state)
        z=rr.sum_round(basis[:it],coeffs.tolist(),solution_eps)
        val=true_residual(original,z,original_gn)
        extra_trace.append(dict(step=it,seconds=ts,sketch_residual=estimate,
                                residual=val,kind='offline',solution_rank=max(z.ranks)))
    audit_s=_stamp()-audit_clock
    return dict(method='tt_sdgmres', strategy=strategy,extra_trace=extra_trace,audit_s=audit_s, map_hashes=[_digest(m.cores) for m in (S,theta)], status=status, steps=trace[-1]['step'],
                online=online, extra=offline, wall=wall, residual=residual, _solution=last_full,
                trace=trace, peak_basis_bytes=basis_bytes,
                peak_rank=max(peak_basis_rank, peak_solution_rank), peak_allocated_bytes=peak,
                seed=seed, stats=stats, sketch_residual=sk,
                projection=proj, basis_ranks=[list(v.ranks) for v in basis[:len(columns)]],
                main_rows=arm['main_rows'], aux_rows=arm['aux_rows'], candidate_size=arm['candidate_size'],
                rounding=arm['rounding'], rank_cap=cap, n_checks=len(trace)-1, check_s=check_s,
                forced_calls=local.stats['forced_calls'], final_forced_calls=final.stats['forced_calls'],
                main_map_s=map_s, aux_map_s=timer.times['selection_sketch'],
                selector_s=timer.times['selection_small'], main_ls_s=ls_s)
