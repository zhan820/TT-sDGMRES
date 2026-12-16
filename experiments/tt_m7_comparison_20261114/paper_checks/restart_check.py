"""Small restart identity checks. See restart_check.md for the fixed test plan."""
import hashlib
import platform
from pathlib import Path

import final_projection as fp
from final_projection import np, norm, full, tt, tr, add, qr_plus

DEST = fp.DEST.parent / 'restart_check'
M, CYCLES, BLOCKS, R = 4, 5, (16, 60), 8
SEEDS = range(20261217, 20261222)
EPS = (1e-5, 1e-2)


def btts(stream, count):
    rng = np.random.default_rng(stream)
    blocks = []
    for _ in range(count):
        B = np.ones((1, 1))
        for _ in range(fp.d):
            D = fp.n * B.shape[0]
            r = min(D, R)
            Q = qr_plus(rng.standard_normal((D, r)))
            B = np.sqrt(D/r) * Q.T @ np.kron(fp.I, B)
        blocks.append(B)
    return np.vstack(blocks) / np.sqrt(count)


def trajectory(problem, seed, eps, count, m7_rows):
    A, b, ref, Z, L, _, _ = problem
    Aa = np.linalg.matrix_power(A, 3)
    G = Aa @ A
    norm0 = norm(Aa @ b)
    X = tt(np.zeros_like(b))
    for cycle, stream in enumerate(np.random.SeedSequence(seed).spawn(CYCLES), 1):
        S = btts(stream, count)
        x = full(X)
        g = Aa @ (b - A @ x)
        den = norm(g)
        if den < 1e-12 * norm0:
            raise ArithmeticError("Current residual is too small for the relative diagnostics")
        errors = []

        def rounded(T):
            U = tr(T, eps)
            err = norm(full(T) - full(U)) / norm(full(T))
            if err > eps + 1e-12:
                raise ArithmeticError("TT truncation tolerance exceeded")
            errors.append(err)
            return U

        basis = [tt(g/den)]
        cols = []
        for i in range(M):
            Av = A @ full(basis[i])
            cols.append(S @ (Aa @ Av))
            if i == M-1:
                break
            w = rounded(tt(Av))
            for v in basis[-2:]:
                w = rounded(add(w, v, -float(full(w) @ full(v))))
            h = norm(full(w))
            if h < 1e-12:
                raise ArithmeticError("Premature Arnoldi breakdown")
            w[0] /= h
            basis.append(w)
        V = np.column_stack([full(v) for v in basis])
        W = np.column_stack(cols)
        y, _, rank, _ = np.linalg.lstsq(W, S @ g, rcond=None)
        ideal = x + V @ y
        X = rounded(tt(ideal))
        new = full(X)
        true = Aa @ (b - A @ new)
        tail = G @ (new - ideal)
        B = G @ V
        # Only for validation. The solver never uses a projected reference direction.
        space = np.column_stack([B, g/den])
        if rank != M or np.linalg.matrix_rank(space) != M+1:
            raise ArithmeticError("Unexpected image or sketch rank")
        Q = np.linalg.qr(space, mode='reduced')[0]
        Qb = Q[:, :-1]
        alpha = norm(Qb.T @ g)/den
        tau = norm(g - Qb @ (Qb.T @ g))/den
        delta = np.max(abs(np.linalg.svd(S @ Q, compute_uv=False)**2 - 1))
        identity = norm(true - (g-B @ y) + tail) / norm0
        if identity > 1e-12 or abs(alpha*alpha + tau*tau-1) > 1e-12:
            raise ArithmeticError("Reference computation failed")
        # Offline reference diagnostics only. X always starts the next cycle unchanged.
        z = Z @ np.linalg.solve(L.T @ Z, L.T @ new)
        error = norm(new-z-ref) / norm(ref)
        if cycle == CYCLES:
            result = fp.m7_check('jordan', problem, Aa, X, eps, seed, cycle*M)
            m7_rows.append(dict(blocks=count, rows=count*R, cycle=cycle, **result))
            np.testing.assert_allclose(Aa @ (b-A @ (new-z)), true, rtol=0, atol=2e-13)
        yield dict(blocks=count, rows=count*R, eps=eps, seed=seed, cycle=cycle, stream_index=stream.spawn_key[0],
                   delta=delta, alpha=alpha, tau_ratio=tau, start_abs=den, end_abs=norm(true),
                   true_ratio=norm(true)/den, true_rel=norm(true)/norm0,
                   recon_abs=norm(tail), recon_ratio=norm(tail)/den,
                   max_basis_round=max(errors[:-1]), solution_round=errors[-1],
                   raw_error_rel=norm(new-ref)/norm(ref), projected_error_rel=error,
                   null_rel=norm(z)/norm(ref), identity_defect=identity)


def audit(rows, problem):
    A, b, ref, _, _, _, _ = problem
    den = norm(np.linalg.matrix_power(A, 3) @ b)
    alpha = min(r['alpha'] for r in rows)
    delta = max(r['delta'] for r in rows)
    if not 0 <= delta < alpha < 1:
        raise ArithmeticError("No uniform observed contraction")
    factor = np.sqrt((1-alpha**2)/(1-delta**2))
    for seed in SEEDS:
        path = [r for r in rows if r['seed'] == seed]
        for p, r in enumerate(path, 1):
            local = r['tau_ratio']/np.sqrt(1-r['delta']**2) + r['recon_ratio']
            bound = factor + r['recon_ratio']
            acc = sum(factor**(p-1-j)*s['recon_abs'] for j, s in enumerate(path[:p]))
            cumulative = factor**p * den + acc
            if not r['true_ratio'] <= local <= bound + 1e-14:
                raise ArithmeticError("Cycle bound failed")
            if not r['projected_error_rel']*norm(ref) <= r['end_abs'] <= cumulative:
                raise ArithmeticError("Projected solution bound failed")
            r.update(min_alpha=alpha, max_delta=delta, factor=factor, local_bound_ratio=local,
                     bound_442_ratio=bound, cumulative_recon_abs=acc,
                     cumulative_bound_rel=cumulative/den, bound_443_rel=cumulative/norm(ref))
    for cycle in range(1, CYCLES+1):
        part = [r for r in rows if r['cycle'] == cycle]
        out = dict(blocks=part[0]['blocks'], rows=part[0]['rows'], eps=part[0]['eps'], cycle=cycle, samples=len(part), min_alpha=alpha,
                   max_delta=delta, factor=factor)
        for name in ['true_ratio', 'recon_ratio', 'true_rel', 'raw_error_rel', 'projected_error_rel',
                     'bound_442_ratio', 'bound_443_rel', 'max_basis_round', 'solution_round', 'null_rel']:
            out['median_'+name] = np.median([r[name] for r in part])
            out['max_'+name] = max(r[name] for r in part)
        yield out


def main():
    problem = fp.jordan()
    s = np.linalg.svd(np.linalg.matrix_power(problem[0], 4), compute_uv=False)
    np.testing.assert_allclose(s[207], 1., rtol=1e-12)
    if s[208] >= 1e-12:
        raise ArithmeticError("Unexpected range dimension")
    rows, summary, m7_rows = [], [], []
    for count in BLOCKS:
        for eps in EPS:
            group = [r for seed in SEEDS for r in trajectory(problem, seed, eps, count, m7_rows)]
            summary.extend(audit(group, problem))
            rows.extend(group)
    key = lambda r: (r['blocks'], r['eps'], r['seed'])
    last = {key(r): r for r in rows if r['cycle'] == CYCLES}
    assert len(m7_rows) == len(last) == len(set(map(key, m7_rows)))
    for item in m7_rows:
        # Add the one terminal action error before taking the median.
        item['m7_bound_443_rel'] = last[key(item)]['bound_443_rel'] + item['action_rel']
        if item['solution_rel'] > item['m7_bound_443_rel']:
            raise ArithmeticError('M7 solution bound failed')
    info = dict(cpu=platform.processor(), python=platform.python_version(), numpy=np.__version__,
                precision='float64', threads=1, m=M, cycles=CYCLES, blocks=BLOCKS, R=R, window=2,
                seeds=list(SEEDS), eps=EPS, sigma_min=s[207], count=len(rows),
                hashes={Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
                        for f in (__file__, fp.__file__)})
    fp.save_checks(DEST, rows, summary, info, m7_rows)


if __name__ == '__main__':
    with fp.threadpool_limits(limits=1):
        main()
