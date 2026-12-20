"""Small CPU check of a two-block preconditioner for the existing 4**7 overflow test.

Run python -B check_overflow_block_preconditioning.py from this directory.
The model, KR maps, three seeds and 20-step window-one recurrence use the
settings of check_overflow_preconditioning.py. Full vectors only. Unfolding
ranks are measured AFTER the computation, never used to truncate the basis.
No GPU timing or TT solver run. Writes block_check.csv next to tiny.csv.
"""
import csv
from pathlib import Path

import check_overflow_preconditioning as test
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from numpy.linalg import norm

n, d, lam = test.n, test.d, test.lam
assert (n, d) == (4, 7)


def gen(rates, link):
    """Negative generator of a subchain and rate leaving its last queue."""
    m = len(rates)
    ids = np.arange(n**m)
    states = np.array(np.unravel_index(ids, (n,) * m))
    a = sp.csr_matrix((ids.size,) * 2)
    drop = np.zeros(ids.size)
    for j, r in enumerate(rates):
        h = n ** (m - 1 - j)
        inflow = r + drop * (j in link)
        move = inflow * (states[j] < n - 1)
        out = 1.0 * (states[j] > 0)
        a += sp.diags((move + out, -move[:-h], -out[h:]), [0, h, -h], format="csr")
        drop = inflow - move
    return a, drop


def stationary(K):
    t = sla.splu(K[1:, 1:].tocsc())
    pi = np.r_[1.0, t.solve(-K[0, 1:].toarray().ravel(), "T")]
    pi /= pi.sum()
    assert norm(K.T @ pi) < 1e-11 and min(pi) > 0
    return pi


def parts(L):
    """Separate the constant eigenvector, real Schur on the quotient."""
    p = stationary(L)
    l = L.toarray()
    T, U = la.schur(l[1:, 1:] - l[0:1, 1:], output="real")
    inv = np.zeros_like(l)
    inv[0, :] = p
    inv[1:, 1:] = U.T
    inv[1:, 0] = -np.sum(U.T, axis=1)
    base = np.zeros_like(l)
    base[:, 0] = 1.0
    base[1:, 1:] = U
    base[:, 1:] -= p[1:] @ U
    assert norm(inv @ base - np.eye(len(l))) < 1e-10
    blk = la.block_diag(0.0, T)
    assert norm(inv @ l @ base - blk) < 1e-9
    return base, inv, T


def separated(L, R):
    """Apply (L ⊗ I + I ⊗ R)^# with one Sylvester solve and two small solves."""
    U, Ui, T = parts(L)
    V, Vi, S = parts(R)

    def act(f):
        x = Ui @ f.reshape(len(U), len(V)) @ Vi.T
        x[0, 0] = 0
        x[1:, 0] = la.solve(T, x[1:, 0])
        x[0, 1:] = la.solve(S, x[0, 1:])
        y, scale, flag = la.lapack.dtrsyl(T, S, x[1:, 1:], tranb="T")
        assert flag == 0
        x[1:, 1:] = y / scale
        return (U @ x @ V.T).ravel()

    return act


def ref(A, b):
    """Independent uniformization series, used for diagnostics only."""
    N = len(b)
    P = sp.eye(N, format="csr") - A / 13.65
    pi = np.ones(N) / N
    x = np.zeros(N)
    z = b.copy()
    for j in range(4000):
        pi = P.T @ pi
        x += z / 13.65
        z = P @ z
        if j % 50 == 0 and np.ptp(z) < 1.0e-13 and norm(A.T @ pi) < 1.0e-15:
            break
    pi /= pi.sum()
    x -= pi @ x
    assert norm(A.T @ pi) < 1e-13 and abs(pi @ x) < 1e-10
    assert norm(A @ x - b + pi @ b) < 1e-9 * norm(b)
    return pi, x


def ranks(v):
    """Smallest rank for relative Frobenius tail <= 1e-8 at each cut."""
    out = []
    for i in range(1, d):
        s = la.svdvals(v.reshape(n**i, -1))
        out.append(
            int(np.sum(np.sqrt(np.cumsum(s[::-1] ** 2))[::-1] > 1.0e-8 * norm(s)))
        )
    return out


def right_map(model, A, b, alpha):
    if model == "plain":
        return lambda x: x
    rates = lam.copy()
    links = [] if model == "independent" else [1, 2, 4, 5, 6]
    if model == "3+4+mean":
        rates[3] += alpha
    M, _ = gen(rates, links)
    left, _ = gen(rates[:3], [k for k in links if k < 3])
    right, _ = gen(rates[3:], [k - 3 for k in links if k > 3])
    m = separated(left, right)
    assert (
        sp.linalg.norm(
            M - sp.kron(left, sp.eye(n**4)) - sp.kron(sp.eye(n**3), right)
        )
        < 1e-9
    )
    p = np.kron(stationary(left), stationary(right))
    for check in (b, A @ b, np.random.default_rng(0).normal(size=b.size)):
        u = m(check)
        assert abs(p @ u) < 1e-10 and norm(M @ u - check + p @ check) < 1e-10 * norm(
            check
        )
    return lambda v: A @ m(m(v))


def run():
    A, b, _ = test.problem()
    assert sp.linalg.norm(gen(lam, range(1, d))[0] - A) < 1e-11
    L, drop = gen(lam[:3], [1, 2])
    alpha = stationary(L) @ drop
    pi, xD = ref(A, b)
    g = A @ b
    assert abs(pi.reshape(n**3, -1).sum(axis=1) @ drop - alpha) < 1e-10
    print("mean influx", alpha, "reference residual", norm(A @ (b - A @ xD)) / norm(g))
    rows = []
    for model in ("plain", "independent", "3+4", "3+4+mean"):
        D = right_map(model, A, b, alpha)
        v = A @ D(b)
        v /= norm(v)
        cols = []
        basis_ranks = []
        for j in range(test.kmax):
            basis_ranks.append(ranks(v))
            z = D(v)
            cols.append(z)
            w = A @ z
            w -= v * (v @ w)
            assert norm(w) > 1.0e-13
            v = w / norm(w)
        Z = np.column_stack(cols)
        H = A @ (A @ Z)
        for seed in test.seed_list:
            S = test.sketch(seed)
            for k in (5, 10, 15, 20):
                y = np.linalg.lstsq(S @ H[:, :k], S @ g, rcond=None)[0]
                x = Z[:, :k] @ y
                rho = norm(A @ (b - A @ x)) / norm(g)
                assert abs(rho - norm(g - H[:, :k] @ y) / norm(g)) < 1.0e-9
                xr = ranks(x)
                vr = basis_ranks[k - 1]
                rows.append(
                    dict(
                        model=model,
                        seed=seed,
                        k=k,
                        relative_transformed_residual=rho,
                        relative_solution_error=norm(x - xD) / norm(xD),
                        stationary_offset=abs(pi @ x),
                        peak_basis_rank=int(np.max(basis_ranks[:k])),
                        max_solution_rank=max(xr),
                        **{f"basis_r{i+1}": v for i, v in enumerate(vr)},
                        **{f"solution_r{i+1}": v for i, v in enumerate(xr)},
                    )
                )
            del S
        final = [r for r in rows if r["model"] == model and r["k"] == 20]
        print(
            model,
            {k: float(np.median([r[k] for r in final])) for k in list(final[0])[3:]},
        )
    out = (
        Path(__file__).resolve().parents[2]
        / "output/experiments/tt_m7_comparison_20261114/overflow_preconditioner_check/block_check.csv"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run()
