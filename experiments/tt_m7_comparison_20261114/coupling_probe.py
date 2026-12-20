"""CPU-only screening at 5^6, not a timed TT-sDGMRES benchmark.

Run from the project root with
python -B experiments/tt_m7_comparison_20261114/coupling_probe.py

See suite_models.py, ../five_case_comparison_20261023/cases and
../ch5_three_cases_time/models.py for the local operators. The common RHS
replaces problem-specific observables. Constant positive scaling of each
operator is omitted where irrelevant for normalized full Arnoldi.
Bucci, Palitta, Robol, arXiv:2409.09471, section 5.1.2 gives gamma=.1.
Bolten et al., arXiv:1605.06246, section 5.1 defines the queue topologies.
For six sites, the arrival rates below coincide with theirs. Theta < 1
and the present nonstationary Drazin RHS are adaptations.
"""
import csv
from pathlib import Path
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.linalg import svdvals

n, d = 5, 6
I = np.eye(n)
P = np.roll(I, 1, axis=1)
L = np.diff(I, axis=0).T @ np.diff(I, axis=0)
grid = (np.arange(n) + 0.5) / n
g = np.exp(-10 * (grid - 0.35) ** 2)
b = g
for k in range(d - 1):
    b = np.kron(b, g)
rng = np.random.default_rng(20261121)


def gen(u, v):
    Q = np.diag(u, 1) + np.diag(v, -1)
    return np.diag(Q.sum(1)) - Q


M = [gen(rng.uniform(1, 2, n - 1), rng.uniform(1, 2, n - 1)) for k in range(d)]
J = np.zeros_like(I)
J[-2, -1] = 1
F = np.zeros_like(I)
F[-2, -2] = 1
cases = [
    ("Neumann-Poisson", 0, [n * n * L] * d, []),
    (
        "reflecting-convection",
        0,
        [
            gen(np.full(n - 1, 0.1 * n * n), np.full(n - 1, 0.1 * n * n + v * n))
            for v in np.linspace(0.5, 1, d)
        ],
        [],
    ),
]
# Strength of dependence on the adjacent coordinate for two PDE families.
for contrast in [0, 0.01, 0.05, 0.4, 0.85]:
    D = np.diag(1 + contrast * np.cos(2 * np.pi * grid))
    cases.append(("diffusion", contrast, [L] * d, [(0.8 * L, D), (0.8 * D, L)]))
for c in [0, 0.01, 0.05, 0.3, 1]:
    deriv = n * (P - P.T) * 0.5
    D = np.diag(np.sin(2 * np.pi * np.arange(n) / n))
    cases.append(
        (
            "periodic",
            c,
            [0.05 * n * n * (2 * I - P - P.T)] * d,
            [(c * deriv, D), (c * D, deriv)],
        )
    )

# Extra rate for a joint transition of neighboring components.
for gamma in [0, 0.01, 0.1, 1, 2]:
    cases.append(("sync", gamma, M, [(gamma * F, F), (-gamma * J, J)]))

# Conditional overflow to the next queue, possibly cascading.
for theta in [0, 0.05, 0.2, 1.0]:
    cases.append(
        (
            "overflow",
            theta,
            [gen(np.full(n - 1, r), np.ones(n - 1)) for r in np.linspace(1.2, 0.7, d)],
            [],
        )
    )
for name in ["overflowsim", "overflowpersim", "kanbanalt2"]:
    cases.append(
        (
            name,
            1.0,
            [gen(np.full(n - 1, r), np.ones(n - 1)) for r in np.linspace(1.2, 0.7, d)],
            [],
        )
    )
z = np.indices((n,) * d)


def times(m, x, k):
    return np.moveaxis(np.tensordot(m, x, axes=(1, k)), 0, k)


def A(v, name, param, local, terms):
    x = v.reshape((n,) * d)
    y = (
        sum(times(m, x, k) for k, m in enumerate(local))
        if name != "kanbanalt2"
        else None
    )
    for i in range(d - 1):
        for t, s in terms:
            y += times(t, times(s, x, i + 1), i)
    if name in ("overflow", "overflowsim", "overflowpersim"):
        extra = 0
        lam = np.linspace(1.2, 0.7, d)
        for i in range(d):
            if name == "overflow":
                if i > 0:
                    extra = param * (lam[i - 1] + extra) * (z[i - 1] == n - 1)
            elif i > 0 or name == "overflowpersim":
                extra = lam[i - 1] * (z[i - 1] == n - 1)
            y += extra * (z[i] < n - 1) * (x - np.roll(x, -1, axis=i))
    # Arrival at the first site, blocking at each bond, departure at the last.
    if name == "kanbanalt2":
        y = 1.2 * (z[0] < n - 1) * (x - np.roll(x, -1, axis=0)) + (z[-1] > 0) * (
            x - np.roll(x, 1, axis=d - 1)
        )
        for i in range(d - 1):
            y += (
                (z[i] > 0)
                * (z[i + 1] < n - 1)
                * (x - np.roll(x, (1, -1), axis=(i, i + 1)))
            )
    return y.ravel()


results = []
for name, param, local, terms in cases:

    def apply(v):
        return A(v, name, param, local, terms)

    assert np.max(abs(apply(np.ones(n**d)))) < 1.0e-12
    # Test linearity and the nontrivial transformed RHS before Arnoldi.
    v = np.arange(n**d, dtype=float) / (n**d)
    assert np.allclose(apply(b + v), apply(b) + apply(v), atol=1.0e-12, rtol=1.0e-11)
    u = apply(b)
    assert np.linalg.norm(u) > 1.0e-10
    V = np.empty((n**d, 16))
    ranks = []
    for j in range(15):
        V[:, j] = u / np.linalg.norm(u)
        if j + 1 in [5, 8, 10, 12, 15]:
            s = svdvals(V[:, j].reshape(n**3, n**3))
            # Least rank with relative Frobenius tail error <= 1e-8.
            ranks.append(
                int(np.sum(np.cumsum(s[::-1] ** 2) > 1.0e-16 * np.sum(s**2)))
            )
        u = apply(V[:, j])
        for _ in range(2):
            Q = V[:, : j + 1]
            u -= Q @ (Q.T @ u)
    assert np.linalg.norm(Q.T @ Q - np.eye(15)) < 1e-11
    param_name = {
        "diffusion": "contrast",
        "periodic": "convection",
        "sync": "gamma",
        "overflow": "theta",
    }.get(name, "")
    results.append([name, param_name, param if param_name else "", *ranks])
    print(name, param_name, param if param_name else "", ranks)
dest = (
    Path(__file__).resolve().parents[2]
    / "output/experiments/tt_m7_comparison_20261114/coupling_probe.csv"
)
dest.parent.mkdir(exist_ok=True, parents=True)
with dest.open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        ["case", "parameter", "value", "r3_v5", "r3_v8", "r3_v10", "r3_v12", "r3_v15"]
    )
    w.writerows(results)
