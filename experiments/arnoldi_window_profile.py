"""Exclusive wall-clock profile for the Arnoldi recurrence of a TT-DGMRES baseline.

Run from the repository with python experiments/arnoldi_window_profile.py.
The variable under comparison is the number of previous directions in MGS.
"""
import hashlib
import json
import os
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ttstack_fixed_s_20261105/vendor/tt_core"))
import tt_core as tt
import torch
import numpy as np
from threadpoolctl import threadpool_limits

N, D, STEPS, SEED, REPEATS = 12, 4, 12, 102, 6
EPS = 1e-5
GROUPS = ["matvec", "matvec_round", "inner", "axpy", "projection_round", "other"]


def problem():
    # ch05_setup: eigenvalue-normalized Neumann sum, mean-free reference,
    # and an incompatible component with norm 0.1 ||A x_star||.
    rng = np.random.default_rng(SEED)
    q = np.arange(N)
    phi = np.cos(np.pi * (q[:, None] + .5) * q[None, :] / N) * np.sqrt(2 / N)
    phi[:, 0] = 1 / np.sqrt(N)
    local = np.diag(np.r_[1., np.full(N - 2, 2.), 1.]) - np.diag(np.ones(N - 1), 1) - np.diag(np.ones(N - 1), -1)
    local /= D * (2 + 2 * np.cos(np.pi / N))
    settings = {"d": D, "L_scaled": torch.from_numpy(local)}
    constant = tt.TTN([phi[:, 0].reshape(1, N, 1)] * D)
    terms = []
    for j in range(3):
        factors = []
        for _ in range(D):
            vector = phi @ (rng.normal(size=N) / (1 + q) ** 2)
            factors.append((vector / np.linalg.norm(vector)).reshape(1, N, 1))
        terms.append(tt.TTN(factors).scaled(2. ** (-j)))
    ref = tt.ttn_add(tt.ttn_add(terms[0], terms[1]), terms[2])
    ref, _ = tt.ttn_zero_mean_projection(ref, constant)
    ref = ref.scaled(1 / tt.ttn_norm(ref))
    bc = tt.ttn_apply_A(ref, settings)
    rhs = tt.ttn_axpy(bc, constant, .1 * tt.ttn_norm(bc))
    first, beta = tt.ttn_round_with_norm(tt.ttn_apply_A(tt.ttn_round(rhs, EPS), settings), EPS)
    return settings, rhs, first.scaled(1 / beta)


def expand(settings, first, window):
    basis, rows = [first], []
    for j in range(1, STEPS + 1):
        inner_s = axpy_s = 0.
        tick = perf_counter()
        w = tt.ttn_apply_A(basis[-1], settings)
        matvec_end = perf_counter()
        w = tt.ttn_round(w, EPS)
        pre_round_end = perf_counter()
        for v in basis[-window:]:
            before = perf_counter()
            h = tt.ttn_inner(v, w)
            mid = perf_counter()
            w = tt.ttn_axpy(w, v, -h)
            after = perf_counter()
            inner_s += mid - before
            axpy_s += after - mid
        raw_rank = max(w.ranks)
        before_round = perf_counter()
        w, beta = tt.ttn_round_with_norm(w, EPS)
        post_round_end = perf_counter()
        if not np.isfinite(beta) or beta == 0:
            raise ValueError("Breakdown in fixed-work comparison")
        basis.append(w.scaled(1 / beta))
        wall = perf_counter() - tick
        times = dict(matvec=matvec_end - tick, matvec_round=pre_round_end - matvec_end,
                     inner=inner_s, axpy=axpy_s, projection_round=post_round_end - before_round)
        times["other"] = wall - sum(times.values())
        rows.append(dict(j=j, projections=min(j, window), raw_max_rank=raw_rank,
                         next_max_rank=max(w.ranks), wall=wall, **times))
    return basis, rows


def dense_a(settings, x):
    # Independent check outside the profiled runs; no global matrix.
    local = settings["L_scaled"].numpy()
    return sum(np.moveaxis(np.tensordot(local, x, axes=(1, mu)), 0, mu)
               for mu in range(D))


def check_basis(settings, rhs, basis):
    # STEPS-a correction directions from STEPS extensions (a=1).
    vectors = [v.dense().numpy() for v in basis[:STEPS-1]]
    target = dense_a(settings, rhs.dense().numpy()).ravel()
    images = np.column_stack([dense_a(settings, dense_a(settings, v)).ravel() for v in vectors])
    y = np.linalg.lstsq(images, target, rcond=None)[0]
    V = np.column_stack([v.ravel() for v in vectors])
    x = (V @ y).reshape((N,) * D)
    r = dense_a(settings, rhs.dense().numpy() - dense_a(settings, x))
    return dict(best_true_relative_transformed_residual=np.linalg.norm(r) / np.linalg.norm(target),
                image_condition=float(np.linalg.cond(images)),
                gram_defect=float(np.linalg.norm(V.T @ V - np.eye(len(vectors)), ord=2)))


def benchmark():
    settings, rhs, first = problem()
    windows = {"full": STEPS, "window1": 1}
    checks = {}
    for name, window in windows.items():
        basis, _ = expand(settings, first, window)
        checks[name] = check_basis(settings, rhs, basis)
    runs = []
    for rep in range(REPEATS):
        for name in (list(windows) if rep % 2 == 0 else list(reversed(windows))):
            _, steps = expand(settings, first, windows[name])
            times = {k: sum(row[k] for row in steps) for k in [*GROUPS, "wall"]}
            runs.append(dict(repeat=rep+1, window=name, steps=steps, seconds=times))
    summary = {}
    for name in windows:
        selected = [r for r in runs if r["window"] == name]
        def avg(k):
            return statistics.mean(r["seconds"][k] for r in selected)
        means = {k: avg(k) for k in [*GROUPS, "wall"]}
        summary[name] = dict(mean_seconds=means,
                             sd_seconds={k: statistics.stdev(r["seconds"][k] for r in selected)
                                         for k in [*GROUPS, "wall"]},
                             fraction={k: means[k] / means["wall"] for k in GROUPS},
                             projections=sum(r["projections"] for r in selected[0]["steps"]),
                             rounds=2 * STEPS, **checks[name])
    return dict(n=N, d=D, seed=SEED, steps=STEPS, index=1, eps=EPS, repeats=REPEATS,
                schedule="One complete warmup per window, AB BA AB BA AB BA; arithmetic means.",
                timing_scope="TT-Arnoldi expansion only; initial v1, LS, solution and diagnostics excluded. Norm at canonical center included in projection_round.",
                offline_check="physical residual minimized on first 11 stored basis vectors using dense least squares independently of outer solver",
                backend=str(Path(tt.__file__).relative_to(ROOT)),
                backend_sha256=hashlib.sha256(Path(tt.__file__).read_bytes()).hexdigest(),
                cpu=platform.processor(), python=sys.version.split()[0], torch=torch.__version__,
                threads=torch.get_num_threads(), summary=summary, runs=runs)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.no_grad(), threadpool_limits(limits=1):
        result = benchmark()
    destination = ROOT / "output/experiments/arnoldi_window_profile.json"
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
