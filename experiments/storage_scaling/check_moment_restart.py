"""Small CPU correctness check of a candidate local restart for Jordan--Neumann.

Run: python experiments/storage_scaling/check_moment_restart.py
Needs NumPy, SciPy, PyTorch and the project tt_ops. No data files or GPU. This is not a TT timing benchmark.
The seed uses TT powers of a Kronecker sum. Exponentials act on TT cores.
Only the initial data, the reference solve and independent checks use dense
tensors. This tests one restart correction, not a complete iterative method.
Compare a dense reference with a fixed TTStack solve. The latter computes
sketched powers by local contractions, avoiding full powered TT vectors.
Both tests accumulate the correction with TT rounding. Peak direction rank does
not include the reconstructed solution or intermediate arithmetic. The
manufactured exact solution is not used to pick the coefficients.
"""
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')

import numpy as np
from scipy.linalg import expm, null_space
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "drazin_correctness"))
import tt_ops as tt

n, d, a = 6, 4, 3
shape = (n,) * d
gamma = 0.2
head = np.diag(np.r_[np.zeros(a), np.linspace(0.25, 0.75, n-a)])
head[np.arange(a-1), np.arange(1, a)] = gamma
diff = np.diff(np.eye(n), axis=0)
spatial = (diff.T @ diff) / (4 * (d-1))
blocks = [head] + [spatial] * (d-1)
constant = np.ones(n) / np.sqrt(n)
norm = np.linalg.norm


def mode(x, matrix, axis):
    return np.moveaxis(np.tensordot(matrix, x, axes=(1, axis)), 0, axis)


def power(x, degree):
    for _ in range(degree):
        x = sum(mode(x, block, k) for k, block in enumerate(blocks))
    return x


def heat_cores(train, t):
    return [torch.einsum("ij,ajb->aib", torch.from_numpy(expm(-t*block)), core)
            for core, block in zip(train, blocks)]


def apply_power(train, degree):
    """Power MPO using degree+1 states, starting at degree and ending at 0."""
    if degree == 0:
        return train
    cores = []
    for k, block in enumerate(blocks):
        matrix = torch.from_numpy(block)
        w = matrix.new_zeros((degree+1, n, n, degree+1))
        for i in range(degree+1):
            for j in range(i+1):
                w[i, :, :, j] = math.comb(i, j) * torch.linalg.matrix_power(matrix, i-j)
        if k == 0:
            w = w[degree:degree+1]
        if k == d-1:
            w = w[:, :, :, :1]
        cores.append(w)
    return tt.matvec(cores, train)


def sketch_power(sketch, train, degree):
    """Compute S A^degree train by the binomial identity for mode sums."""
    env = [train[0].new_ones((sketch.blocks, 1, 1))]
    env.extend(torch.zeros_like(env[0]) for _ in range(degree))
    for kernel, core, block in zip(sketch.cores[::-1], train[::-1], blocks[::-1]):
        # env[k] contracts the k-th power of the suffix operator.
        z = [core]
        for _ in range(degree):
            z.append(torch.einsum("ij,ajb->aib", torch.from_numpy(block), z[-1]))
        env = [sum(math.comb(k, l) * torch.einsum("paib,cid,pbd->pac", kernel, z[l], env[k-l])
                   for l in range(k+1)) for k in range(degree+1)]
    return env[-1].numpy().ravel() / math.sqrt(sketch.blocks)


def dense(cores):
    return tt.to_dense(cores).numpy().reshape(shape)


def separated(parts):
    x = parts[0]
    for z in parts[1:]:
        x = np.multiply.outer(x, z)
    return x


def make_x(rng, terms):
    x = np.zeros(shape)
    for _ in range(terms):
        f = rng.normal(size=(d, n))
        f[1] -= f[1].mean()
        x += separated(f)
    return x / norm(x)


@torch.inference_mode()
def check(use_sketch):
    torch.set_num_threads(1)
    rng = np.random.default_rng(2026)
    exact = make_x(rng, 3)
    base = make_x(rng, 2)
    null = [separated([np.eye(n)[i]] + [constant]*(d-1)) for i in range(a)]
    b = power(exact, 1) + 0.1 * null[-1]
    r = b - power(base, 1)
    g = power(r, a)
    assert norm(power(null[-1], a)) < 1e-13
    assert norm(g - power(exact-base, a+1)) < 1e-12
    m = 6
    base_tt = tt.dense_to_tt(torch.from_numpy(base), shape, 1e-14)
    b_tt = tt.dense_to_tt(torch.from_numpy(b), shape, 1e-14)
    print("TTStack(256,16)" if use_sketch else "Unsketched")
    if use_sketch:
        S = tt.OrthogonalTTStack(shape, 256, 16, 1241, base_tt[0])
        rhs = sketch_power(S, b_tt, a) - sketch_power(S, base_tt, a+1)
        g_check = S.apply(tt.dense_to_tt(torch.from_numpy(g), shape, 1e-14)).numpy()
        assert norm(rhs - g_check) <= 1e-10 * norm(g_check)
    else:
        rhs = g.ravel()
    print("p nodes moments free dir_rank  before_round null_before  TT_ratio null_after solution_rank")
    runs = [(p, a-p, m+a-p) for p in range(a, -1, -1)]
    # Controls: keep first six time nodes, then all nine, with no constraints.
    for p, count, total in runs + [(0, 0, m), (0, 0, m+a)]:
        times = np.arange(total, dtype=float)
        seed_tt = tt.add(apply_power(b_tt, p), apply_power(base_tt, p+1), -1.0)
        seed_tt = tt.round_tt(seed_tt, 1e-13)
        assert norm(dense(seed_tt) - power(r, p)) < 1e-11 * norm(power(r, p))
        vectors = [heat_cores(seed_tt, t) for t in times]
        v = [dense(vec) for vec in vectors]
        if count == 0:
            z = np.eye(len(times))
        else:
            moments = np.array([(times/times[-1])**i for i in range(count)])
            z = null_space(moments)
        assert z.shape[1] == total-count
        images = np.column_stack([power(y, a+1).ravel() for y in v])
        if use_sketch:
            small = np.column_stack([sketch_power(S, vec, a+1) for vec in vectors])
            for col, y in zip(small.T, images.T):
                check_col = S.apply(tt.dense_to_tt(torch.from_numpy(y), shape, 1e-14)).numpy()
                assert norm(col - check_col) < 1e-10 * max(1., norm(check_col))
        else:
            small = images
        coeff = z @ np.linalg.lstsq(small @ z, rhs, rcond=1e-12)[0]
        dx = sum(c*y for c,y in zip(coeff,v))
        actual = power(b-power(base+dx, 1), a)
        ratio = norm(actual) / norm(g)
        err = norm([np.vdot(q, dx) for q in null])
        assert norm(actual.ravel() - (g.ravel()-images@coeff)) / norm(g) < 1e-9
        if not use_sketch:
            assert ratio <= 1 + 1e-9
        if count == a-p:
            assert err < 1e-8
        candidate = base_tt
        for c, vec in zip(coeff, vectors):
            candidate = tt.round_tt(tt.add(candidate, vec, float(c)), 1e-10)
        result = dense(candidate)
        tt_ratio = norm(power(b - power(result, 1), a)) / norm(g)
        pollution = norm([np.vdot(q, result) for q in null])
        if count == a-p:
            assert pollution < 1e-8 and tt_ratio < 1
        print(p, len(v), count, z.shape[1], max(map(tt.max_rank, vectors)),
              f"{ratio:.6g}", f"{err:.3e}", f"{tt_ratio:.6g}",
              f"{pollution:.3e}", tt.max_rank(candidate))


if __name__ == "__main__":
    check(False)
    check(True)
