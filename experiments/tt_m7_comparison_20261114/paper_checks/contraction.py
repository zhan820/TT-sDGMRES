"""Offline check of the norm hypothesis in (4.27) for reflecting upwind drift.

Use the exact row-balanced model defined by the stored off-diagonal rates.
Only local tridiagonal matrices are diagonalized.  FP64 eigenvalues supply
trial intervals; Sturm sign counts on exact rational entries verify them.
No assumption about the sketch embedding is made by this check.
"""

import math
from fractions import Fraction as F

import numpy as np


def _sqrt_up(x):
    """Upper endpoint for sqrt(x) with exact comparison after rounding."""
    r = math.sqrt(float(x))
    if r == 0.0 and x:
        # The experiment does not need to resolve subnormal residuals.
        return F.from_float(math.sqrt(np.finfo(float).tiny))
    while F(r) ** 2 < x:
        r = math.nextafter(r, math.inf)
    return F(r)


def _upper(x):
    z = float(x)
    return math.nextafter(z, math.inf) if F(z) < x else z


def _mode(M):
    """Return spectral intervals and an overlap lower bound for one mode."""
    n = len(M)
    up = [F(-float(t)) for t in np.diag(M, 1)] + [F(0)]
    down = [F(0)] + [F(-float(t)) for t in np.diag(M, -1)]
    if min(up[:-1] + down[1:]) <= 0:
        raise ValueError("Expected a connected chain with two positive rates per edge.")
    diag = [u + v for u, v in zip(up, down)]
    off = [-(u + v) / 2 for u, v in zip(up[:-1], down[1:])]
    norm_inf = 2 * max(diag)
    norm_one = max(diag[j] + (up[j-1] if j else 0) +
                   (down[j+1] if j+1 < n else 0) for j in range(n))
    D = np.diag(list(map(float, diag)))
    B = np.diag(list(map(float, off)), 1)
    eig, vec = np.linalg.eigh(D + B + B.T)

    def count(t):
        # Sign changes of the leading principal minors give #eigenvalues < t.
        # Off-diagonals are nonzero. Zero minors are skipped in the count.
        p, q, sign, changes = F(0), F(1), 1, 0
        for j, a in enumerate(diag):
            p, q = q, (a - t) * q - (off[j-1] ** 2 * p if j else 0)
            if q:
                s = 1 if q > 0 else -1
                changes += int(s != sign)
                sign = s
        return changes

    def bracket(j):
        center = F(float(eig[j]))
        radius = norm_inf / (1 << 42)
        for _ in range(25):
            if count(center - radius) <= j < count(center + radius):
                return center - radius, center + radius
            radius *= 2
        raise ArithmeticError("Cannot verify the local eigenvalue bracket.")

    lo, hi = bracket(0)
    lo2, hi2 = bracket(1)
    # Detailed balance gives pi[j+1]/pi[j]=up[j]/down[j+1].
    pi = [F(1)]
    for u, v in zip(up[:-1], down[1:]):
        pi.append(pi[-1] * u / v)
    v = list(map(lambda t: F(float(t)), vec[:, 0]))
    v2 = sum(t*t for t in v)
    overlap = sum(s*t for s, t in zip(pi, v))**2 / (v2 * sum(t*t for t in pi))
    # Bound ||vv'/||v||^2 - P_min|| by the residual over the spectral gap.
    shift = (lo + hi) / 2
    if lo2 > shift:
        res2 = sum(((diag[i] - shift) * v[i] +
                    (off[i-1]*v[i-1] if i else 0) +
                    (off[i]*v[i+1] if i+1 < n else 0))**2 for i in range(n))
        overlap = max(F(0), overlap - _sqrt_up(res2 / v2) / (lo2 - shift))
    else:
        overlap = F(0)
    return lo, hi, lo2, hi2, overlap, norm_one, norm_inf


def convection_condition(local):
    """Check for an omega with ||(I-omega*A)|range(A)||_2 < 1.

    The input is suite_models.build('convection',...)['local'] as a NumPy
    array. A is the Kronecker sum of irreducible reflecting generators with
    reversed sign. The left null vector pi is a product, range(A)=pi^perp.
    The symmetric part H is a Kronecker sum too. If lambda_2(H)<=0, its
    two-dimensional bottom eigenspace intersects pi^perp. A unit vector x
    in the intersection has x'Ax<=0 and excludes every Re(omega)>=0 by
    ||x-omega Ax||^2 = 1 - 2 Re(omega) x'Ax + |omega|^2 ||Ax||^2.
    A positive eigenvalue of A excludes Re(omega)<0 by detailed balance.

    Otherwise, with unit lowest eigenvector u and unit pi, all x in pi^perp
    satisfy x'Hx/||x||^2 >= lambda_1 + (lambda_2-lambda_1)*|pi'u|^2.
    A positive lower bound certifies contraction; a failed sufficient test
    is inconclusive. No array with a dimension equal to the product grid is
    needed. Both returned parameters are None without a positive certificate.
    """
    if np.iscomplexobj(local):
        raise ValueError("The upwind rates must be real.")
    A = np.asarray(local, dtype=np.float64)
    if (A.ndim != 3 or not len(A) or A.shape[1] != A.shape[2] or A.shape[1] < 2 or
            not np.isfinite(A).all() or np.any(np.triu(A, 2)) or np.any(np.tril(A, -2))):
        raise ValueError("Expected finite tridiagonal local generators of shape (d,n,n).")
    row_error = np.max(np.abs(A.sum(axis=2)), axis=1)
    if np.any(row_error > 32*np.finfo(float).eps * np.max(np.abs(A), axis=(1, 2))):
        raise ValueError("Local upwind generator does not have zero row sums.")
    lo, hi, lo2, hi2, overlap, one, inf = zip(*(_mode(M) for M in A))
    # Second eigenvalue = sum of local minima with exactly one excitation.
    second_upper = sum(hi) + min(b - a for a, b in zip(hi, hi2))
    gap = max(F(0), min(b - a for a, b in zip(hi, lo2)))
    mu = sum(lo) + gap * math.prod(overlap)
    norm_sq = sum(one) * sum(inf)
    result = dict(status="inconclusive", exists=None, omega=None, contraction=None,
                  model="row-balanced Kronecker sum from off-diagonal rates",
                  row_sum_defect=float(max(row_error)), index=1,
                  lambda2_symmetric_upper=_upper(second_upper),
                  restricted_symmetric_lower=-_upper(-mu),
                  operator_norm_squared_upper=_upper(norm_sq))
    if second_upper <= 0:
        result.update(status="no_contraction", exists=False,
                      reason="Two nonpositive directions intersect the range.")
    elif mu > 0:
        omega = float(mu/norm_sq)
        t = F(omega)
        q = float(_sqrt_up(1 - 2*t*mu + t*t*norm_sq))
        if 0 < omega and 0 <= q < 1:
            result.update(status="certified", exists=True, omega=omega, contraction=q,
                          reason="Positive symmetric-part lower bound on the range.")
    if result["exists"] is None:
        result["reason"] = "Neither sufficient test decided the contraction condition."
    return result
