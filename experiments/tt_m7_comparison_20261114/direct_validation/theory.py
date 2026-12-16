"""Scalar BTTS bounds for a fixed real subspace independent of the sketch.

Theorem 3.1 gives (3.7a,b). The candidate moment bound uses the same
conditional Jensen comparison, retaining the scaled Beta factors and the
even moments of the spherical quadratic form. No tensor data are needed.
"""

import math
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from operator import index


_ORDERS = range(2, 13, 2)


def _active_cores(shape, rank):
    """Return (D, r) only for cores that actually reduce dimension."""
    rho = 1
    active = []
    for n in reversed(shape):
        dimension = n * rho
        rho = min(rank, dimension)
        if rho < dimension:
            active.append((dimension, rho))
    return tuple(active)


@lru_cache(maxsize=256)
def _block_cumulants(cores):
    """Cumulants of Y, the product of independent scaled Beta factors."""
    raw = [Fraction(1)]
    cumulants = [Fraction(0)]
    for k in range(1, _ORDERS[-1] + 1):
        offset = 2 * (k - 1)
        ratio = math.prod(
            Fraction(D * (r + offset), r * (D + offset)) for D, r in cores
        )
        raw.append(raw[-1] * ratio)
        cumulants.append(raw[k] - sum(
            math.comb(k - 1, j - 1) * cumulants[j] * raw[k - j]
            for j in range(1, k)
        ))
    return tuple(cumulants)


@lru_cache(maxsize=2048)
def _mean_moments(cores, blocks):
    """Exact moments of the mean of P independent copies of Y - 1."""
    # Centering removes kappa_1. The j-th cumulant scales by P**(1-j).
    cumulants = _block_cumulants(cores)
    scaled = [Fraction(0), Fraction(0)] + [
        cumulants[j] / blocks ** (j - 1) for j in range(2, len(cumulants))
    ]
    moments = [Fraction(1), Fraction(0)]
    for k in range(2, len(scaled)):
        moments.append(sum(
            math.comb(k - 1, j - 1) * scaled[j] * moments[k - j]
            for j in range(2, k + 1)
        ))
    return tuple(moments)


@lru_cache(maxsize=512)
def _sphere_lower(q, p):
    """Lower bound min_{-1<=b<=1} E[(Z+(1-Z)b)^p] for even p.

    For Z ~ Beta(1/2,(q-1)/2), mixed moments give the coefficients below.
    All polynomial and tangent evaluations use exact rational arithmetic.
    """
    if q == 1:
        return Fraction(1)  # Z = 1 almost surely
    if p == 2:
        return Fraction(2, q * (q + 1))
    denominator = math.prod(q + 2 * j for j in range(p))
    coeff = [
        math.comb(p, i) * math.prod(range(1, 2 * (p - i), 2))
        * math.prod(q - 1 + 2 * j for j in range(i))
        for i in range(p + 1)
    ]
    left, right = Fraction(-1), Fraction(1)
    while True:
        b = (left + right) / 2
        value, slope = coeff[-1], 0
        for a in reversed(coeff[:-1]):
            slope, value = slope * b + value, value * b + a
        # The minimizer stays inside [left, right]. A tangent at b lies
        # below the convex polynomial throughout this interval.
        gap = abs(slope) * (right - left) / 2
        if gap * 10**20 <= value:
            return (value - gap) / denominator
        if slope < 0:
            left = b
        else:
            right = b


def _probability(number):
    """Clip to one, rounding a positive rational or decimal upward."""
    if number >= 1:
        return 1.0
    result = float(number)
    return math.nextafter(result, math.inf) if result < number else result


def _bound_37b(q, R, P, h, delta):
    """Invert (3.7b) with k = p/2 = ceil(q log(9) + log(1/eta))."""
    k_rank = (R // (2 * h) + 1) // 2
    if k_rank <= q * math.log(9):
        return None
    with localcontext() as context:
        context.prec = 50
        # The upper approximation to e can only reduce the feasible k.
        e_upper = Fraction(Decimal(1).exp().next_plus())
        limit = P * R * delta**2 / (8 * h * e_upper**2)
        k = min(k_rank, (math.floor(limit) + 1) // 2)
        if k <= q * math.log(9):
            return 1.0
        # Compute 9**q exp(-k) in log space to avoid huge intermediate powers.
        log_eta = Decimal(q) * Decimal(9).ln().next_plus() - k
        return _probability(log_eta.exp().next_plus())


def bounds(shape, q, R, P, delta=0.6):
    """Return JSON-safe upper bounds on failure of squared-norm embedding.

    bound_37b is None if the rank cannot satisfy (3.7b) for any eta < 1.
    bound_moment selects the smallest *unclipped* candidate at even orders
    2 through 12. Order 2 reproduces (3.7a).
    """
    shape = tuple(map(index, shape))
    q, R, P = map(index, (q, R, P))
    delta = Fraction(str(delta))
    if not shape or min(shape) < 1 or not 1 <= q <= math.prod(shape):
        raise ValueError("Require positive tensor dimensions and 1 <= q <= N")
    if R < 1 or P < 1 or not 0 < delta < 1:
        raise ValueError("Require R, P >= 1 and 0 < delta < 1")

    cores = _active_cores(shape, R)
    h = len(cores)
    if not h:
        return dict(bound_37a=0.0, bound_37b=0.0, bound_moment=0.0,
                    moment_order=2, h=0)
    if P * R < q:
        # A rank-deficient sketch necessarily loses a unit vector.
        return dict(bound_37a=1.0, bound_37b=None, bound_moment=1.0,
                    moment_order=2, h=h)

    moments = _mean_moments(cores, P)
    candidates = {
        p: moments[p] / (_sphere_lower(q, p) * delta**p) for p in _ORDERS
    }
    order = min(candidates, key=candidates.get)
    return dict(
        bound_37a=_probability(candidates[2]),
        bound_37b=_bound_37b(q, R, P, h, delta),
        bound_moment=_probability(candidates[order]),
        moment_order=order,
        h=h,
    )
