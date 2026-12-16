"""Offline FP64 reference for the two separable index-one diffusion problems.

The group inverse is the integral over t >= 0 of exp(-t A) - 1 pi^T.
Only one-dimensional eigensystems and TT cores are used. The two rules
below have different panel boundaries, orders, cutoffs and TT tolerances.
Their agreement is an empirical accuracy check, not a rigorous error bound.
"""
import math
import numpy as np
from engine import core, stable_norm, torch


def _product(vectors):
    return core.TTN([v.reshape(1, -1, 1) for v in vectors])


def _difference(x, y):
    return stable_norm(core.ttn_axpy(x, y, -1., eps=None))


def _decompose(p, pi, case):
    """Detailed balance makes each local generator symmetric by similarity."""
    local = torch.as_tensor(p["local"], dtype=torch.float64, device="cpu")
    d, n, _ = local.shape
    if case == "neumann":
        # Removing the uniform background before integration is exact.
        point = local.new_zeros(n)
        point[(n-1)//2] = 1.
        factors = [point] * d
    elif case == "convection" and max(p["b"].ranks) == 1:
        factors = [g.reshape(-1) for g in p["b"].cores]
    else:
        raise ValueError("Expected a Neumann point source or separable convection datum")
    ratios = local.diagonal(1, -2, -1) / local.diagonal(-1, -2, -1)
    if not (ratios > 0).all():
        raise ValueError("Positive birth/death rates required")
    weights = torch.cat((local.new_ones(d, 1), ratios.cumprod(1)), dim=1)
    weights /= weights.sum(1, keepdim=True)
    pi_check = _product(weights)
    pi_diff = _difference(pi, pi_check) / stable_norm(pi_check)
    h = weights.sqrt()
    sym = local * h[:, :, None] / h[:, None, :]
    if pi_diff > 1e-11 or not torch.allclose(sym, sym.mT, rtol=1e-12, atol=1e-13):
        raise ValueError("Inconsistent stationary weights or local operator")
    lam, basis = torch.linalg.eigh(sym)
    if lam[:, 0].abs().max() > 1e-10 or not (lam[:, 1] > 0).all():
        raise ValueError("Expected one zero eigenvalue in each factor")
    data = torch.stack(factors)
    means = (weights * data).sum(1)
    regular = basis[:, :, 1:]
    coeff = torch.einsum("dij,di->dj", regular, h * (data-means[:, None]))
    modes = regular * coeff[:, None, :] / h[:, :, None]
    # Enforce the known zero weighted mean before taking tensor products.
    modes -= torch.einsum("di,dij->dj", weights, modes)[:, None, :]
    return lam[:, 1:], modes, means, pi_diff


def _panel(lam, modes, means, nodes, weights):
    """Accumulate a Gauss panel by a chain of 2-by-2 triangular blocks.

    With c_i=pi_i^T b_i and f_i=exp(-t A_i)b_i-c_i, the top-right
    entry of the product [[c_i+f_i, f_i], [0, c_i]] is precisely
    prod(c_i+f_i)-prod(c_i). This avoids subtracting two nearly equal
    rank-one tensors in the exponentially small tail.
    """
    decays = torch.exp(-lam[:, None, :] * nodes[None, :, None])
    f = decays @ modes.mT
    d, q, n = f.shape
    u = f + means[:, None, None]
    first = torch.cat((u[0], f[0]), dim=0) * weights.repeat(2)[:, None]
    cores = [first.T.contiguous().unsqueeze(0)]
    index = torch.arange(q)
    for j in range(1, d-1):
        g = f.new_zeros(2*q, n, 2*q)
        g[index, :, index] = u[j]
        g[index, :, index+q] = f[j]
        g[index+q, :, index+q] = means[j]
        cores.append(g)
    cores.append(torch.cat((f[-1], means[-1].expand(q, n)), dim=0).unsqueeze(-1))
    return core.TTN(cores)


def _integrate(lam, modes, means, order, ratio, cutoff, eps):
    gap = float(lam[:, 0].min())
    top = float(lam[:, -1].sum())
    end = cutoff / gap
    roots, weights = [torch.from_numpy(a) for a in np.polynomial.legendre.leggauss(order)]
    # A first interval [0,1/top] resolves the fastest decay. This integration
    # goes all the way to zero; no artificial lower cutoff is needed.
    a, b = 0., 1. / top
    total, count = None, 0
    while a < end:
        t = (a+b)/2 + (b-a)/2 * roots
        part = _panel(lam, modes, means, t, (b-a)/2 * weights)
        if total is not None:
            part = core.ttn_add(total, part)
        total = core.ttn_round(part, eps)
        count += 1
        a, b = b, min(end, b*ratio)
    return total, dict(order=order, ratio=ratio, panels=count, nodes=count*order,
                       t_max=end, tt_tolerance=eps, max_rank=max(total.ranks))


@torch.no_grad()
def build_reference(p, pi, case):
    """Return a fine TT reference and JSON diagnostics, outside all solver timers."""
    b = p["b"]
    if b.device.type != "cpu" or b.dtype != torch.float64 or b.d < 2:
        raise ValueError("Reference requires CPU FP64 with d >= 2")
    lam, modes, means, pi_diff = _decompose(p, pi, case)
    ones = _product([g.new_ones(g.shape[1]) for g in b.cores])
    centered = core.ttn_axpy(b, ones, -core.ttn_inner(pi, b), eps=None)
    norm_f = stable_norm(centered)
    if not norm_f > 0:
        raise ValueError("Nonzero projected forcing required")
    sqrt_n = math.sqrt(math.prod(b.shape))

    def rule(*params):
        x, info = _integrate(lam, modes, means, *params)
        check = _difference(p["action"](x), centered) / norm_f
        null = sqrt_n * abs(core.ttn_inner(pi, x)) / stable_norm(x)
        info.update(centered_rel=check, null_rel=null)
        return x, info

    coarse, lo = rule(10, 2., 32., 5e-14)
    ref, hi = rule(14, 1.8, 40., 8e-15)
    change = _difference(ref, coarse) / stable_norm(ref)
    checks = dict(method="separable_heat_gauss", coarse=lo, fine=hi,
                  refinement_rel=change, centered_rel=hi["centered_rel"],
                  null_rel=hi["null_rel"], pi_check_rel=pi_diff)
    metrics = [change, lo["centered_rel"], hi["centered_rel"], lo["null_rel"], hi["null_rel"]]
    if not all(math.isfinite(a) and a < 1.e-9 for a in metrics):
        raise ArithmeticError(f"Reference verification failed: {checks}")
    return ref, checks
