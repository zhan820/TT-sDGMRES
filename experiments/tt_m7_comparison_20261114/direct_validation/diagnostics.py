"""Direct columns and independent full-vector checks for (4.6), (4.12), (4.21), (4.29).

Only small validation grids are expanded. TT Arnoldi, the direct sketch columns
and the one-shot TT reconstruction never see the dense reference calculation.
All residuals, gap terms and bounds have denominator ||A^a b||, x0=0.
"""
import math
import numpy as np
import torch
from engine import core, common, make_bounded_sketch, apply_operator_chain, stable_norm
from suite_models import build, power_mpo, _dense
from chain_rounders import make_factory, QRRounder

norm = np.linalg.norm
FP = np.finfo(np.float64).eps


def flat(v):
    return v.detach().cpu().numpy().reshape(-1).copy()


def rounding(seed):
    """Use the archived rank predictor, with exact QR/SVD on natural-rank failure."""
    rr = make_factory('predictive', core, common.KRPRounder)(seed, 200)
    rr.stats.update(forced_splits=0, forced_calls=0, at_limit_calls=0, natural_fallbacks=0)
    original = rr._sum_round

    def checked(xs, weights, eps):
        try:
            return original(xs, weights, eps)
        except RuntimeError as exc:
            if 'KRP validation failed at natural rank' not in str(exc):
                raise
            rr.stats['natural_fallbacks'] += 1
            det = QRRounder(core, 200)
            det.stats.update(forced_splits=0, forced_calls=0)
            v = det.sum_round(xs, weights, eps)
            rr.previous[tuple(v.shape)] = list(v.ranks)
            return v
    rr._sum_round = checked
    return rr


def matrix(S):
    """Explicit sketch from random cores, independent of apply_operator_chain."""
    w = S.cores[0].detach().cpu().numpy()
    for c in S.cores[1:]:
        v = c.detach().cpu().numpy()
        y = np.einsum('brij,bjkl->brikl', w, v)
        w = y.reshape(y.shape[0], y.shape[1], -1, y.shape[-1])
    return w.reshape(S.rows, -1) * S.scale


def span(X):
    """Scale columns before the numerical rank test. Return an orthogonal basis."""
    col = norm(X, axis=0)
    Z = X / np.where(col > 0, col, 1.)
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    rank = int(np.sum(s > max(Z.shape) * FP * s[0]))
    return U[:, :rank], float(s[-1] / s[0]) if s[0] else 0.


def mode_action(x, matrix, axis):
    return np.moveaxis(np.tensordot(matrix, x, axes=(1, axis)), 0, axis)


class Reference:
    """Separable spectrum on range(A^a); the nilpotent part is excluded only there."""
    def __init__(self, p):
        self.a = p['index']
        self.shape = p['shape']
        self.local = p['local'].detach().cpu().numpy()
        self.active = slice(None, -3) if self.a == 3 else slice(None)
        self.b = flat(_dense(p['b']))
        self.g = self.power(self.b, self.a)
        self.den = norm(self.g)
        self.rotation = []
        spectrum = 0.
        for j, t in enumerate(self.local):
            block = t[self.active, self.active] if j == 0 else t
            lam, u = np.linalg.eigh(block)
            lam[np.abs(lam) < 1e-12] = 0.
            self.rotation.append(u)
            spectrum = np.add.outer(spectrum, lam)
        self.spectrum = spectrum
        positive = spectrum[spectrum > 0]
        lo, hi = float(positive.min()), float(positive.max())
        self.omega = 2. / (hi + lo)
        self.rate = (hi - lo) / (hi + lo)
        if not (0. <= self.rate < 1. and self.den > 0.):
            raise ValueError("No contraction on the specified range")
        self.gspec = self.to_spectral(self.g)
        bspec = self.to_spectral(self.b)
        self.solution = self.from_spectral(np.divide(
            bspec, spectrum, out=np.zeros_like(bspec), where=spectrum > 0))
        if self.a == 3:
            np.testing.assert_allclose(self.solution, flat(_dense(p['x_ref'])), atol=5e-13)
        self.moments = [norm(self.power(self.g, h)) / self.den for h in range(self.a+1)]

    def apply(self, x):
        u = x.reshape(self.shape)
        y = mode_action(u, self.local[0], 0)
        for j in range(1, len(self.shape)):
            y[self.active] += mode_action(u[self.active], self.local[j], j)
        return y.ravel()

    def power(self, v, degree):
        for _ in range(degree):
            v = self.apply(v)
        return v

    def to_spectral(self, v):
        t = v.reshape(self.shape)[self.active]
        for j, q in enumerate(self.rotation):
            t = mode_action(t, q.T, j)
        return t

    def from_spectral(self, t):
        for j, q in enumerate(self.rotation):
            t = mode_action(t, q, j)
        u = np.zeros(self.shape)
        u[self.active] = t
        return u.ravel()

    def polynomial(self, k):
        # Evaluate (4.27) in factored form. Never form alternating powers of A.
        w = self.omega * self.spectrum
        c = [math.comb(k+h-1, h) for h in range(self.a+1)]
        spectral = (1.-w)**k * sum(v*w**h for h, v in enumerate(c))
        pg = self.from_spectral(spectral * self.gspec)
        envelope = self.rate**k * sum(v*self.omega**h*self.moments[h]
                                      for h, v in enumerate(c))
        if norm(pg)/self.den > envelope + 2e-12:
            raise ArithmeticError("Spectral envelope (4.28) violated")
        return pg, envelope

    def measure(self, V, B, y, xhat, rho, k, S, W, f, ls_rank):
        a, g, den = self.a, self.g, self.den
        # Evaluate the two sides of (4.5) via distinct paths. The first starts at b-Ax.
        true = self.power(self.b-self.apply(xhat), a)
        pre = g-B@y
        d = xhat - V@y
        correction = self.power(d, a+1)
        gap = norm(true-pre) / den
        recon = norm(correction) / den
        defect = norm(true-pre+correction) / den
        sk_defect = norm((f-W@y)-S@pre) / den
        # Gap (4.6) differs from the scalar difference of two residual norms.
        Qb, rcond_b = span(B)
        Q, rcond_space = span(np.column_stack([g, B]))
        project = lambda x: x-Qb@(Qb.T@x)
        tau = norm(project(g))/den
        sv = np.linalg.svd(S@Q, compute_uv=False)
        delta = float(max(abs(sv[0]**2-1), abs(sv[-1]**2-1)))
        pg, envelope = self.polynomial(k)
        poly = norm(pg)/den
        distance = norm(project(g-pg))/den
        actual = norm(true)/den
        noise = max(1e-12, 200*FP*(1+norm(B)*norm(y)/den))
        if max(defect, sk_defect) > max(1e-8, 100*noise):
            raise ArithmeticError(f'Independent reference disagreement: {defect}, {sk_defect}')
        eligible = bool(delta < 1. and Q.shape[1] == k+1 and Qb.shape[1] == ls_rank == k)
        b412 = b421 = b429 = None
        if eligible:
            scale = math.sqrt(1.-delta**2)
            b421 = (poly + distance)/scale + recon
            b429 = (envelope + distance)/scale + recon
            if tau > noise:
                rad = 2. - (rho/tau)**2
                if rad >= 0:
                    b412 = rho*math.sqrt(rad)/scale + recon
        def pass_bound(b):
            return None if b is None else bool(actual <= b + 10*noise)
        return dict(step=k, gap=gap, recon_term=recon, identity_defect=defect,
                    sketch_defect=sk_defect, gap_resolved=bool(gap > noise), noise=noise,
                    true_residual=actual, pre_residual=norm(pre)/den, tau=tau, rho=rho,
                    relative_error=norm(xhat-self.solution)/norm(self.solution),
                    null_component=norm(xhat.reshape(self.shape)[-3:]) if a==3
                    else abs(xhat.mean())*math.sqrt(xhat.size),
                    delta=delta, sigma_min=sv[-1], sigma_max=sv[0], space_dim=Q.shape[1],
                    image_rank=Qb.shape[1], ls_rank=int(ls_rank), image_rcond=rcond_b,
                    space_rcond=rcond_space, eligible=eligible, omega=self.omega, rate=self.rate,
                    polynomial=poly, spectral_envelope=envelope, space_distance=distance,
                    bound_412=b412, bound_421=b421, bound_429=b429,
                    check_412=pass_bound(b412), check_421=pass_bound(b421), check_429=pass_bound(b429))


@torch.inference_mode()
def diagnostic(case, n, d, repeat, steps, rows, eps_b, tolerances, device):
    """A common Arnoldi path for multiple reconstruction tolerances, zero initial guess."""
    if n**d > 8**4 or rows > 1024:
        raise ValueError('Explicit checks restricted to small diagnostics')
    p = build(case, n, d, device)
    a = p['index']
    ref = Reference(p)
    seed = 20268111 + 1000*repeat
    S = make_bounded_sketch('otts_r8', p['shape'], rows, seed+31)
    S.cores = tuple(x.to(device) for x in S.cores)
    S.metadata['device'] = device
    dense_s = matrix(S)
    g = p['power'](p['b'], a)
    f = flat(S.apply(g))
    np.testing.assert_allclose(flat(_dense(g))/ref.den, ref.g/ref.den, atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(f/ref.den, dense_s@ref.g/ref.den, atol=2e-12, rtol=2e-12)
    basis = [g.scaled(1./stable_norm(g))]
    rr = rounding(seed)
    image = power_mpo(p['local'], a+1, p['gate'])
    vectors, images, columns, records = [], [], [], []
    for k in range(1, steps+1):
        v = basis[-1]
        # Direct construction: append column k before any further Arnoldi work.
        wk = flat(apply_operator_chain(S, image, v, 1))
        vk = flat(_dense(v))
        bk = ref.power(vk, a+1)
        col_defect = norm(wk - dense_s@bk)/max(norm(bk), FP)
        if not (col_defect < 5e-10):
            raise ArithmeticError(f'Direct column discrepancy {col_defect}')
        vectors.append(vk)
        images.append(bk)
        columns.append(wk)
        V, B, W = map(np.column_stack, (vectors, images, columns))
        y, _, ls_rank, _ = np.linalg.lstsq(W, f, rcond=None)
        rho = norm(f-W@y)/ref.den
        for eps_x in tolerances:
            # Every offline prefix is a separate potential stopping point.
            # One TT truncation of the entire sum; separate seed from basis and S.
            final = rounding(seed+1000003)
            xhat = final.sum_round(basis, y.tolist(), eps_x)
            result = ref.measure(V, B, y, flat(_dense(xhat)), rho, k, dense_s, W, f, ls_rank)
            records.append(dict(result, case=case, n=n, d=d, index=a, repeat=repeat,
                                seed=seed, eps_b=eps_b, eps_x=eps_x, R=8, s=rows, window=2,
                                column_defect=col_defect, sketch_residual=rho*ref.den/norm(f),
                                basis_rank=max(v.ranks), solution_rank=max(xhat.ranks),
                                basis_fallbacks=rr.stats['natural_fallbacks'],
                                reconstruction_fallbacks=final.stats['natural_fallbacks']))
        if k == steps:
            break
        w = rr.round(p['action'](v), eps_b)
        for vi in basis[-2:]:
            w = rr.sum_round([w, vi], [1., -core.ttn_inner(vi, w)], eps_b)
        h = stable_norm(w)
        if not h > 0:
            raise ArithmeticError(f'Arnoldi breakdown at k={k}, {case}')
        basis.append(w.scaled(1./h))
    return records

