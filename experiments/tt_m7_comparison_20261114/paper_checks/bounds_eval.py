"""Offline FP64 diagnostics for Figs. 5.10 and 5.11 of the Chinese manuscript.

Only Algorithm 3.1 (recurrence columns), x0=0, one non-broken cycle.
Give the actual coefficients and reconstructed TT solution, expanded to vectors.
Reference conventions: Sidi (2001), PDF p. 7, (4.5)-(4.7), Dolgov (2013),
PDF p. 9, (4.1) and Thm. 4.1.  The sketched bounds use manuscript Ch. 4.

Do not include any of this in the solver timer.  No dense N by N matrix or
explicit sketch is required. All returned norms of residuals, bounds and gap
components are divided by ||g||. In particular rho = ||Sg - W y|| / ||g||.
The field sketch_residual uses ||Sg|| as its denominator instead.  Unavailable
estimates are None, never zeros substituted for failed hypotheses.
"""

from math import comb, isfinite, sqrt

import numpy as np


_EPS = np.finfo(np.float64).eps
_norm = np.linalg.norm


def _array(z):
    if np.iscomplexobj(z):
        raise TypeError("The offline suite uses real double precision.")
    z = np.asarray(z, dtype=np.float64)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite input to offline bound diagnostics.")
    return z


def _rank(s, shape):
    return int(np.count_nonzero(s > _EPS * max(shape) * s[0])) if s.size else 0


def _embedding(Q, SQ, powers):
    """Singular values of S on range[beta*q1, Q@powers], eq. (4.18).

    Work in orthonormal coordinates of Q. This avoids normal equations and
    dividing by the tiny last residual when g nearly belongs to range(Q@powers).
    """
    _, sig, Vt = np.linalg.svd(Q, full_matrices=False)
    rank = _rank(sig, Q.shape)
    if rank == 0:
        return None, 0, 0
    Uhat = (SQ @ Vt[:rank].T) / sig[:rank]
    R = sig[:rank, None] * Vt[:rank]
    data = np.column_stack((R[:, 0], R @ powers))
    scales = _norm(data, axis=0)
    data /= np.where(scales > 0, scales, 1.)
    left, s, _ = np.linalg.svd(data, full_matrices=False)
    dim = _rank(s, data.shape)
    # Reject unresolved dependencies if the measured sketched columns cannot
    # be reproduced in the retained numerical subspace.
    obs = np.column_stack((SQ[:, 0], SQ @ powers))
    obs /= np.where(scales > 0, scales, 1.)
    sketch = Uhat @ left[:, :dim]
    if _norm(obs - sketch @ (left[:, :dim].T @ data)) > 1e-9 * max(1, _norm(obs)):
        return None, rank, dim
    sv = np.linalg.svd(sketch, compute_uv=False)
    # An s by dim matrix with dim > s has missing zero singular values.
    distortion = max(float(sv[0] ** 2 - 1), 1. if sv.size < dim else float(1 - sv[-1] ** 2))
    return distortion, rank, dim


def _polynomial_terms(apply, a, k, q1, H, F, omega, contraction):
    """First two terms in (4.27), before multiplying by 1/sqrt(1-delta²).

    Evaluate (4.26) in factored form. For a partial polynomial t, h is its
    Hessenberg coordinate vector and err = t(A)q1 - Q h.  Multiplication
    by A gives err_new = A err + F h, from (4.3). After k factors I-omega*A
    the norm of err equals the normalized double sum in (4.27). This avoids
    cancellation in the large alternating binomial coefficients c_j.
    """
    coord = np.zeros(H.shape[0])
    coord[0] = 1.
    err = np.zeros_like(q1)
    vec = q1.copy()
    weighted = coord.copy()
    weighted_err = err.copy()
    total = _norm(vec)
    for h in range(1, a + 1):
        err = omega * (apply(err) + F @ coord[:-1])
        coord = omega * (H @ coord[:-1])
        vec = omega * apply(vec)
        coef = comb(k + h - 1, h)
        weighted += coef * coord
        weighted_err += coef * err
        total += coef * _norm(vec)
    for _ in range(k):
        weighted_err -= omega * (apply(weighted_err) + F @ weighted[:-1])
        weighted -= omega * (H @ weighted[:-1])
    return float(contraction ** k * total), float(_norm(weighted_err))


def evaluate_bounds(A, a, k, Q, H, SQ, g, Sg, y, x, omega=None, contraction=None):
    """Evaluate the bounds at correction k after k+a Arnoldi steps.

    A is a real linear map on vectors and blocks of column vectors. Q, H, SQ
    contain at least k+a+1, k+a, k+a+1 columns. H includes the subdiagonal.
    g=A^a b. Q[:,0]=g/||g||. Sg and SQ use the same S.  y has k entries.
    x is the actual reconstructed iterate, including all reconstruction errors.
    Pass a proven bound contraction on ||(I-omega*A)|range(A^a)|| for the
    specified omega. The caller establishes the spectral interval analytically.
    """
    if not isinstance(a, (int, np.integer)) or not isinstance(k, (int, np.integer)):
        raise TypeError("Integer index and correction count required.")
    a, k = int(a), int(k)
    if a < 0 or k < 1:
        raise ValueError("Need a >= 0 and k >= 1.")
    nsteps = k + a
    width = nsteps + 1
    g, Sg, y, x = (_array(v).reshape(-1) for v in (g, Sg, y, x))
    Q, SQ = (_array(v[:, :width]) for v in (Q, SQ))
    H = _array(H[:width, :nsteps])
    if (Q.shape != (g.size, width) or SQ.shape != (Sg.size, width)
            or H.shape != (width, nsteps) or x.shape != g.shape
            or y.size != k or not Sg.size or not g.size):
        raise ValueError("Incompatible dimensions for k+a steps.")
    if np.any(np.tril(H, -2) != 0):
        raise ValueError("H must have upper Hessenberg structure.")
    beta = float(_norm(g))
    sketch_norm = float(_norm(Sg))
    if not beta:
        raise ValueError("A^a b = 0 gives no nontrivial correction for x0=0.")
    if (_norm(g / beta - Q[:, 0]) > 1e-10
            or _norm(Sg / beta - SQ[:, 0]) > 1e-10 * max(1., sketch_norm / beta)):
        raise ValueError("Algorithm 3.1 requires q1=g/||g|| and the same S for Sg and SQ.")

    def apply(v):
        z = _array(A(v))
        if z.shape != v.shape:
            raise ValueError("A must preserve vector and multi-column input shapes.")
        return z

    def power(v):
        for _ in range(a + 1):
            v = apply(v)
        return v

    # (4.5)-(4.7): form the two residual vectors independently.
    powers = H[:k+1, :k]
    for j in range(k + 1, width):
        powers = H[:j+1, :j] @ powers
    B = Q @ powers
    W = SQ @ powers
    E = power(Q[:, :k]) - B
    d = x - Q[:, :k] @ y
    reconstructed = power(d)
    propagated = E @ y
    combined = propagated + reconstructed
    actual = g - power(x)
    model = g - B @ y
    difference = actual - model
    rho = float(_norm(Sg - W @ y))
    tau = float(_norm(g - B @ np.linalg.lstsq(B, g, rcond=None)[0]))
    sigma = np.linalg.svd(W, compute_uv=False)
    rank = _rank(sigma, W.shape)
    full_rank = rank == k
    unbroken = bool(np.all(np.diag(H, -1) != 0))
    # Check the actual iterate against the least-squares projection. A small
    # gradient alone can miss a large error along a weak singular direction.
    y_ref = np.linalg.lstsq(W, Sg, rcond=None)[0]
    ls_defect = float(_norm(W @ (y - y_ref)) / beta)
    ls_ok = ls_defect <= 1024 * _EPS * (sketch_norm + sigma[0] * _norm(y)) / beta
    # Flag differences at the level of local arithmetic noise. This is a
    # plotting diagnostic, not a theoretical term added to any of the bounds.
    noise = 16 * _EPS * (1. + (_norm(B, axis=0) @ np.abs(y)) / beta)
    closure = _norm(difference + combined) / beta
    gap_resolved = _norm(difference) / beta > max(noise, 10 * closure)
    delta, rankQ, dim = _embedding(Q, SQ, powers)
    embedded = delta is not None and delta < 1.
    qr_ok = bool(full_rank and ls_ok and unbroken)
    true_ok = bool(embedded and ls_ok and unbroken)
    omega = None if omega is None else float(omega)
    contraction = None if contraction is None else float(contraction)
    if any(v is not None and not isfinite(v) for v in (omega, contraction)):
        raise ValueError("Use finite spectral constants or omit them.")
    decay_ok = bool(true_ok and omega and contraction is not None and 0 <= contraction < 1)
    out = dict(
        k=k, a=a, beta=beta, unbroken=unbroken, rank_W=rank,
        rank_Q=rankQ, dim_U=dim, delta=delta, embedding_ok=embedded,
        ls_defect=ls_defect, ls_ok=bool(ls_ok), qr_ok=qr_ok,
        true_bound_ok=true_ok, decay_ok=decay_ok,
        omega=omega, contraction=contraction,
        rho=rho / beta, tau=tau / beta,
        sketch_residual=rho / sketch_norm if sketch_norm else None,
        true_residual=_norm(actual) / beta, model_residual=_norm(model) / beta,
        gap=_norm(difference) / beta, gap_basis=_norm(propagated) / beta,
        gap_reconstruction=_norm(reconstructed) / beta,
        gap_combined=_norm(combined) / beta,
        identity_error=closure, roundoff_scale=noise, gap_resolved=bool(gap_resolved),
        gap_qr=None, gap_column=None, gap_sigma=None, true_bound=None,
        model_joint=None, model_rho=None, model_tau=None,
        decay_polynomial=None, decay_truncation=None, decay_bound=None,
    )
    if qr_ok:
        # (4.14), unpivoted. Compute residual norm drops from projections,
        # never by subtracting nearly equal squared residual norms.
        Z, R = np.linalg.qr(W, mode="reduced")
        Rinv = np.linalg.solve(R, np.eye(k))
        drops = np.abs(Z.T @ Sg)
        tails = np.cumsum((drops[::-1]) ** 2)[::-1]
        col = _norm(E, axis=0)
        add = out["gap_reconstruction"]
        out["gap_qr"] = (_norm(E @ Rinv, axis=0) @ drops) / beta + add
        out["gap_column"] = (col * _norm(Rinv, axis=1)) @ np.sqrt(tails) / beta + add
        out["gap_sigma"] = col @ np.sqrt(tails + rho ** 2) / sigma[-1] / beta + add
    if true_ok:
        scale = sqrt((1. - delta) * (1. + delta))
        if tau == 0. and rho == 0.:
            out["model_joint"] = 0.
        elif tau / beta > noise and sqrt(1. - delta) - 1e-10 <= rho / tau <= sqrt(1. + delta) + 1e-10:
            out["model_joint"] = rho * sqrt(max(0., 2. - (rho / tau) ** 2)) / (scale * beta)
        out["model_rho"] = rho / (sqrt(1. - delta) * beta)
        out["model_tau"] = tau / (scale * beta)
        # If tiny residuals make the quotient in (4.20) unresolved, do not
        # report a spurious zero numerator as a certified bound.
        out["true_bound_ok"] = out["model_joint"] is not None
        if out["true_bound_ok"]:
            out["true_bound"] = out["model_joint"] + out["gap_combined"]
        if decay_ok:
            F = apply(Q[:, :-1]) - Q @ H
            first, second = _polynomial_terms(apply, a, k, g / beta, H, F, omega, contraction)
            out["decay_polynomial"] = first / scale
            out["decay_truncation"] = second / scale
            out["decay_bound"] = (first + second) / scale + out["gap_combined"]
    return {name: float(value) if isinstance(value, np.floating) else value
            for name, value in out.items()}
