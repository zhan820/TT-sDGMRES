"""Independent FP64 MAC stencil and solution checks in physical [field,y,x] order.

The last column of u and last row of v store decoupled padding equations.
The remaining entries follow Zhou and Wei (2006), pp. 476–478, Eq. (3)
and Table 1.  The constant pressure mode is in the third field.
"""
import math

import torch


def _check(n, nu):
    if not isinstance(n, int) or n < 2:
        raise ValueError("Expected a square grid with n >= 2")
    if not math.isfinite(nu) or nu <= 0:
        raise ValueError("Viscosity must be finite and positive")


def _fields(x, nu):
    if x.ndim != 3 or x.shape[0] != 3 or x.shape[1] != x.shape[2] or x.is_complex():
        raise ValueError("Expected a real tensor with shape (3, n, n)")
    _check(x.shape[-1], nu)
    return x.to(dtype=torch.float64)


def _momentum(out, vel, diffusion, n):
    # Constant wind (1,2). Each pair of neighboring velocities contributes
    # a symmetric diffusion coefficient and opposite transport coefficients.
    torch.mul(vel, 4.0 * diffusion, out=out)
    out[:, :-1].add_(vel[:, 1:], alpha=-diffusion + 0.5 * n)
    out[:, 1:].add_(vel[:, :-1], alpha=-diffusion - 0.5 * n)
    out[:-1, :].add_(vel[1:, :], alpha=-diffusion + n)
    out[1:, :].add_(vel[:-1, :], alpha=-diffusion - n)


@torch.no_grad()
def stencil(x, nu=1.0):
    """Apply the unscaled, padded MAC Oseen matrix without forming a matrix."""
    x = _fields(x, nu)
    n = x.shape[-1]
    diffusion = float(nu) * n**2
    u, v, p = x[0, :, :-1], x[1, :-1, :], x[2]
    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    yu, yv, yp = y[0, :, :-1], y[1, :-1, :], y[2]
    _momentum(yu, u, diffusion, n)
    _momentum(yv, v, diffusion, n)
    # Odd tangential ghost velocities for diffusion. The normal boundary
    # velocities are prescribed as zero, irrespective of the padded values.
    yu[0, :].add_(u[0, :], alpha=diffusion)
    yu[-1, :].add_(u[-1, :], alpha=diffusion)
    yv[:, 0].add_(v[:, 0], alpha=diffusion)
    yv[:, -1].add_(v[:, -1], alpha=diffusion)

    # B^T p and B(u,v), with B the negative divergence.
    yu.add_(p[:, 1:] - p[:, :-1], alpha=n)
    yv.add_(p[1:, :] - p[:-1, :], alpha=n)
    yp.zero_()
    yp[:, :-1].sub_(u, alpha=n)
    yp[:, 1:].add_(u, alpha=n)
    yp[:-1, :].sub_(v, alpha=n)
    yp[1:, :].add_(v, alpha=n)

    torch.mul(x[0, :, -1], 4.0 * diffusion, out=y[0, :, -1])
    torch.mul(x[1, -1, :], 4.0 * diffusion, out=y[1, -1, :])
    return y


@torch.no_grad()
def target(n, device, nu=1.0):
    """Return the manufactured Drazin solution, inconsistent RHS, and unit null vector."""
    _check(n, nu)
    exact = torch.zeros((3, n, n), dtype=torch.float64, device=device)
    exact[0, -1, -2] = 1.0
    exact[1, -2, -1] = 1.0
    z = torch.zeros_like(exact)
    z[2].fill_(1.0 / n)
    b = stencil(exact, nu)
    b[2].add_(torch.linalg.vector_norm(b) * (0.01 / n))
    return exact, b, z


def _physical_norm_(v):
    """Remove padding from an expendable work array and take its 2-norm."""
    v[0, :, -1].zero_()
    v[1, -1, :].zero_()
    return torch.linalg.vector_norm(v)


@torch.no_grad()
def audit(x, nu=1.0):
    """Check a candidate independently of all TT kernels and return JSON scalars.

    Both null and padding errors are relative to the norm of the physical
    solution. The physical solution error includes any constant pressure drift.
    """
    x = _fields(x, nu)
    n = x.shape[-1]
    exact, b, z = target(n, x.device, nu)
    norm = torch.linalg.vector_norm
    null_check = norm(stencil(z, nu))
    pressure = torch.abs(torch.sum(x[2]) / n)
    del z
    scale = norm(exact)
    padding = torch.hypot(norm(x[0, :, -1]), norm(x[1, -1, :]))
    rhs_norm = norm(b)
    ab_norm = norm(stencil(b, nu))
    consistent = stencil(exact, nu)
    base_norm = norm(consistent)
    perturbation = consistent.neg_().add_(b)
    rhs_perturbation = norm(perturbation) / base_norm
    rhs_check = norm(stencil(perturbation, nu)) / ab_norm
    del consistent, perturbation

    err = exact.sub_(x)
    error2 = _physical_norm_(err) / scale
    error_inf = norm(err, ord=math.inf)  # The exact maximum norm is one.
    del exact, err
    b.sub_(stencil(x, nu))
    g = stencil(b, nu)
    augmented = norm(g) / ab_norm
    residual = _physical_norm_(g) / ab_norm
    return dict(residual=float(residual), augmented_residual=float(augmented),
                error2=float(error2), error_inf=float(error_inf),
                pressure_null_relative=float(pressure / scale),
                padding_relative=float(padding / scale),
                rhs_perturbation=float(rhs_perturbation), rhs_check=float(rhs_check),
                rhs_norm=float(rhs_norm), transformed_rhs_norm=float(ab_norm),
                null_check=float(null_check))
