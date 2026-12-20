"""Real TT primitives. Core order is (left, physical indices..., right)."""

import math

import numpy as np
import torch


def _tensor(value):
    if isinstance(value, np.ndarray) and any(s < 0 for s in value.strides):
        value = value.copy()
    t = torch.as_tensor(value) if isinstance(value, (torch.Tensor, np.ndarray)) else None
    if t is None:
        raise TypeError("Use NumPy arrays or strided PyTorch tensors.")
    if t.is_complex() or t.layout != torch.strided or t.device.type not in ("cpu", "cuda"):
        raise TypeError("Use real, strided arrays on CPU or CUDA.")
    t = t.detach().to(dtype=torch.float64)
    if not bool(torch.isfinite(t).all()):
        raise ValueError("Input contains nonfinite entries.")
    return t


def _cores(value, order, name):
    raw = getattr(value, "cores", value)
    if not isinstance(raw, (tuple, list)) or not raw:
        raise ValueError(f"{name} must be a nonempty sequence of TT cores.")
    cores = tuple(_tensor(c) for c in raw)
    bond = 1
    for i, c in enumerate(cores):
        if c.ndim != order or min(c.shape) < 1 or c.shape[0] != bond:
            raise ValueError(f"Invalid shape or left rank in {name} core {i}.")
        bond = c.shape[-1]
    if bond != 1:
        raise ValueError(f"The final right rank of {name} must equal one.")
    return cores


def prepare(A, b):
    """Convert a dense pair to a one-site train, or validate TT cores."""
    dense = isinstance(b, (torch.Tensor, np.ndarray))
    if dense:
        mat, rhs = _tensor(A), _tensor(b)
        if mat.ndim != 2 or rhs.ndim != 1 or not rhs.numel():
            raise ValueError("Dense inputs must have shapes (N, N) and (N,).")
        op = (mat[None, :, :, None],)
        vec = (rhs[None, :, None],)
    else:
        op, vec = _cores(A, 4, "A"), _cores(b, 3, "b")
    if len(op) != len(vec):
        raise ValueError("A and b must have the same number of cores.")
    for i, (a, v) in enumerate(zip(op, vec)):
        if a.shape[1:3] != (v.shape[1], v.shape[1]):
            raise ValueError(f"Incompatible matrix and vector mode sizes at core {i}.")
        if a.device != vec[0].device or v.device != vec[0].device:
            raise ValueError("All inputs must be on one device.")

    def restore(x):
        if dense:
            value = x[0].reshape(-1)
            return value.numpy() if isinstance(b, np.ndarray) else value
        if isinstance(getattr(b, "cores", b)[0], np.ndarray):
            return tuple(c.numpy() for c in x)
        return x

    return op, vec, restore


def scale(x, factor):
    return (factor * x[0],) + x[1:]


def zero_like(x):
    return tuple(c.new_zeros(1, c.shape[1], 1) for c in x)


def matvec(A, x):
    """Exact corewise matrix-vector product, with no truncation."""
    if len(x) == 1:
        return ((A[0][0, :, :, 0] @ x[0][0, :, 0])[None, :, None],)
    return tuple(
        torch.einsum("aijb,cjd->acibd", a, v).reshape(
            a.shape[0] * v.shape[0], a.shape[1], a.shape[3] * v.shape[2]
        )
        for a, v in zip(A, x)
    )


def power_action(A, x, exponent):
    for _ in range(exponent):
        x = matvec(A, x)
    return x


def subtract(x, y):
    """Exact TT direct sum for x - y."""
    if len(x) == 1:
        return (x[0] - y[0],)
    out = [torch.cat((x[0], -y[0]), dim=2)]
    for u, v in zip(x[1:-1], y[1:-1]):
        m, n, r = u.shape
        block = u.new_zeros(m + v.shape[0], n, r + v.shape[2])
        block[:m, :, :r] = u
        block[m:, :, r:] = v
        out.append(block)
    out.append(torch.cat((x[-1], y[-1]), dim=0))
    return tuple(out)


def vector_norm(t):
    """Handle extreme scales without silently treating a nonzero RHS as zero."""
    value = float(torch.linalg.vector_norm(t))
    if value < math.sqrt(torch.finfo(t.dtype).tiny) or not math.isfinite(value):
        largest = float(t.abs().max())
        if largest:
            value = largest * float(torch.linalg.vector_norm(t / largest))
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite vector norm.")
    return value


def norm(x):
    """QR sweep avoids subtracting nearly equal squared norms."""
    c = x[0]
    for v in x[1:]:
        r = torch.linalg.qr(c.flatten(0, 1), mode="r").R
        c = (r @ v.flatten(1)).reshape(r.shape[0], v.shape[1], v.shape[2])
    return vector_norm(c)
