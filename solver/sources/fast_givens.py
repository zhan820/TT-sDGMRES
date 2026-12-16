"""Small FP64 least-squares problem for one index-one DGMRES cycle.

After Arnoldi step k+1 the projected matrix is Hbar_(k+1) @ Hbar_k.
Use a separate H_j**2 solve on Arnoldi breakdown, as in the reference.
"""
import math

import numpy as np


class IncrementalQR:
    """Append one column at a time and defer back substitution to checkpoints."""

    def __init__(self, beta, m):
        self.beta = float(beta)
        self.m = int(m)
        self.k = self.fallbacks = 0
        self._r = np.zeros((m, m), dtype=np.float64)
        self._rhs = np.zeros(m + 2, dtype=np.float64)
        self._rhs[0] = self.beta
        self._rotations = []
        self._inverse = np.zeros_like(self._r)
        self._svd_solution = None

    def _svd(self, h):
        """Match the FP64 rank cutoff used in the original solver."""
        self.fallbacks += 1
        k = self.k
        # Re-form the full small product to match the reference evaluation
        # order. Columnwise products can change rank decisions near the cutoff.
        w = h[:k + 2, :k + 1] @ h[:k + 1, :k]
        rhs = np.zeros(k + 2)
        rhs[0] = self.beta
        u, sigma, vh = np.linalg.svd(w, full_matrices=False)
        keep = sigma > (k + 2) * np.finfo(float).eps * sigma[0]
        self._svd_solution = vh[keep].T @ ((u[:, keep].T @ rhs) / sigma[keep])
        return float(np.linalg.norm(rhs - w @ self._svd_solution))

    def append(self, H, k):
        """Return the minimum residual norm at correction dimension k (1-based)."""
        if k != self.k + 1 or k > self.m:
            raise ValueError("Expected the next correction dimension in this cycle")
        h = np.asarray(H, dtype=np.float64)
        if h.ndim != 2 or h.shape[0] < k + 2 or h.shape[1] < k + 1:
            raise ValueError("Need the Hessenberg entries through Arnoldi step k+1")
        # Previous columns gain a zero last row because H is upper Hessenberg.
        col = h[:k + 2, :k + 1] @ h[:k + 1, k - 1]
        if not np.isfinite(col).all():
            raise ArithmeticError("Nonfinite projected column")
        self.k = k
        if self.fallbacks:
            return self._svd(h)
        for i, c, s in self._rotations:
            a, b = col[i], col[i + 1]
            col[i], col[i + 1] = c*a + s*b, c*b - s*a
        # The product has two subdiagonals. Eliminate the lower one first.
        g = self._rhs
        for i in (k, k - 1):
            a, b = col[i], col[i + 1]
            if b == 0:
                continue
            t = math.hypot(a, b)
            c, s = a/t, b/t
            self._rotations.append((i, c, s))
            col[i], col[i + 1] = t, 0.
            g[i], g[i + 1] = c*g[i] + s*g[i + 1], c*g[i + 1] - s*g[i]
        j = k - 1
        self._r[:k, j] = col[:k]
        # Monitor ||R||_F ||R^-1||_F in O(k^2). The inverse only estimates
        # conditioning. All coefficient solves use triangular substitution.
        scale = np.linalg.norm(self._r[:k, :k])
        root_eps = math.sqrt(np.finfo(float).eps)
        if abs(col[j]) <= max(np.finfo(float).tiny, root_eps * scale):
            return self._svd(h)
        inv = self._inverse
        inv[:j, j] = -(inv[:j, :j] @ col[:j]) / col[j]
        inv[j, j] = 1. / col[j]
        if scale * np.linalg.norm(inv[:k, :k]) >= 1. / root_eps:
            return self._svd(h)
        return math.hypot(g[k], g[k + 1])

    def solve(self):
        """Get the current small least-squares coefficients."""
        if self._svd_solution is not None:
            return self._svd_solution.copy()
        y = self._rhs[:self.k].copy()
        for i in range(self.k - 1, -1, -1):
            y[i] = (y[i] - self._r[i, i + 1:self.k] @ y[i + 1:]) / self._r[i, i]
        return y
