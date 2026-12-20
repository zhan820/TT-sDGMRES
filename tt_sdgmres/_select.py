"""Sampled sketch-and-select Arnoldi for TT vectors.

Following Güttel and Simunec (doi:10.1137/23M1588007), retain the largest
coefficients of the small least-squares solution without a second fit.
The auxiliary sketch is independent of the residual sketch.
"""

import math

import numpy as np
import torch

from ._tt import scale, vector_norm


class Selector:
    """Cache the auxiliary sketches of the actual, rounded basis vectors."""

    def __init__(self, sketch, candidate_size, budget, seed):
        self.sketch = sketch
        self.candidate_size = candidate_size
        self.budget = budget
        self.seed = seed
        self.selected = []
        self._columns = []
        self._basis = []

    def _apply(self, v):
        column = self.sketch(v).detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        if not torch.isfinite(column).all():
            raise FloatingPointError("Nonfinite auxiliary sketch.")
        return column

    def _append(self, v, column, length):
        if length <= 0 or not math.isfinite(length) or not math.isfinite(1.0 / length):
            raise FloatingPointError("Cannot normalize the auxiliary sketch.")
        v = scale(v, 1.0 / length)
        self._basis.append(v)
        self._columns.append(column / length)
        return v

    def initialize(self, g):
        if self._columns:
            raise ValueError("Use a fresh Selector for each basis.")
        column = self._apply(g)
        return self._append(g, column, vector_norm(column))

    def _select(self, target):
        j, p = len(self._columns), self.candidate_size
        if not p or j <= p:
            indices = list(range(j))
        else:
            # Always include the two most recent directions.
            rng = np.random.default_rng([self.seed, j])
            prefix = rng.permutation(j - 2)[:p - 2]
            indices = sorted(prefix.tolist()) + [j - 2, j - 1]
        samples = torch.stack([self._columns[i] for i in indices], dim=1)
        # The sampled matrix is small. Use the CPU SVD for a minimum-norm
        # solution even if some of its columns are linearly dependent.
        cutoff = max(samples.shape) * torch.finfo(samples.dtype).eps
        coefficients = torch.linalg.lstsq(
            samples, target, driver="gelsd", rcond=cutoff
        ).solution
        if not torch.isfinite(coefficients).all():
            raise FloatingPointError("Nonfinite selection coefficients.")
        top = torch.argsort(coefficients.abs(), descending=True, stable=True)[:self.budget]
        return [indices[i] for i in top.tolist()], coefficients[top]

    def extend(self, av, basis, rounder, eps):
        """Return None on numerical breakdown in the auxiliary sketch."""
        if not basis or len(basis) != len(self._columns) or any(
            v is not cached for v, cached in zip(basis, self._basis)
        ):
            raise ValueError("Basis does not match the cached auxiliary sketches.")
        target = self._apply(av)
        raw = vector_norm(target)
        if raw == 0:
            self.selected.append([])
            return None
        ids, coefficients = self._select(target)
        self.selected.append(ids)
        correction = torch.stack([self._columns[i] for i in ids], dim=1) @ coefficients
        threshold = 100 * torch.finfo(target.dtype).eps * max(raw, vector_norm(correction))
        w = rounder.sum_round(
            [av] + [basis[i] for i in ids], [1.0] + (-coefficients).tolist(), eps
        )
        # Rounding changes the direction, so sketch w itself before scaling.
        actual = self._apply(w)
        length = vector_norm(actual)
        if length <= threshold:
            return None
        return self._append(w, actual, length)
