"""Correlation-selected local MGS with one fused TT sum-and-round.

The auxiliary sketch acts on the actual stored direction vectors, not on
their A**(a+1) images used by the outer DGMRES least-squares problem.  The
caller must construct it independently of that outer sketch.  A compact
unit-lower-triangular correction reproduces untruncated sequential MGS in
exact arithmetic; the final compression uses the supplied existing rounder.
No full tensor, physical residual, or global system matrix is formed here.
"""
from __future__ import annotations

import math
import numbers

import numpy as np


def _small_vector(value):
    """Copy a sketch vector; this never expands the physical TT tensor."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    answer = np.array(value, dtype=np.float64, copy=True).reshape(-1)
    if not answer.size or not np.isfinite(answer).all():
        raise ValueError("The selector must return a nonempty finite sketch vector.")
    return answer


def _count(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    if int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


class SelectedFusedOrthogonalizer:
    """Use recent directions plus sketch-correlated old directions.

    ``register`` must be called exactly once for each normalized direction,
    in basis order, after its final TT rounding/normalization.  Registered TT
    objects must subsequently remain unchanged.  ``next_basis`` returns a
    direction but does not register it: the solver registers it only when it
    actually retains that direction.  In ``fixed_fused`` mode, no auxiliary
    sketches are computed and the last ``recent + older`` directions are used.

    ``timer`` exposes ``call(category, callable, *args, **kwargs)``.  All TT
    arithmetic is delegated to ``core`` and the supplied ``rounder``.
    """

    def __init__(self, core, selector_sketch, recent=2, older=2,
                 mode="selected_fused"):
        if mode not in ("selected_fused", "fixed_fused"):
            raise ValueError("mode must be 'selected_fused' or 'fixed_fused'.")
        self.recent = _count(recent, "recent", 1)
        self.older = _count(older, "older", 0)
        self.budget = self.recent + self.older
        if mode == "selected_fused" and not callable(getattr(selector_sketch, "apply", None)):
            raise ValueError("selected_fused requires a selector sketch exposing apply(TT).")
        self.core = core
        self.selector_sketch = selector_sketch
        self.mode = mode
        self._vectors = []
        self._sketches = []
        self._sketch_norms = []
        self._sketch_width = None
        self._gram = {}
        self.stats = dict(registered_vectors=0, registered_sketches=0,
                          query_sketches=0, steps=0, gram_cache_hits=0,
                          gram_cache_misses=0, gram_cache_pairs=0,
                          coefficient_inner_products=0)

    def register(self, v, timer):
        """Cache a sketch of the actual normalized TT saved by the solver."""
        if any(v is previous for previous in self._vectors):
            raise ValueError("A TT direction object may only be registered once.")
        if self.mode == "selected_fused":
            sketch = timer.call("orth_sketch", lambda: _small_vector(self.selector_sketch.apply(v)))
            if self._sketch_width is not None and sketch.size != self._sketch_width:
                raise ValueError("Selector sketch size changed between directions.")
            self._sketch_width = sketch.size
            self._sketches.append(sketch)
            self._sketch_norms.append(float(np.linalg.norm(sketch)))
            self.stats["registered_sketches"] += 1
        self._vectors.append(v)
        self.stats["registered_vectors"] += 1

    def _check_basis(self, basis):
        if not basis:
            raise ValueError("basis must contain at least one registered direction.")
        if len(basis) != len(self._vectors) or any(
                stored is not current for stored, current in zip(self._vectors, basis)):
            raise ValueError("basis must match the registered direction objects in order.")

    def _choose(self, count, query):
        if self.mode == "fixed_fused":
            indices = list(range(max(0, count - self.budget), count))
            return indices, [], indices, [], None
        start = max(0, count - self.recent)
        recent = list(range(start, count))
        query_norm = float(np.linalg.norm(query))
        scores = []
        for i in range(start):
            denominator = self._sketch_norms[i] * query_norm
            score = abs(float(np.dot(self._sketches[i], query))) / denominator if denominator else 0.0
            # Guard only floating point overshoot of a normalized dot product.
            score = float(min(1.0, max(0.0, score)))
            scores.append((i, score))
        # Equal scores select the older index first, reproducibly.
        picked = sorted(scores, key=lambda item: (-item[1], item[0]))[:self.older]
        old = sorted(i for i, _ in picked)
        chosen = sorted(recent + old)
        return chosen, old, recent, scores, query_norm

    def _gram_matrix(self, indices, basis, timer):
        gram = np.eye(len(indices), dtype=np.float64)
        for row, i in enumerate(indices):
            for column in range(row):
                j = indices[column]
                key = (j, i)
                if key in self._gram:
                    value = self._gram[key]
                    self.stats["gram_cache_hits"] += 1
                else:
                    value = float(timer.call("inner", self.core.ttn_inner, basis[j], basis[i]))
                    if not math.isfinite(value):
                        raise FloatingPointError("Nonfinite TT Gram inner product.")
                    self._gram[key] = value
                    self.stats["gram_cache_misses"] += 1
                gram[row, column] = gram[column, row] = value
        self.stats["gram_cache_pairs"] = len(self._gram)
        return gram

    @staticmethod
    def _triangular_coefficients(gram, c):
        # (I + strictly_lower(U.T @ U)) h = U.T @ w0.
        # Forward substitution avoids assuming that U has orthogonal columns.
        h = c.copy()
        for i in range(len(h)):
            h[i] -= np.dot(gram[i, :i], h[:i])
        if not np.isfinite(h).all():
            raise FloatingPointError("Nonfinite compact-MGS coefficients.")
        return h

    def next_basis(self, av, basis, rounder, eps, timer):
        """Return ``(new_direction_or_None, unnormalized_norm, info)``."""
        self._check_basis(basis)
        if not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be finite and positive.")
        w0 = timer.call("round", rounder.round, av, eps)
        query = None
        if self.mode == "selected_fused":
            query = timer.call("orth_sketch", lambda: _small_vector(self.selector_sketch.apply(w0)))
            if query.size != self._sketch_width:
                raise ValueError("Selector query sketch has the wrong size.")
            self.stats["query_sketches"] += 1
        chosen, old, recent, scores, query_norm = timer.call(
            "selection", self._choose, len(basis), query)
        gram = self._gram_matrix(chosen, basis, timer)
        c = np.array([float(timer.call("inner", self.core.ttn_inner, basis[i], w0))
                      for i in chosen], dtype=np.float64)
        self.stats["coefficient_inner_products"] += len(chosen)
        coefficients = timer.call("selection", self._triangular_coefficients, gram, c)
        w = timer.call("round", rounder.sum_round,
                       [w0] + [basis[i] for i in chosen],
                       [1.0] + [-float(value) for value in coefficients], eps)
        wn = float(timer.call("norm", self.core.ttn_norm, w))
        if not math.isfinite(wn):
            raise FloatingPointError("Nonfinite Arnoldi norm.")
        # Same numerical-division safeguard as the comparison solver.
        scale = max(float(timer.call("norm", self.core.ttn_norm, av)), np.finfo(float).tiny)
        if not math.isfinite(scale):
            raise FloatingPointError("Nonfinite operator-image norm.")
        self.stats["steps"] += 1
        chosen_set = set(old)
        info = dict(mode=self.mode, selected_indices=chosen, older_indices=old,
                    recent_indices=recent,
                    older_candidate_scores=[dict(index=i, score=score) for i, score in scores],
                    selected_older_scores=[dict(index=i, score=score) for i, score in scores
                                           if i in chosen_set],
                    query_sketch_norm=query_norm,
                    coefficients=[float(value) for value in coefficients],
                    gram_cache=dict(hits=self.stats["gram_cache_hits"],
                                    misses=self.stats["gram_cache_misses"],
                                    pairs=self.stats["gram_cache_pairs"]),
                    next_direction_norm=wn)
        if wn <= 100.0 * np.finfo(float).eps * scale:
            return None, wn, info
        return w.scaled(1.0 / wn), wn, info
