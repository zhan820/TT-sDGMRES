"""Budgeted true-TT selective MGS; no auxiliary sketches or fused projections."""
from __future__ import annotations

import math
import time
import numpy as np


class Orthogonalizer:
    def __init__(self, solver, mode, threshold=0.1):
        if mode not in ("ell1", "selective"):
            raise ValueError(mode)
        if not 0 < threshold < 1:
            raise ValueError("threshold must be in (0,1)")
        self.solver, self.core = solver, solver.core
        self.mode, self.threshold = mode, float(threshold)
        self.original = solver._next_basis
        self.steps, self.basis = [], []

    def __call__(self, av, basis, rounder, eps, window, timer):
        started = time.perf_counter()
        before = dict(timer.times)
        before_counts = dict(timer.counts)
        info = dict(k=len(basis), old_selected=[], old_corrected=[], repair_index=None)
        if self.mode == "ell1":
            # Use the original function exactly, including random draws and norms.
            answer, wn = self.original(av, basis, rounder, eps, 1, timer)
            info["corrections"] = 1
        else:
            answer, wn = self._selected(av, basis, rounder, eps, timer, info)
        info.update(seconds=time.perf_counter() - started,
                    next_norm=float(wn),
                    timings={key: float(value - before.get(key, 0.0))
                             for key, value in timer.times.items()},
                    counts={key: int(value - before_counts.get(key, 0))
                            for key, value in timer.counts.items()})
        self.steps.append(info)
        self.basis = list(basis) + ([] if answer is None else [answer])
        return answer, wn

    def _selected(self, av, basis, rounder, eps, timer, info):
        c = self.core
        w = timer.call("round", rounder.round, av, eps)
        latest = len(basis) - 1
        h = float(timer.call("inner", c.ttn_inner, basis[latest], w))
        w = timer.call("round", rounder.sum_round, [w, basis[latest]], [1.0, -h], eps)
        info["corrections"] = 1
        touched = [latest]
        wn = float(timer.call("norm", c.ttn_norm, w))
        if not math.isfinite(wn):
            raise FloatingPointError("Nonfinite candidate norm")
        if wn > 0:
            screen_started = time.perf_counter()
            scores = [(i, abs(float(timer.call("inner", c.ttn_inner, vi, w))) / wn)
                      for i, vi in enumerate(basis[:-1])]
            picked = sorted((pair for pair in scores if pair[1] > self.threshold),
                            key=lambda pair: (-pair[1], pair[0]))[:2]
            info["screen_seconds"] = time.perf_counter() - screen_started
            info["screen_dots"] = len(scores)
            info["old_selected"] = [i + 1 for i, _ in picked]
            info["max_old_correlation"] = max((v for _, v in scores), default=0.0)
            for i, _ in picked:
                # Refresh from the actual vector after preceding rounding.
                if wn <= 0:
                    break
                h = float(timer.call("inner", c.ttn_inner, basis[i], w))
                if abs(h) / wn <= self.threshold:
                    continue
                w = timer.call("round", rounder.sum_round, [w, basis[i]], [1.0, -h], eps)
                info["corrections"] += 1
                info["old_corrected"].append(i + 1)
                touched.append(i)
                wn = float(timer.call("norm", c.ttn_norm, w))
            if wn > 0:
                local = [(i, float(timer.call("inner", c.ttn_inner, basis[i], w)))
                         for i in touched]
                i, h = max(local, key=lambda pair: abs(pair[1]))
                if abs(h) / wn > self.threshold:
                    w = timer.call("round", rounder.sum_round, [w, basis[i]], [1.0, -h], eps)
                    info["corrections"] += 1
                    info["repair_index"] = i + 1
                    wn = float(timer.call("norm", c.ttn_norm, w))
        else:
            info.update(screen_seconds=0.0, screen_dots=0, max_old_correlation=0.0)
        if not math.isfinite(wn):
            raise FloatingPointError("Nonfinite final candidate norm")
        scale = max(float(timer.call("norm", c.ttn_norm, av)), np.finfo(float).tiny)
        if wn <= 100.0 * np.finfo(float).eps * scale:
            return None, wn
        return w.scaled(1.0 / wn), wn
