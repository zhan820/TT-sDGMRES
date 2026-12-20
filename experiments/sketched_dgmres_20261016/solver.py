"""Sketched TT-DGMRES: Krylov(A, A**a r), not GMRES on A**(a+1).

Bucci--Palitta--Robol machinery is reused for the random sketch, local MGS,
and streaming reconstruction. The transformed objective is the DGMRES part.
All physical residual certifications use unrounded TT actions and TT QR norms.
"""
from __future__ import annotations

import math
import sys
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy.linalg
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reproduce_tt_sgmres"))
sys.path.insert(0, str(ROOT / "experiments" / "sgmres_fourway_20261015"))
from tt_sgmres_pytorch import KhatriRaoSketch, _small_least_squares
from source_stta import STTASketch


@dataclass(frozen=True)
class Config:
    index: int = 1
    maxit: int = 200
    sketch_rows: int = 400
    local_window: int = 1
    round_eps: float = 3e-8
    projected_tol: float = 3e-6
    target_eta: float = 1e-7
    stta_rank: int = 50
    oversampling: int = 20
    seed: int = 17
    max_seconds: float = 600.0
    check_every: int = 0

    def validate(self):
        for name in ("index", "maxit", "sketch_rows", "stta_rank"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(name + " must be a positive integer")
        for name in ("local_window", "oversampling", "seed", "check_every"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 0:
                raise ValueError(name + " must be a nonnegative integer")
        if self.sketch_rows < self.maxit + 1:
            raise ValueError("Use at least maxit+1 sketch rows")
        for name in ("projected_tol", "target_eta", "max_seconds"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(name + " must be finite and positive")
        if not 0 <= self.round_eps < 1:
            raise ValueError("round_eps must be in [0,1)")


def solve(core, action, b, cfg, x0=None, project=None, reference=None,
          operator_norm=1.0):
    """Return solution/history/summary. project is an optional target-space guard.

    For Drazin convergence, x0 must have the desired nullspace component and
    index must be at least ind(A). The generic code cannot infer these facts.
    For the symmetric Neumann test, project removes the known constant mode.
    reference is used only in terminal diagnostics, never to choose parameters
    or to stop the iteration. local_window=0 denotes a full-MGS control.
    """
    cfg.validate()
    if not math.isfinite(operator_norm) or operator_norm <= 0:
        raise ValueError("A positive operator norm is required")
    started = time.perf_counter()
    times, counts = defaultdict(float), defaultdict(int)
    history = []

    def measured(key, function, *args, **kwargs):
        t = time.perf_counter()
        value = function(*args, **kwargs)
        times[key] += time.perf_counter() - t
        counts[key] += 1
        return value

    def power(x, exponent, category):
        for _ in range(exponent):
            x = measured(category, action, x)
        return x

    zero = b.scaled(0.0)
    base = zero if x0 is None else x0
    aab = power(b, cfg.index, "initial_A")
    gnorm = measured("norm", core.ttn_norm, aab)
    r0 = b if x0 is None else core.ttn_axpy(b, power(base, 1, "initial_A"), -1, eps=None)
    g = aab if x0 is None else power(r0, cfg.index, "initial_A")
    bnorm = measured("norm", core.ttn_norm, b)
    solution = base
    last_certificate = None
    last_check = -100

    def certificate(x):
        ax = action(x)
        residual = core.ttn_axpy(b, ax, -1.0, eps=None)
        transformed = residual
        for _ in range(cfg.index):
            transformed = action(transformed)
        nz, nx = core.ttn_norm(transformed), core.ttn_norm(x)
        denominator = operator_norm ** (cfg.index + 1) * nx + gnorm
        eta = nz / denominator if denominator > 0 else (0.0 if nz == 0 else math.inf)
        return dict(eta=eta, transformed_relative_residual=nz / gnorm if gnorm else nz,
                    transformed_residual_norm=nz, solution_norm=nx,
                    ordinary_relative_residual=core.ttn_norm(residual) / bnorm if bnorm else 0.0)

    initial_norm = measured("norm", core.ttn_norm, g)
    if initial_norm == 0:
        last_certificate = measured("true_verification", certificate, solution)
        status = "initial_transformed_residual_zero"
        stream = None
        basis = []
        peak_basis_bytes = peak_sketch_bytes = peak_basis_rank = peak_image_rank = 0
    else:
        gen_s = torch.Generator(device=b.device).manual_seed(cfg.seed)
        gen_t = torch.Generator(device=b.device).manual_seed(cfg.seed + 100000)
        sketch = measured("sketch_setup", KhatriRaoSketch, b.shape, cfg.sketch_rows, gen_s, b.device)
        ranks = (1, *((cfg.stta_rank,) * (len(b.shape) - 1)), 1)
        stream = measured("stta_setup", STTASketch, b.shape, ranks, cfg.oversampling, gen_t, b.device, core)
        sg = measured("residual_sketch", sketch.apply, g)
        sgnorm = float(torch.linalg.norm(sg))
        if sgnorm <= 0:
            raise FloatingPointError("Nonzero transformed residual has zero sketch")
        v = measured("initial_round", core.ttn_round, g, cfg.round_eps)
        v = v.scaled(1 / measured("norm", core.ttn_norm, v))
        basis = [] if cfg.local_window == 0 else deque(maxlen=cfg.local_window)
        basis.append(v)
        columns = []
        peak_basis_bytes = peak_sketch_bytes = peak_basis_rank = peak_image_rank = 0
        status = "iteration_limit"

        def reconstruct(weights):
            correction = stream.recover(weights)
            correction = core.ttn_round(correction, cfg.round_eps)
            candidate = correction if x0 is None else core.ttn_axpy(base, correction, 1.0, eps=cfg.round_eps)
            return project(candidate) if project is not None else candidate

        for j in range(cfg.maxit):
            v = basis[-1]
            measured("stta_capture", stream.capture, v)
            # Image used for LS must be sketched BEFORE any TT-round.
            av = power(v, 1, "arnoldi_A")
            image = power(av, cfg.index, "objective_A")
            peak_image_rank = max(peak_image_rank, max(image.ranks))
            columns.append(measured("residual_sketch", sketch.apply, image))
            del image
            t = time.perf_counter()
            matrix = torch.stack(columns, dim=1)
            weights = _small_least_squares(matrix, sg)
            projected = float(torch.linalg.norm(matrix @ weights - sg)) / sgnorm
            times["least_squares"] += time.perf_counter() - t
            counts["least_squares"] += 1
            peak_basis_rank = max(peak_basis_rank, max(v.ranks))
            basis_bytes = sum(t.storage * 8 for t in basis)
            sample_bytes = stream.storage_bytes + sketch.storage_bytes + matrix.numel() * 8
            peak_basis_bytes = max(peak_basis_bytes, basis_bytes)
            peak_sketch_bytes = max(peak_sketch_bytes, sample_bytes)
            row = dict(iteration=j + 1, projected_relative_residual=projected,
                       basis_max_rank=max(v.ranks), basis_bytes=basis_bytes,
                       sketch_and_sample_bytes=sample_bytes,
                       coefficient_norm=float(torch.linalg.norm(weights)), true_eta=None,
                       elapsed_seconds=time.perf_counter() - started)
            history.append(row)
            expired = time.perf_counter() - started >= cfg.max_seconds
            check = (j + 1 == cfg.maxit or expired or
                     (cfg.check_every > 0 and (j + 1) % cfg.check_every == 0) or
                     (projected <= cfg.projected_tol and j - last_check >= 5))
            if check:
                solution = measured("reconstruction", reconstruct, weights)
                last_certificate = measured("true_verification", certificate, solution)
                last_check = j
                row.update(true_eta=last_certificate["eta"],
                           true_transformed_relative_residual=last_certificate["transformed_relative_residual"],
                           solution_max_rank=max(solution.ranks))
                if math.isfinite(last_certificate["eta"]) and last_certificate["eta"] <= cfg.target_eta:
                    status = "true_transformed_target_met"
                    break
            if expired:
                status = "time_limit"
                break
            if j + 1 == cfg.maxit:
                break
            t = time.perf_counter()
            w = av
            for vi in basis:
                hij = core.ttn_inner(vi, w)
                w = core.ttn_axpy(w, vi, -float(hij), eps=cfg.round_eps)
                counts["orthogonalization_projection"] += 1
            wn = core.ttn_norm(w)
            times["orthogonalization_rounding"] += time.perf_counter() - t
            if not math.isfinite(wn):
                raise FloatingPointError("Nonfinite local Arnoldi norm")
            if wn <= 100 * torch.finfo(torch.float64).eps:
                solution = measured("reconstruction", reconstruct, weights)
                last_certificate = measured("true_verification", certificate, solution)
                row["true_eta"] = last_certificate["eta"]
                status = "true_transformed_target_met" if last_certificate["eta"] <= cfg.target_eta else "breakdown_without_convergence"
                break
            basis.append(w.scaled(1 / wn))
            if (j + 1) % 20 == 0:
                print(f"sketched-DGMRES k={j+1} projected={projected:.3e} rank={max(v.ranks)} seconds={time.perf_counter()-started:.3f}", flush=True)

    diagnostic_start = time.perf_counter()
    if last_certificate is None:
        last_certificate = certificate(solution)
    forward_error = None
    if reference is not None:
        forward_error = core.ttn_norm(core.ttn_axpy(solution, reference, -1, eps=None)) / core.ttn_norm(reference)
    leakage = None
    if project is not None:
        clean = project(solution)
        leakage = core.ttn_norm(core.ttn_axpy(solution, clean, -1, eps=None)) / max(core.ttn_norm(solution), 1e-300)
    times["terminal_reference_diagnostics"] += time.perf_counter() - diagnostic_start
    total = time.perf_counter() - started
    summary = dict(method="sketched_TT_DGMRES", config=asdict(cfg), status=status,
                   iterations=len(history), target_met=bool(math.isfinite(last_certificate["eta"]) and last_certificate["eta"] <= cfg.target_eta),
                   **last_certificate, forward_error=forward_error, relative_target_space_leakage=leakage,
                   total_seconds=total, solution_ranks=list(solution.ranks),
                   peak_basis_rank=peak_basis_rank, peak_unrounded_image_rank=peak_image_rank,
                   peak_basis_bytes=peak_basis_bytes, peak_sketch_and_sample_bytes=peak_sketch_bytes,
                   timings=dict(times), counts=dict(counts),
                   memory_note="Component counters, not process RSS; TT basis and STTA samples reported separately")
    return dict(solution=solution, summary=summary, history=history)
