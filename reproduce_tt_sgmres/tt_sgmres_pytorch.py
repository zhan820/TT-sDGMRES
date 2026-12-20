"""PyTorch/TT reproduction of the main (non-whitened) TT-sGMRES path.

Source: numpi/tt-sgmres, commit 5a895b75682b375479012e719c159b649fa242e5.
The public examples use sequential local orthogonalization, so this port
implements that path.  It includes both random mechanisms of the original:
Khatri--Rao residual sketching and STTA recovery of the final TT sum.

The caller supplies the project's ``tt_core`` module.  No dense tensor is
formed.  This is ordinary sketched GMRES, not Drazin GMRES.  The MATLAB
implementation's nonfunctional restart branch is intentionally omitted.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import torch


@dataclass(frozen=True)
class SGMRESConfig:
    tol: float = 1e-6
    maxit: int = 200
    ktrunc: int = 1
    iap: float = 1e-2
    sketch_rows: Optional[int] = None
    stta_rank: int | Sequence[int] = 12
    stta_oversampling: int = 20
    seed: int = 20260906
    true_check_every: int = 0
    breakdown_rtol: float = 1e-14


@dataclass
class SGMRESResult:
    x: Any
    history: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def _check_config(cfg: SGMRESConfig, shape: Sequence[int]) -> None:
    if len(shape) < 2 or any(int(n) < 1 for n in shape):
        raise ValueError("STTA reproduction requires at least two nonempty TT modes.")
    for name in ("maxit", "ktrunc", "stta_oversampling", "seed", "true_check_every"):
        value = getattr(cfg, name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")
    if cfg.maxit < 1 or cfg.ktrunc < 1 or cfg.stta_oversampling < 0:
        raise ValueError("maxit and ktrunc must be positive; oversampling nonnegative.")
    if cfg.seed < 0 or cfg.true_check_every < 0:
        raise ValueError("seed and true_check_every must be nonnegative.")
    for name in ("tol", "iap", "breakdown_rtol"):
        value = float(getattr(cfg, name))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if cfg.tol == 0 or cfg.iap == 0:
        raise ValueError("tol and iap must be positive.")
    if cfg.sketch_rows is not None:
        if isinstance(cfg.sketch_rows, bool) or not isinstance(cfg.sketch_rows, int):
            raise ValueError("sketch_rows must be an integer.")
        if cfg.sketch_rows < cfg.maxit:
            raise ValueError("sketch_rows must be at least maxit.")


def _target_ranks(shape: Sequence[int], requested: int | Sequence[int]) -> tuple[int, ...]:
    d = len(shape)
    if isinstance(requested, int) and not isinstance(requested, bool):
        if requested < 1:
            raise ValueError("stta_rank must be positive.")
        # A boundary rank greater than the corresponding physical unfolding
        # dimension cannot increase information, and creates singular sketches.
        internal = [min(requested, math.prod(shape[:k]), math.prod(shape[k:]))
                    for k in range(1, d)]
        return (1, *internal, 1)
    try:
        ranks = tuple(requested)
    except TypeError as exc:
        raise ValueError("stta_rank must be an integer or d+1 ranks.") from exc
    if len(ranks) != d + 1 or ranks[0] != 1 or ranks[-1] != 1:
        raise ValueError("Explicit STTA ranks must have d+1 entries and boundary ranks 1.")
    if any(isinstance(r, bool) or not isinstance(r, int) or r < 1 for r in ranks):
        raise ValueError("Every STTA rank must be a positive integer.")
    return ranks


def _gaussian_tt(shape: Sequence[int], ranks: Sequence[int],
                 generator: torch.Generator, device: torch.device) -> list[torch.Tensor]:
    # Matches tt_gaussian.m: independent N(0,1) entries divided by sqrt(core size).
    cores = []
    for k, n in enumerate(shape):
        dims = (ranks[k], int(n), ranks[k + 1])
        cores.append(torch.randn(dims, device=device, dtype=torch.float64,
                                 generator=generator) / math.sqrt(math.prod(dims)))
    return cores


class KhatriRaoSketch:
    """Apply one fixed row-wise Khatri--Rao Gaussian sketch to TT vectors."""

    def __init__(self, shape: Sequence[int], rows: int, generator: torch.Generator,
                 device: torch.device):
        d = len(shape)
        scale = rows ** (-1.0 / (2.0 * d))
        self.factors = [torch.randn((rows, int(n)), device=device,
                                    dtype=torch.float64, generator=generator) * scale
                        for n in shape]
        self.rows = rows

    def apply(self, x: Any) -> torch.Tensor:
        if len(x.cores) != len(self.factors):
            raise ValueError("TT order differs from the Khatri--Rao sketch.")
        state = x.cores[0].new_ones((self.rows, 1))
        for core, factor in zip(x.cores, self.factors):
            if core.shape[1] != factor.shape[1]:
                raise ValueError("TT shape differs from the Khatri--Rao sketch.")
            state = torch.einsum("ma,aib,mi->mb", state, core, factor)
        result = state[:, 0]
        if not bool(torch.isfinite(result).all().item()):
            raise FloatingPointError("Khatri--Rao sketch became nonfinite.")
        return result

    @property
    def storage_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.factors)


@dataclass
class STTAContractions:
    omega: list[torch.Tensor]
    psi: list[torch.Tensor]

    @property
    def storage_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.omega + self.psi)


class STTASketch:
    """Two-sided random TT sketches and linear STTA sum reconstruction."""

    def __init__(self, shape: Sequence[int], target_ranks: Sequence[int],
                 oversampling: int, generator: torch.Generator,
                 device: torch.device, core_module: Any):
        self.shape = tuple(int(n) for n in shape)
        self.y_ranks = tuple(target_ranks)
        self.z_ranks = (1, *(r + oversampling for r in target_ranks[1:-1]), 1)
        self.y = _gaussian_tt(shape, self.y_ranks, generator, device)
        self.z = _gaussian_tt(shape, self.z_ranks, generator, device)
        self.core_module = core_module
        self.samples: list[STTAContractions] = []

    def capture(self, x: Any) -> None:
        if x.shape != self.shape:
            raise ValueError("TT shape differs from the STTA sketch.")
        d = len(self.shape)
        left = [x.cores[0].new_ones((1, 1)) for _ in range(d + 1)]
        right = [x.cores[0].new_ones((1, 1)) for _ in range(d + 1)]
        for k in range(d - 1):
            # left[k+1]: (Y rank at cut k+1) x (X rank at cut k+1)
            left[k + 1] = torch.einsum(
                "ab,aic,bid->cd", left[k], self.y[k], x.cores[k])
        for k in range(d - 1, 0, -1):
            # right[k]: (X rank at cut k) x (Z rank at cut k)
            right[k] = torch.einsum(
                "aib,cid,bd->ac", x.cores[k], self.z[k], right[k + 1])
        omega = [left[k + 1] @ right[k + 1] for k in range(d - 1)]
        psi = [torch.einsum("ab,bic,cd->aid", left[k], x.cores[k], right[k + 1])
               for k in range(d)]
        if any(not bool(torch.isfinite(t).all().item()) for t in omega + psi):
            raise FloatingPointError("STTA contractions became nonfinite.")
        self.samples.append(STTAContractions(omega=omega, psi=psi))

    def recover(self, weights: Sequence[float] | torch.Tensor) -> Any:
        if isinstance(weights, torch.Tensor):
            weights = [float(c.item()) for c in weights.reshape(-1)]
        else:
            weights = [float(c) for c in weights]
        if not weights or len(weights) > len(self.samples):
            raise ValueError("STTA recovery needs one saved sample per coefficient.")
        if any(not math.isfinite(c) for c in weights):
            raise FloatingPointError("STTA coefficients must be finite.")
        d = len(self.shape)
        cores = []
        for k in range(d):
            psi = torch.zeros_like(self.samples[0].psi[k])
            for c, sample in zip(weights, self.samples):
                psi = psi + c * sample.psi[k]
            if k == d - 1:
                cores.append(psi)
                continue
            omega = torch.zeros_like(self.samples[0].omega[k])
            for c, sample in zip(weights, self.samples):
                omega = omega + c * sample.omega[k]
            # MATLAB code discards singular values below 5*eps*sigma_max.
            u, sigma, vh = torch.linalg.svd(omega, full_matrices=False)
            # MATLAB applies both the explicit 5*eps threshold and pinv(S)'s
            # dimension-dependent default threshold.
            cutoff = max(5, *omega.shape) * torch.finfo(sigma.dtype).eps * float(sigma[0].item())
            keep = sigma >= cutoff if cutoff > 0.0 else sigma > 0.0
            safe_sigma = torch.where(keep, sigma, torch.ones_like(sigma))
            inverse = torch.where(keep, 1.0 / safe_sigma, torch.zeros_like(sigma))
            pinv = (vh.T * inverse.unsqueeze(0)) @ u.T
            rows = self.y_ranks[k] * self.shape[k]
            recovered = psi.reshape(rows, self.z_ranks[k + 1]) @ pinv
            cores.append(recovered.reshape(self.y_ranks[k], self.shape[k],
                                           self.y_ranks[k + 1]))
        if any(not bool(torch.isfinite(t).all().item()) for t in cores):
            raise FloatingPointError("STTA reconstruction became nonfinite.")
        return self.core_module.TTN(cores)

    @property
    def storage_bytes(self) -> int:
        probes = sum(t.numel() * t.element_size() for t in self.y + self.z)
        return probes + sum(sample.storage_bytes for sample in self.samples)


def _small_least_squares(matrix: torch.Tensor,
                         rhs: torch.Tensor) -> torch.Tensor:
    # The original uses thin QR and a triangular solve.  Near rank deficiency,
    # use a small SVD rather than returning nonfinite coefficients.
    q, r = torch.linalg.qr(matrix, mode="reduced")
    diagonal = torch.abs(torch.diagonal(r))
    scale = float(torch.linalg.norm(matrix).item())
    threshold = torch.finfo(matrix.dtype).eps * max(matrix.shape) * scale
    if bool(torch.all(diagonal > threshold).item()):
        return torch.linalg.solve_triangular(r, (q.T @ rhs)[:, None],
                                             upper=True)[:, 0]
    u, sigma, vh = torch.linalg.svd(matrix, full_matrices=False)
    cutoff = torch.finfo(matrix.dtype).eps * max(matrix.shape) * float(sigma[0].item())
    keep = sigma > cutoff
    safe_sigma = torch.where(keep, sigma, torch.ones_like(sigma))
    projected = (u.T @ rhs) / safe_sigma
    return vh.T @ torch.where(keep, projected, torch.zeros_like(projected))


def solve_tt_sgmres(
    action: Callable[[Any], Any],
    b: Any,
    *,
    core: Any,
    config: SGMRESConfig = SGMRESConfig(),
    right_preconditioner: Optional[Callable[[Any, float], Any]] = None,
) -> SGMRESResult:
    """Solve by the published TT-sGMRES main path, with honest true checks.

    ``action(x)`` returns A*x as a TTN.  ``right_preconditioner(x, eps)``
    optionally approximates P*x, as in the MATLAB source.  This is one
    unrestarted cycle: the source's outer restart is unreachable in practice.
    The projected stopping residual and actual residual are kept separate.
    """
    _check_config(config, b.shape)
    started = time.perf_counter()
    zero = core.TTN([torch.zeros((1, n, 1), dtype=torch.float64,
                                   device=b.device) for n in b.shape])
    b_norm = core.ttn_norm(b)
    if not math.isfinite(b_norm):
        raise FloatingPointError("Initial right-hand side has nonfinite norm.")
    if b_norm == 0.0:
        elapsed = time.perf_counter() - started
        return SGMRESResult(zero, [], dict(status="zero_rhs", iterations=0,
                                           sketched_relative_residual=0.0,
                                           ordinary_relative_residual=0.0,
                                           ordinary_tolerance_met=True,
                                           eta_DGMRES_transformed=0.0,
                                           solver_seconds=elapsed,
                                           final_verification_seconds=0.0,
                                           total_seconds_including_verification=elapsed,
                                           peak_basis_storage_bytes=0,
                                           persistent_storage_bytes_final=zero.storage * 8,
                                           solution_storage_bytes=zero.storage * 8))

    device = b.device
    generator = torch.Generator(device=device)
    generator.manual_seed(config.seed)
    sketch_rows = config.sketch_rows or 2 * config.maxit
    sketch = KhatriRaoSketch(b.shape, sketch_rows, generator, device)
    target_ranks = _target_ranks(b.shape, config.stta_rank)
    stta = STTASketch(b.shape, target_ranks, config.stta_oversampling,
                      generator, device, core)
    round_eps = config.iap * config.tol
    r0 = core.ttn_round(b, round_eps)  # x0=0 and A is linear.
    r0_norm = core.ttn_norm(r0)
    if not math.isfinite(r0_norm) or r0_norm == 0.0:
        raise FloatingPointError("Initial TT rounding annihilated the nonzero RHS.")
    sb = sketch.apply(r0)
    sb_norm = float(torch.linalg.norm(sb).item())
    if not math.isfinite(sb_norm) or sb_norm == 0.0:
        raise FloatingPointError("Khatri--Rao sketch annihilated the RHS.")
    # Older TT vectors are represented by their STTA samples.  Only the vectors
    # required by the next incomplete orthogonalization remain in memory.
    basis = deque((r0.scaled(1.0 / r0_norm),), maxlen=config.ktrunc)
    stta.capture(basis[0])
    sav: list[torch.Tensor] = []
    history: list[dict[str, Any]] = []
    status = "maximum_iterations"
    latest_weights: Optional[torch.Tensor] = None
    latest_candidate = None
    latest_candidate_step = -1
    ab_norm = None

    def candidate(weights: torch.Tensor) -> Any:
        x = stta.recover(weights)
        if right_preconditioner is not None:
            x = right_preconditioner(x, round_eps)
        return core.ttn_round(x, round_eps)

    def true_metrics(x: Any) -> dict[str, float]:
        nonlocal ab_norm
        residual = core.ttn_axpy(b, action(x), -1.0, eps=None)
        ordinary = core.ttn_norm(residual) / b_norm
        transformed = core.ttn_norm(action(residual))
        if ab_norm is None:
            ab_norm = core.ttn_norm(action(b))
        denominator = core.ttn_norm(x) + ab_norm
        eta = transformed / denominator if denominator else (0.0 if transformed == 0 else math.inf)
        if not math.isfinite(ordinary) or not math.isfinite(eta):
            raise FloatingPointError("True TT residual became nonfinite.")
        return {"ordinary_relative_residual": ordinary,
                "eta_DGMRES_transformed": eta}

    for step in range(1, config.maxit + 1):
        direction = basis[-1]
        if right_preconditioner is not None:
            direction = right_preconditioner(direction, 1e-12)
        raw_w = action(direction)
        # Order is important: source sketches A*v before local round/orthogonalization.
        sav.append(sketch.apply(raw_w))
        w = raw_w
        for offset in range(1, min(config.ktrunc, len(basis)) + 1):
            old = basis[-offset]
            coefficient = core.ttn_inner(old, w)
            w = core.ttn_axpy(w, old, -coefficient, eps=round_eps)
        w_norm = core.ttn_norm(w)
        raw_norm = core.ttn_norm(raw_w)
        if not math.isfinite(w_norm) or not math.isfinite(raw_norm):
            raise FloatingPointError("Arnoldi TT vector has nonfinite norm.")
        breakdown = w_norm <= config.breakdown_rtol * raw_norm

        matrix = torch.stack(sav, dim=1)
        weights = _small_least_squares(matrix, sb)
        latest_weights = weights
        projected = float((torch.linalg.norm(matrix @ weights - sb) / sb_norm).item())
        if not math.isfinite(projected):
            raise FloatingPointError("Sketched least-squares residual became nonfinite.")
        record: dict[str, Any] = {
            "iteration": step,
            "sketched_relative_residual": projected,
            "ordinary_relative_residual": None,
            "eta_DGMRES_transformed": None,
            "basis_count": len(basis),
            "max_basis_rank": max((max(v.ranks, default=1) for v in basis), default=1),
            "basis_storage_bytes": sum(v.storage * 8 for v in basis),
            "sketch_storage_bytes": sketch.storage_bytes + stta.storage_bytes
                                    + sum(t.numel() * t.element_size() for t in sav),
        }
        if config.true_check_every and step % config.true_check_every == 0:
            latest_candidate = candidate(weights)
            latest_candidate_step = step
            record.update(true_metrics(latest_candidate))
        record["elapsed_seconds"] = time.perf_counter() - started
        history.append(record)
        if projected <= config.tol:
            status = "sketched_tolerance"
            break
        if breakdown:
            status = "arnoldi_breakdown"
            break
        if step < config.maxit:
            basis.append(w.scaled(1.0 / w_norm))
            stta.capture(basis[-1])
            # Release loop-local references to discarded TT work vectors before
            # the next matvec; the deque alone would not release these objects.
            del direction, raw_w, w, old

    if latest_weights is None:
        raise RuntimeError("TT-sGMRES produced no least-squares coefficients.")
    x = latest_candidate if latest_candidate_step == len(history) else candidate(latest_weights)
    solver_seconds = time.perf_counter() - started
    verified = (history[-1]["ordinary_relative_residual"] is not None)
    final_metrics = ({key: history[-1][key] for key in
                      ("ordinary_relative_residual", "eta_DGMRES_transformed")}
                     if verified else true_metrics(x))
    verification_seconds = time.perf_counter() - started - solver_seconds
    history[-1].update(final_metrics)
    summary = {
        "status": status,
        "iterations": len(history),
        "sketched_relative_residual": history[-1]["sketched_relative_residual"],
        **final_metrics,
        "ordinary_tolerance_met": final_metrics["ordinary_relative_residual"] <= config.tol,
        "solver_seconds": solver_seconds,
        "final_verification_seconds": verification_seconds,
        "total_seconds_including_verification": solver_seconds + verification_seconds,
        "sketch_rows": sketch_rows,
        "stta_target_ranks": list(target_ranks),
        "ktrunc": config.ktrunc,
        "peak_basis_storage_bytes": max(row["basis_storage_bytes"] for row in history),
        "persistent_storage_bytes_final": history[-1]["basis_storage_bytes"]
                                          + history[-1]["sketch_storage_bytes"]
                                          + x.storage * 8,
        "solution_storage_bytes": x.storage * 8,
    }
    return SGMRESResult(x=x, history=history, summary=summary)
