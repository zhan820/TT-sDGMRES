"""Shared CPU/float64 TT arithmetic and adapters to the existing implementations.

No full tensor or global matrix is assembled by this module. Operator powers
are exact MPO products, subject to an explicit allocation budget.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

if sys.platform == "win32":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")

ROOT = Path(__file__).resolve().parents[2]
CORE_PATH = Path(os.environ.get(
    "TT_CORE_DIR", str(ROOT/"pytorch_version")))
if str(CORE_PATH) not in sys.path:
    sys.path.insert(0, str(CORE_PATH))


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    if not Path(path).is_file():
        raise FileNotFoundError(f"Required existing TT implementation not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


import numpy as np
import scipy.linalg as la
import torch

core = _load("five_case_tt_core", CORE_PATH / "tt_core.py")
core.configure_tt("cpu", dtype=torch.float64)
torch.set_num_threads(int(os.environ.get("TT_THREADS", "1")))
_bounded = _load("five_case_bounded_sketches", ROOT / "experiments/sketch_scaling_20261018/bounded_sketches.py")
_fused = _load("five_case_fused_sketch", ROOT / "experiments/ttstack_paper_sync_20261018/fused_sketch.py")
_adaptive = _load("five_case_oversampled_round", ROOT / "experiments/preventive_stability_20261021/oversampled_round.py")
apply_operator_chain = _fused.apply_operator_chain
tt_norm = core.ttn_norm


def sum_tt(vectors, weights=None):
    """Exact formal TT sum; no SVD truncation or dense expansion."""
    vectors = list(vectors)
    if not vectors:
        raise ValueError("At least one TT summand is required")
    weights = [1.0] * len(vectors) if weights is None else list(weights)
    if len(weights) != len(vectors):
        raise ValueError("Weights and summands must have matching lengths")
    return core.ttn_linear_combination(vectors, weights)


def canonicalize(x):
    """Two reduced QR sweeps, with no tolerance-dependent rank truncation."""
    return core._ttn_compact_qr(x)


def normalize(x):
    nrm = float(tt_norm(x))
    if not np.isfinite(nrm) or nrm <= 0:
        raise ValueError("Cannot normalize a zero or nonfinite TT vector")
    return x.scaled(1.0 / nrm)


def apply_mpo(cores, x):
    """Exact MPO-vector product; layouts (h,i,j,k) and (r,j,s)."""
    if len(cores) != x.d:
        raise ValueError("Operator and vector must have the same order")
    result = []
    for h, g in zip(cores, x.cores):
        if h.shape[2] != g.shape[1]:
            raise ValueError("MPO and vector physical dimensions disagree")
        result.append(torch.einsum("aijb,cjd->acibd", h, g).reshape(
            h.shape[0] * g.shape[0], h.shape[1], h.shape[3] * g.shape[2]))
    return core.TTN(result)


def mpo_multiply(a, b):
    if len(a) != len(b):
        raise ValueError("MPO orders disagree")
    return tuple(torch.einsum("aijb,cjkd->acikbd", x, y).reshape(
        x.shape[0] * y.shape[0], x.shape[1], y.shape[2], x.shape[3] * y.shape[3])
        for x, y in zip(a, b))


def mpo_power(cores, exponent, budget=256 * 1024**2):
    """Form an exact MPO power if product cores and their predecessor fit.

    The budget guards explicit resident product cores, not BLAS internals.
    No operator compression is silently introduced when the budget is exceeded.
    """
    exponent = int(exponent)
    if exponent < 0:
        raise ValueError("Exponent must be nonnegative")
    if exponent == 0:
        return tuple(torch.eye(h.shape[1], dtype=h.dtype, device=h.device)
                     .reshape(1, h.shape[1], h.shape[1], 1) for h in cores)
    for p in range(2, exponent + 1):
        needed = sum((h.shape[0]**p * h.shape[3]**p
                      + h.shape[0]**(p-1) * h.shape[3]**(p-1))
                     * h.shape[1] * h.shape[2] * h.element_size() for h in cores)
        if needed > int(budget):
            raise MemoryError(f"Exact MPO power needs about {needed} core bytes; budget={budget}")
    result = tuple(cores)
    for _ in range(1, exponent):
        result = mpo_multiply(cores, result)
    return result


def mpo_norm(cores):
    """Frobenius norm via TT QR, not a spectral-norm estimate."""
    flattened = core.TTN([h.reshape(h.shape[0], h.shape[1] * h.shape[2], h.shape[3])
                          for h in cores])
    return float(tt_norm(flattened))


def make_sketch(shape, rows, seed, block_rank=8, max_workspace_bytes=64 * 1024**2):
    return _bounded.make_bounded_sketch("otts", shape, int(rows), int(seed),
        block_rank=int(block_rank), max_workspace_bytes=int(max_workspace_bytes))


def effective_rank_cap(config=None, kind="deterministic"):
    """The common vector cap applies to all methods, including adaptive ones."""
    config = {} if config is None else config
    limits = [config.get("max_tt_rank", 1000)]
    if kind == "adaptive":
        limits.append(config.get("adaptive_max_rank"))
    valid = []
    for limit in limits:
        if limit is None:
            continue
        if isinstance(limit, bool) or not np.isfinite(limit) or int(limit) != limit or int(limit) < 1:
            raise ValueError("TT rank caps must be positive integers or None")
        valid.append(int(limit))
    return min(valid) if valid else None


def make_rounder(kind, seed, config=None):
    from .rank_capped_rounding import CappedDeterministicRounder, CappedAdaptiveKRPRounder
    config = {} if config is None else config
    if kind == "deterministic":
        return CappedDeterministicRounder(core, max_rank=effective_rank_cap(config, kind))
    if kind != "adaptive":
        raise ValueError(f"Unknown rounder: {kind}")
    return CappedAdaptiveKRPRounder(
        core, int(seed), initial_block=int(config.get("initial_block", 8)),
        increment=int(config.get("increment", 8)),
        validation_samples=int(config.get("validation_samples", 16)),
        max_rank=effective_rank_cap(config, kind),
        safety_factor=float(config.get("safety_factor", 0.5)),
        oversample_small_cap=True)
