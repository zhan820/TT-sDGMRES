"""Shared-map STTA sampling for local sums and stored-basis reconstruction.

No deterministic or randomized rounding is hidden in this module.  The caller
decides whether to post-round a recovered TT tensor.  All samples use the same
two random TT maps, and recovery keeps the source MATLAB multiplication order.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Sequence

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reproduce_tt_sgmres"))
sys.path.insert(0, str(ROOT / "experiments" / "sgmres_fourway_20261015"))
from source_stta import STTASketch as _SourceSTTASketch
from tt_sgmres_pytorch import STTAContractions


class STTAStore(_SourceSTTASketch):
    """Fixed STTA maps with persistent and temporary sampling paths.

    ``capture(v)`` returns the zero-based persistent sample index.
    ``recover(weights)`` combines the first ``len(weights)`` saved samples.
    ``local_sum(tensors, weights, saved_indices)`` combines temporary and saved
    samples without adding any persistent sample.  An index of ``None`` samples
    the corresponding tensor; an integer reuses that saved sample instead.
    An integer target rank is used on every internal bond, without dimension
    clipping, matching the preceding source-associated reproduction.
    """

    def __init__(self, shape: Sequence[int], rank: int | Sequence[int],
                 oversampling: int, seed: int, core: Any,
                 device: torch.device | str = "cpu"):
        shape = tuple(int(n) for n in shape)
        if len(shape) < 2 or any(n < 1 for n in shape):
            raise ValueError("STTA requires at least two positive mode sizes.")
        if isinstance(rank, int) and not isinstance(rank, bool):
            ranks = (1, *((rank,) * (len(shape) - 1)), 1)
        else:
            ranks = tuple(rank)
        if (len(ranks) != len(shape) + 1 or ranks[0] != 1 or ranks[-1] != 1
                or any(isinstance(r, bool) or not isinstance(r, int) or r < 1
                       for r in ranks)):
            raise ValueError("STTA ranks must be positive with boundary ranks 1.")
        if (isinstance(oversampling, bool) or not isinstance(oversampling, int)
                or oversampling < 0):
            raise ValueError("oversampling must be a nonnegative integer.")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer.")
        device = torch.device(device)
        generator = torch.Generator(device=device).manual_seed(seed)
        super().__init__(shape, ranks, oversampling, generator, device, core)

    def sample(self, x: Any) -> STTAContractions:
        """Contract a tensor against the fixed maps without saving the result."""
        if tuple(x.shape) != self.shape:
            raise ValueError("TT shape differs from the STTA maps.")
        d = len(self.shape)
        left = [x.cores[0].new_ones((1, 1)) for _ in range(d + 1)]
        right = [x.cores[0].new_ones((1, 1)) for _ in range(d + 1)]
        for k in range(d - 1):
            left[k + 1] = torch.einsum(
                "ab,aic,bid->cd", left[k], self.y[k], x.cores[k])
        for k in range(d - 1, 0, -1):
            right[k] = torch.einsum(
                "aib,cid,bd->ac", x.cores[k], self.z[k], right[k + 1])
        omega = [left[k + 1] @ right[k + 1] for k in range(d - 1)]
        psi = [torch.einsum("ab,bic,cd->aid", left[k], x.cores[k], right[k + 1])
               for k in range(d)]
        if any(not bool(torch.isfinite(t).all().item()) for t in omega + psi):
            raise FloatingPointError("STTA contractions became nonfinite.")
        return STTAContractions(omega=omega, psi=psi)

    def capture(self, x: Any) -> int:
        """Save one basis sample and return its reusable zero-based index."""
        self.samples.append(self.sample(x))
        return len(self.samples) - 1

    @staticmethod
    def _coefficients(weights: Sequence[float] | torch.Tensor) -> list[float]:
        if isinstance(weights, torch.Tensor):
            values = [float(c.item()) for c in weights.reshape(-1)]
        else:
            values = [float(c) for c in weights]
        if not values:
            raise ValueError("STTA reconstruction needs at least one coefficient.")
        if any(not math.isfinite(c) for c in values):
            raise FloatingPointError("STTA coefficients must be finite.")
        return values

    def recover_samples(self, samples: Sequence[STTAContractions],
                        weights: Sequence[float] | torch.Tensor):
        """Recover a weighted sum using supplied samples and source association."""
        coefficients = self._coefficients(weights)
        if len(samples) != len(coefficients):
            raise ValueError("Supply exactly one sample per coefficient.")
        cores = []
        for k in range(len(self.shape)):
            psi = torch.zeros_like(samples[0].psi[k])
            for coefficient, sample in zip(coefficients, samples):
                psi = psi + coefficient * sample.psi[k]
            if k == len(self.shape) - 1:
                cores.append(psi)
                continue
            omega = torch.zeros_like(samples[0].omega[k])
            for coefficient, sample in zip(coefficients, samples):
                omega = omega + coefficient * sample.omega[k]
            u, sigma, vh = torch.linalg.svd(omega, full_matrices=False)
            cutoff = (max(5, *omega.shape) * torch.finfo(sigma.dtype).eps
                      * float(sigma[0].item()))
            keep = sigma >= cutoff if cutoff > 0.0 else sigma > 0.0
            safe_sigma = torch.where(keep, sigma, torch.ones_like(sigma))
            inverse = torch.where(keep, 1.0 / safe_sigma, torch.zeros_like(sigma))
            rows = self.y_ranks[k] * self.shape[k]
            # Do not form pinv(omega) first: this order matters numerically.
            recovered = ((psi.reshape(rows, self.z_ranks[k + 1]) @ vh.T)
                         * inverse.unsqueeze(0)) @ u.T
            cores.append(recovered.reshape(self.y_ranks[k], self.shape[k],
                                           self.y_ranks[k + 1]))
        if any(not bool(torch.isfinite(t).all().item()) for t in cores):
            raise FloatingPointError("STTA reconstruction became nonfinite.")
        return self.core_module.TTN(cores)

    def recover(self, weights: Sequence[float] | torch.Tensor):
        """Recover the weighted first saved basis samples, without modifying them."""
        coefficients = self._coefficients(weights)
        if len(coefficients) > len(self.samples):
            raise ValueError("STTA reconstruction needs one saved sample per coefficient.")
        return self.recover_samples(self.samples[:len(coefficients)], coefficients)

    def local_sum(self, tensors: Sequence[Any],
                  weights: Sequence[float] | torch.Tensor,
                  saved_indices: Sequence[int | None] | None = None):
        """Approximate a local TT sum while reusing available stored samples.

        Example: ``local_sum([av, v], [1.0, -h], [None, v_index])``.
        The saved index is authoritative: the caller must pass the index of the
        exact tensor used in that term, not a subsequently changed/scaled copy.
        Temporary contractions are released after reconstruction and are not
        counted as persistent storage by ``storage_bytes``.
        """
        coefficients = self._coefficients(weights)
        if len(tensors) != len(coefficients):
            raise ValueError("Supply exactly one tensor per coefficient.")
        indices = [None] * len(tensors) if saved_indices is None else list(saved_indices)
        if len(indices) != len(tensors):
            raise ValueError("saved_indices must match the number of tensors.")
        samples = []
        for tensor, index in zip(tensors, indices):
            if index is None:
                samples.append(self.sample(tensor))
            else:
                if (isinstance(index, bool) or not isinstance(index, int)
                        or not 0 <= index < len(self.samples)):
                    raise IndexError("Invalid persistent STTA sample index.")
                samples.append(self.samples[index])
        return self.recover_samples(samples, coefficients)
