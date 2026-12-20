"""STTA recovery using the original MATLAB multiplication association.

The shared port explicitly forms the pseudoinverse before multiplying Psi.
That algebraic rewrite can lose substantial accuracy for nearly singular
weighted sketches. The author's STTA_sum_recovery.m instead multiplies Psi
into the right singular vectors before dividing by singular values.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Sequence

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reproduce_tt_sgmres"))
from tt_sgmres_pytorch import STTASketch as _BaseSTTASketch


class STTASketch(_BaseSTTASketch):
    """Same probes and captures as the port, source-associated recovery."""

    def recover(self, weights: Sequence[float] | torch.Tensor):
        if isinstance(weights, torch.Tensor):
            weights = [float(c.item()) for c in weights.reshape(-1)]
        else:
            weights = [float(c) for c in weights]
        if not weights or len(weights) > len(self.samples):
            raise ValueError("STTA recovery needs one saved sample per coefficient.")
        if any(not math.isfinite(c) for c in weights):
            raise FloatingPointError("STTA coefficients must be finite.")
        cores = []
        for k in range(len(self.shape)):
            psi = torch.zeros_like(self.samples[0].psi[k])
            for c, sample in zip(weights, self.samples):
                psi = psi + c * sample.psi[k]
            if k == len(self.shape) - 1:
                cores.append(psi)
                continue
            omega = torch.zeros_like(self.samples[0].omega[k])
            for c, sample in zip(weights, self.samples):
                omega = omega + c * sample.omega[k]
            u, sigma, vh = torch.linalg.svd(omega, full_matrices=False)
            cutoff = max(5, *omega.shape) * torch.finfo(sigma.dtype).eps * float(sigma[0].item())
            keep = sigma >= cutoff if cutoff > 0.0 else sigma > 0.0
            safe_sigma = torch.where(keep, sigma, torch.ones_like(sigma))
            inverse = torch.where(keep, 1.0 / safe_sigma, torch.zeros_like(sigma))
            rows = self.y_ranks[k] * self.shape[k]
            recovered = ((psi.reshape(rows, self.z_ranks[k + 1]) @ vh.T)
                         * inverse.unsqueeze(0)) @ u.T
            cores.append(recovered.reshape(self.y_ranks[k], self.shape[k],
                                           self.y_ranks[k + 1]))
        if any(not bool(torch.isfinite(t).all().item()) for t in cores):
            raise FloatingPointError("STTA reconstruction became nonfinite.")
        return self.core_module.TTN(cores)
