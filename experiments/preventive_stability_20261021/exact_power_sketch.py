"""Exact Kronecker-sum power MPO; a structure-specific sketch specialization.

No TT truncation, global matrix, or compressed approximation is constructed.
Only the canonical rank-two Kronecker-sum MPO used by our benchmarks is accepted.
The prepared object retains its original cores and rejects subsequent mutation.
"""
from __future__ import annotations
import operator
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in ("sketch_comparison_20261018", "ttstack_paper_sync_20261018"):
    sys.path.insert(0, str(ROOT / "experiments" / folder))
import problem_solver as common  # Configure Windows runtime before torch.
from fused_sketch import apply_operator_chain as layered_apply
torch = common.torch


def extract_local_matrices(operator_cores):
    """Check every canonical MPO block exactly before extracting local terms."""
    cores = tuple(getattr(operator_cores, "cores", operator_cores))
    if len(cores) < 2:
        raise ValueError("This specialization requires at least two modes")
    local = []
    for mode, h in enumerate(cores):
        if (not isinstance(h, torch.Tensor) or h.ndim != 4 or
                h.dtype != torch.float64 or h.device.type != "cpu" or
                h.shape[1] != h.shape[2] or not torch.isfinite(h).all()):
            raise ValueError("Require finite square CPU float64 MPO cores")
        n = h.shape[1]
        first, last = mode == 0, mode == len(cores)-1
        wanted = (1 if first else 2, n, n, 1 if last else 2)
        if tuple(h.shape) != wanted:
            raise ValueError("MPO is not the supported rank-two Kronecker sum")
        identity = torch.eye(n, dtype=h.dtype)
        expected = torch.zeros_like(h)
        if first:
            matrix = h[0, :, :, 0]
            expected[0, :, :, 0], expected[0, :, :, 1] = matrix, identity
        elif last:
            matrix = h[1, :, :, 0]
            expected[0, :, :, 0], expected[1, :, :, 0] = identity, matrix
        else:
            matrix = h[1, :, :, 0]
            expected[0, :, :, 0] = expected[1, :, :, 1] = identity
            expected[1, :, :, 0] = matrix
        if not torch.equal(h, expected):
            raise ValueError("MPO blocks do not exactly match Kronecker-sum structure")
        local.append(matrix.clone())
    return tuple(local)


def power_mpo(local_matrices, exponent):
    """Cumulative-degree states 0..p; transition M**(beta-alpha)/(beta-alpha)!.

Starting in state 0 and ending in p sums all degree-p multinomial terms.
Multiplication by p! restores (sum_i M_i)**p, since disjoint-mode terms commute.
"""
    p = operator.index(exponent)
    if p < 1:
        raise ValueError("Power must be a positive integer")
    output = []
    for mode, matrix in enumerate(local_matrices):
        powers = [torch.eye(matrix.shape[0], dtype=matrix.dtype)]
        for degree in range(1, p+1):
            powers.append((powers[-1] @ matrix) / degree)
        h = torch.zeros(p+1, matrix.shape[0], matrix.shape[1], p+1, dtype=matrix.dtype)
        for alpha in range(p+1):
            for beta in range(alpha, p+1):
                h[alpha, :, :, beta] = powers[beta-alpha]
        if mode == 0:
            h = h[0:1].clone()
            for degree in range(2, p+1):
                h *= degree
        if mode == len(local_matrices)-1:
            h = h[:, :, :, p:p+1].clone()
        if not torch.isfinite(h).all():
            raise FloatingPointError("Nonfinite exact-power MPO; power is too large")
        output.append(h.contiguous())
    return tuple(output)


class ExactKroneckerPower:
    """Prepared callable with the same signature as layered apply_operator_chain.

Preparation cost/storage must be counted once for each problem and exponent.
Source tensors must remain immutable; unsupported operators fail explicitly.
"""
    def __init__(self, operator_cores, exponent):
        self.exponent = operator.index(exponent)
        self.original = tuple(getattr(operator_cores, "cores", operator_cores))
        self.local = extract_local_matrices(self.original)
        self.versions = tuple(h._version for h in self.original)
        self.cores = power_mpo(self.local, self.exponent)
        self.metadata = dict(specialization="exact canonical Kronecker-sum power",
                             exponent=self.exponent, power_bond=self.exponent+1,
                             power_core_bytes=sum(h.numel()*h.element_size() for h in self.cores),
                             local_matrix_bytes=sum(h.numel()*h.element_size() for h in self.local),
                             truncation=False, global_dense_operator=False)

    def __call__(self, sketch, operator_cores, x, exponent):
        original = tuple(getattr(operator_cores, "cores", operator_cores))
        if (operator.index(exponent) != self.exponent or len(original) != len(self.original) or
                any(a is not b or a._version != v
                    for a, b, v in zip(original, self.original, self.versions))):
            raise ValueError("Prepared operator/power changed; construct a new preparation")
        result = layered_apply(sketch, self.cores, x, 1)
        sketch.metadata.update(exact_power_specialization=dict(self.metadata))
        return result
