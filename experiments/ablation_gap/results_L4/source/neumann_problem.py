"""Neumann--Poisson problems for the TT storage and order-scaling experiment.

The default construction never expands a TT tensor into a full vector.  The
matrix-free operator and the rank-two MPO represent the same Kronecker sum.
Only ``with_full=True`` or the small construction oracle forms full vectors.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

try:
    from . import tt_ops as tt
except ImportError:
    try:
        import tt_ops as tt
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'drazin_correctness'))
        import tt_ops as tt


class NeumannOperator:
    """Full-vector stencil for sum_mu w_mu L_mu / (4 sum_mu w_mu)."""

    def __init__(self, dims, weights, like):
        self.dims = tuple(int(n) for n in dims)
        self.weights = torch.as_tensor(weights, dtype=like.dtype, device=like.device)
        self.scale = 4.0 * float(sum(weights))
        self.shape = (math.prod(self.dims),) * 2
        self.dtype, self.device = like.dtype, like.device

    def __matmul__(self, vector):
        if vector.ndim not in (1, 2) or vector.shape[0] != self.shape[1]:
            raise ValueError('Expected a length-N vector or an N-by-k column array.')
        if vector.dtype != self.dtype or vector.device != self.device:
            raise ValueError('Vector dtype/device must match the operator.')
        shape = self.dims + (() if vector.ndim == 1 else (vector.shape[1],))
        tensor = vector.reshape(shape)
        result = torch.zeros_like(tensor)
        for mu, weight in enumerate(self.weights):
            work = tensor.movedim(mu, 0)
            differences = work[:-1] - work[1:]
            stencil = torch.zeros_like(work)
            stencil[:-1] += differences
            stencil[1:] -= differences
            result += (weight / self.scale) * stencil.movedim(0, mu)
        return result.reshape(vector.shape)

    @property
    def storage_bytes(self):
        """Actual stored numerical array; the stencil is implicit."""
        return self.weights.numel() * self.weights.element_size()


def _laplacian(n, device):
    diagonal = torch.full((n,), 2.0, dtype=torch.float64, device=device)
    diagonal[0] = diagonal[-1] = 1.0
    off = torch.ones(n - 1, dtype=torch.float64, device=device)
    return torch.diag(diagonal) - torch.diag(off, 1) - torch.diag(off, -1)


def _sum_mpo(local_matrices):
    """Exact rank-two automaton for a sum of one-mode operators."""
    if len(local_matrices) == 1:
        a = local_matrices[0]
        return [a.reshape(1, a.shape[0], a.shape[1], 1)]
    result = []
    for mu, a in enumerate(local_matrices):
        n = a.shape[0]
        identity = torch.eye(n, dtype=a.dtype, device=a.device)
        if mu == 0:
            core = a.new_zeros((1, n, n, 2))
            core[0, :, :, 0], core[0, :, :, 1] = a, identity
        elif mu == len(local_matrices) - 1:
            core = a.new_zeros((2, n, n, 1))
            core[0, :, :, 0], core[1, :, :, 0] = identity, a
        else:
            core = a.new_zeros((2, n, n, 2))
            core[0, :, :, 0] = identity
            core[1, :, :, 0], core[1, :, :, 1] = a, identity
        result.append(core)
    return result


def _reference_tt(n, order, cp_rank, seed, input_tolerance):
    """Reproducible CP sum of smooth, spectrally mixed cosine products."""
    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    points = torch.arange(n, dtype=torch.float64) + 0.5
    modes = torch.arange(n, dtype=torch.float64)
    cosine = torch.cos(math.pi * points[:, None] * modes[None, :] / n)
    cosine[:, 0] *= 1.0 / math.sqrt(n)
    cosine[:, 1:] *= math.sqrt(2.0 / n)
    decay = (1.0 + modes).pow(-1.5)
    result = None
    for _ in range(cp_rank):
        term = []
        for mu in range(order):
            coefficients = torch.randn(n, generator=generator, dtype=torch.float64) * decay
            if mu == 0:
                coefficients[0] = 0.0
            factor = cosine @ coefficients
            if mu == 0:
                factor -= factor.mean()
            factor /= torch.linalg.vector_norm(factor)
            term.append(factor.reshape(1, n, 1))
        result = term if result is None else tt.add(result, term)
    result = tt.round_tt(result, input_tolerance)
    # Preserve the exact structural constraint at the first physical mode.
    first = result[0] - result[0].mean(dim=1, keepdim=True)
    result = [first] + result[1:]
    return tt.scale(result, 1.0 / tt.norm(result))


@torch.inference_mode()
def make_problem(n=12, order=3, seed=1729, device='cpu', with_full=False,
                 cp_rank=4, input_tolerance=1e-14, physical_order=None):
    """Build ``A``, ``b=A*x_D+||A*x_D||*z`` and the known Drazin solution.

    ``z`` is the unit constant tensor.  ``x_D`` has zero mean in its first
    mode, hence belongs to range(A).  Since A is symmetric positive
    semidefinite with a one-dimensional kernel, ind(A)=1 and A^D b=x_D.

    Returns TT tensors by default.  ``with_full=True`` additionally expands
    only the right-hand side, known solution and unit constant tensor.
    """
    n = int(n)
    order = int(order if physical_order is None else physical_order)
    cp_rank = int(cp_rank)
    if n < 2 or order < 1 or cp_rank < 1:
        raise ValueError('Require n>=2, order>=1 and cp_rank>=1.')
    if not math.isfinite(input_tolerance) or not 0 <= input_tolerance <= 1e-12:
        raise ValueError('Require 0 <= input_tolerance <= 1e-12.')
    device = torch.device(device)
    dims = (n,) * order
    weights = [1.0 + 0.1 * mu / max(1, order - 1) for mu in range(order)]
    scale = 4.0 * sum(weights)
    laplacian = _laplacian(n, device)
    local_matrices = [(w / scale) * laplacian for w in weights]
    mpo = _sum_mpo(local_matrices)
    operator = NeumannOperator(dims, weights, laplacian)
    reference = [core.to(device) for core in
                 _reference_tt(n, order, cp_rank, seed, input_tolerance)]
    null = [torch.full((1, n, 1), 1.0 / math.sqrt(n), dtype=torch.float64,
                       device=device) for _ in dims]
    regular_rhs = tt.matvec(mpo, reference)
    regular_norm = float(tt.norm(regular_rhs))
    # No right-hand-side truncation: both solvers receive this represented b.
    rhs = tt.add(regular_rhs, null, regular_norm)
    positive_minimum = min(weights) * (2.0 - 2.0 * math.cos(math.pi / n)) / scale
    maximum = sum(weights) * (2.0 + 2.0 * math.cos(math.pi / n)) / scale
    metadata = {
        'family': 'neumann_poisson_kronecker_sum',
        'dimension': math.prod(dims), 'dims': list(dims),
        'physical_order': order, 'grid_points_per_physical_mode': n,
        'index': 1, 'weights': weights, 'operator_scale': scale,
        'smallest_positive_eigenvalue': positive_minimum,
        'largest_eigenvalue': maximum,
        'nonzero_spectral_condition': maximum / positive_minimum,
        'operator_mpo_ranks': [c.shape[-1] for c in mpo[:-1]],
        'operator_mpo_storage_bytes': tt.storage(mpo),
        'matrix_free_operator_storage_bytes': operator.storage_bytes,
        'reference_tt_ranks': [c.shape[-1] for c in reference[:-1]],
        'rhs_tt_ranks': [c.shape[-1] for c in rhs[:-1]],
        'reference_storage_bytes': tt.storage(reference),
        'rhs_storage_bytes': tt.storage(rhs),
        'reference_cp_terms': cp_rank,
        'reference_local_coefficients': 'normal / (1+k)^1.5 in normalized cosine basis; first-mode k=0 excluded',
        'reference_norm': float(tt.norm(reference)),
        'reference_null_component': abs(float(tt.dot(null, reference))),
        'regular_rhs_norm': regular_norm,
        'zero_amplitude': 1.0,
        'zero_amplitude_definition': 'norm(b_null)/norm(A x_reference)',
        'input_tolerance': float(input_tolerance),
        'rhs_truncated': False,
        'construction_seed': int(seed), 'dtype': 'float64', 'device': str(device),
        'index_certificate': 'symmetric positive semidefinite; kernel is the constant tensor',
        'dense_matrix_constructed': False,
        'full_vectors_constructed': bool(with_full),
    }
    result = {
        'A_operator': operator, 'A_dense': operator, 'A_mpo': mpo,
        'b_tt': rhs, 'x_reference_tt': reference, 'null_tt': null,
        'regular_rhs_tt': regular_rhs, 'regular_rhs_norm': regular_norm,
        'dims': dims, 'index': 1, 'seed': int(seed), 'metadata': metadata,
    }
    if with_full:
        result.update(b_dense=tt.to_dense(rhs), x_reference=tt.to_dense(reference),
                      zero_unit=tt.to_dense(null))
    return result


@torch.inference_mode()
def small_construction_checks():
    """Independent dense spectral checks, restricted to N<=216."""
    results = []
    for n, order in ((3, 3), (6, 3)):
        problem = make_problem(n=n, order=order, with_full=True)
        size = math.prod(problem['dims'])
        if size > 216:
            raise ValueError('This construction oracle is limited to N<=216.')
        identity = torch.eye(size, dtype=torch.float64)
        # This dense matrix exists only inside the explicitly small oracle.
        dense = problem['A_operator'] @ identity
        mpo_dense = tt.mpo_to_dense(problem['A_mpo'])
        rhs, reference, constant = (problem[key] for key in
                                   ('b_dense', 'x_reference', 'zero_unit'))
        values, vectors = torch.linalg.eigh(dense)
        inverse = torch.where(values > 1e-12, values.reciprocal(), torch.zeros_like(values))
        drazin_solution = vectors @ (inverse * (vectors.T @ rhs))
        rng = torch.Generator().manual_seed(91)
        test = torch.randn(size, generator=rng, dtype=torch.float64)
        transformed = dense @ (rhs - dense @ reference)
        tt_transformed = tt.matvec(problem['A_mpo'],
                                  tt.add(problem['b_tt'],
                                         tt.matvec(problem['A_mpo'], problem['x_reference_tt']), -1.0))
        ab = dense @ rhs
        record = {
            'N': size, 'n': n, 'order': order,
            'operator_mpo_relative_error': float(torch.linalg.vector_norm(dense - mpo_dense)
                                                 / torch.linalg.vector_norm(dense)),
            'operator_product_relative_error': float(torch.linalg.vector_norm(dense @ test - problem['A_operator'] @ test)
                                                     / torch.linalg.vector_norm(dense @ test)),
            'constant_null_norm': float(torch.linalg.vector_norm(dense @ constant)),
            'nullity': int((values.abs() < 1e-12).sum()),
            'reference_null_component': abs(float(torch.dot(constant, reference))),
            'drazin_reference_relative_error': float(torch.linalg.vector_norm(drazin_solution - reference)
                                                    / torch.linalg.vector_norm(reference)),
            'reference_transformed_relative_residual': float(torch.linalg.vector_norm(transformed)
                                                            / torch.linalg.vector_norm(ab)),
            'tt_reference_transformed_relative_residual': float(tt.norm(tt_transformed)
                                                               / torch.linalg.vector_norm(ab)),
            'rhs_tt_relative_error': float(torch.linalg.vector_norm(tt.to_dense(problem['b_tt']) - rhs)
                                           / torch.linalg.vector_norm(rhs)),
            'smallest_positive_eigenvalue_error': abs(float(values[1])
                                                    - problem['metadata']['smallest_positive_eigenvalue']),
            'largest_eigenvalue_error': abs(float(values[-1])
                                           - problem['metadata']['largest_eigenvalue']),
        }
        assert record['nullity'] == 1, record
        for key, value in record.items():
            if key not in ('N', 'n', 'order', 'nullity'):
                assert value < 5e-12, (key, record)
        results.append(record)
    return {'status': 'passed', 'kind': 'CPU construction checks, not formal experiments',
            'cases': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if not args.check:
        parser.error('Only --check is supported here; formal experiments use the runner.')
    torch.set_num_threads(2)
    print(json.dumps(small_construction_checks(), indent=2))


if __name__ == '__main__':
    main()
