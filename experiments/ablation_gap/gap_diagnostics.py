"""Independent residual-gap diagnostics for small TT-DGMRES experiments.

Only this diagnostic callback expands TT tensors.  It never changes the
iteration and must not be used for timing/storage performance conclusions.
The main gap is a VECTOR difference, not a difference of residual norms.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

try:
    import tt_ops as tt
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'drazin_correctness'))
    import tt_ops as tt


def _dense(value):
    return tt.to_dense(value) if isinstance(value, (list, tuple)) else value


def _svd_least_squares(matrix, rhs):
    if matrix.shape[1] == 0:
        return rhs.new_zeros(0), float(torch.linalg.vector_norm(rhs))
    u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    threshold = max(matrix.shape) * torch.finfo(matrix.dtype).eps * singular[0]
    inv = torch.where(singular > threshold, singular.reciprocal(),
                      torch.zeros_like(singular))
    y = vh.mT @ (inv * (u.mT @ rhs))
    return y, float(torch.linalg.vector_norm(rhs-matrix @ y))


class GapDiagnostics:
    """Callable accepted by ``solve(..., diagnostic_callback=...)`` via config.

    ``problem`` needs ``A_operator`` (matrix-free or dense), ``b_tt``, and
    ``dims``.  ``max_dense_size`` is an explicit guard on diagnostic expansion.
    Ordinary floating-point residuals are independently evaluated from the
    stored TT cores; no TT rounding is applied in the diagnostic arithmetic.
    """

    def __init__(self, problem, max_dense_size=4096):
        self.problem = problem
        self.N = math.prod(problem['dims'])
        if self.N > int(max_dense_size):
            raise ValueError('Residual-gap diagnostics exceed the declared dense-size cap.')
        self.operator = problem.get('A_operator', problem.get('A_dense'))
        if self.operator is None:
            raise ValueError('Independent diagnostics require A_operator.')
        self.rhs = _dense(problem['b_tt'])
        self.cycle = None
        self.basis_powers = []
        self.defect_powers = []

    def apply(self, value):
        if callable(self.operator) and not hasattr(self.operator, '__matmul__'):
            return self.operator(value)
        return self.operator @ value

    def power(self, value, exponent):
        for _ in range(int(exponent)):
            value = self.apply(value)
        return value

    @torch.inference_mode()
    def __call__(self, state):
        a, k, j = int(state['a']), int(state['k']), int(state['j'])
        cycle = int(state['cycle'])
        if cycle != self.cycle:
            self.cycle = cycle
            self.basis_powers = []
            self.defect_powers = []
        basis = state['basis']
        h = state['H']
        hp = state['Hproduct']
        y = state['y']
        broken = bool(state.get('breakdown', state.get('broken', False)))
        if not broken and (j != k+a or len(basis) != j+1):
            raise ValueError('Unexpected Arnoldi dimensions in gap diagnostic.')
        if hp.shape != (len(basis), k):
            raise ValueError('Hessenberg product does not match the actual stored basis.')

        # Each stored basis tensor is immutable within a restart cycle.
        for q in basis[len(self.basis_powers):]:
            powers = [_dense(q)]
            for _ in range(a+1):
                powers.append(self.apply(powers[-1]))
            self.basis_powers.append(powers)
        qmat = torch.stack([p[0] for p in self.basis_powers], dim=1)
        for column in range(len(self.defect_powers), j):
            # Paper convention: f_i = A q_i - sum_l h_li q_l.
            f = self.basis_powers[column][1] - qmat @ h[:len(basis), column]
            powers = [f]
            for _ in range(a):
                powers.append(self.apply(powers[-1]))
            self.defect_powers.append(powers)

        g = _dense(state['g'])
        base = _dense(state['base'])
        candidate = _dense(state['candidate'])
        denominator = float(state['denominator'])
        if denominator <= 0:
            raise ValueError('Gap diagnostics require a nonzero transformed rhs.')
        model_columns = qmat @ hp
        exact_columns = torch.stack([p[a+1] for p in self.basis_powers[:k]], dim=1)
        column_errors = model_columns-exact_columns
        column_error_norms = torch.linalg.vector_norm(column_errors, dim=0)
        reconstruction_error = candidate-base-qmat[:, :k] @ y
        transformed_reconstruction = self.power(reconstruction_error, a+1)
        reconstruction_norm = float(torch.linalg.vector_norm(transformed_reconstruction))
        initial = g-float(state['beta'])*qmat[:, 0]
        initial_norm = float(torch.linalg.vector_norm(initial))
        exact_rhs_model = g-model_columns @ y
        # The implementation uses beta*S*q_1, with q_1 already TT-rounded.
        # Its tensor model is therefore beta*q_1 - Q*H_product*y.
        model = float(state['beta'])*qmat[:, 0]-model_columns @ y
        true = self.power(self.rhs-self.apply(candidate), a)
        gap = true-model
        gap_norm = float(torch.linalg.vector_norm(gap))
        column_term = column_errors @ y
        identity_error = gap-(initial+column_term-transformed_reconstruction)
        column_bound = float(torch.sum(torch.abs(y)*column_error_norms))
        bound = initial_norm+column_bound+reconstruction_norm

        # Expand the local defects with the same rectangular H factors used
        # by the solver.  A terminated Arnoldi recurrence uses a square H.
        propagation = torch.zeros_like(column_errors)
        local_column_bounds = torch.zeros_like(y)
        if broken:
            weights = torch.eye(j, dtype=h.dtype, device=h.device)[:, :k]
        else:
            weights = torch.eye(k, dtype=h.dtype, device=h.device)
        for nu in range(a+1):
            count = j if broken else k+nu
            propagated_defects = torch.stack(
                [p[a-nu] for p in self.defect_powers[:count]], dim=1)
            propagation += propagated_defects @ weights
            local_column_bounds += torch.abs(weights).mT @ torch.linalg.vector_norm(
                propagated_defects, dim=0)
            if nu < a:
                weights = (h[:j, :j] @ weights if broken
                           else h[:count+1, :count] @ weights)
        # E = Q H_product - A^(a+1) Q = - propagation.
        propagation_identity_error = float(torch.linalg.vector_norm(column_errors+propagation))
        local_bound = initial_norm+float(torch.sum(torch.abs(y)*local_column_bounds))+reconstruction_norm
        exact_rhs_gap = true-exact_rhs_model

        # The coefficient bounds in Chapter 4 are evaluated using the actual
        # final reduced problem and all of its prefixes.  This is a posteriori.
        w = state['w']
        least_rhs = state['least_rhs']
        u, singular, vh = torch.linalg.svd(w, full_matrices=False)
        threshold = max(w.shape)*torch.finfo(w.dtype).eps*singular[0]
        full_rank = bool(len(singular) == k and singular[-1] > threshold)
        rho = [_svd_least_squares(w[:, :i], least_rhs)[1] for i in range(k)]
        dolgov_bound, row_bound, sufficient_epsilon = None, None, None
        coefficient_violation, coefficient_row_violation = None, None
        small_residual = float(torch.linalg.vector_norm(least_rhs-w @ y))
        projected = state.get('projected')
        reduced_column_consistency = (float(torch.linalg.vector_norm(
            w-torch.stack(projected, dim=1) @ hp)) if projected else 0.0)
        if full_rank:
            pinv = (vh.mT/singular[None, :]) @ u.mT
            rho_tensor = y.new_tensor(rho)
            sigma_bounds = rho_tensor/singular[-1]
            row_bounds = torch.linalg.vector_norm(pinv, dim=1)*rho_tensor
            dolgov_bound = initial_norm+float(torch.sum(sigma_bounds*column_error_norms))+reconstruction_norm
            row_bound = initial_norm+float(torch.sum(row_bounds*column_error_norms))+reconstruction_norm
            sufficient_epsilon = float(k*torch.max(sigma_bounds*column_error_norms))
            coefficient_violation = float(torch.max(torch.abs(y)-sigma_bounds))
            coefficient_row_violation = float(torch.max(torch.abs(y)-row_bounds))

        norm_true = float(torch.linalg.vector_norm(true))
        norm_model = float(torch.linalg.vector_norm(model))
        # Explicit comparison allowance for *diagnostic* floating-point
        # cancellation, reported separately rather than folded into a bound.
        scale = max(denominator, float(torch.linalg.vector_norm(g)),
                    float(torch.linalg.vector_norm(model_columns @ y)),
                    float(torch.linalg.vector_norm(exact_columns @ y)),
                    float(torch.linalg.vector_norm(self.power(self.rhs, a))))
        numeric_atol = 512*torch.finfo(y.dtype).eps*scale
        def valid(value, actual=gap_norm):
            return None if value is None else bool(actual <= value*(1+1e-8)+numeric_atol)
        def relative(value):
            return None if value is None else value/denominator
        return {
            'cycle': cycle, 'j': j, 'k': k, 'a': a,
            'total_steps': int(state['total_steps']), 'breakdown': broken,
            'diagnostic_N': self.N,
            'diagnostic_representation': 'independent_full_vectors_from_stored_TT_cores',
            'diagnostic_for_performance': False,
            'denominator': denominator,
            'true_relative_residual': norm_true/denominator,
            'model_relative_residual': norm_model/denominator,
            'coordinate_model_relative_residual': norm_model/denominator,
            'exact_rhs_model_relative_residual': float(torch.linalg.vector_norm(exact_rhs_model))/denominator,
            'small_absolute_residual': small_residual,
            'gap_norm': gap_norm, 'relative_gap': gap_norm/denominator,
            'bound_norm': bound, 'relative_bound': bound/denominator,
            'local_bound_norm': local_bound, 'relative_local_bound': local_bound/denominator,
            'dolgov_bound_norm': dolgov_bound, 'relative_dolgov_bound': relative(dolgov_bound),
            'row_pinv_bound_norm': row_bound, 'relative_row_pinv_bound': relative(row_bound),
            'dolgov_sufficient_epsilon': sufficient_epsilon,
            'column_term_norm': float(torch.linalg.vector_norm(column_term)),
            'column_weighted_bound': column_bound,
            'column_error_norms': column_error_norms.cpu().tolist(),
            'local_column_bounds': local_column_bounds.cpu().tolist(),
            'local_defect_norms': [float(torch.linalg.vector_norm(p[0])) for p in self.defect_powers],
            'reconstruction_error_norm': float(torch.linalg.vector_norm(reconstruction_error)),
            'transformed_reconstruction_norm': reconstruction_norm,
            'initial_error_norm': initial_norm,
            'coordinate_gap_norm': gap_norm, 'coordinate_bound_norm': bound,
            'exact_rhs_gap_norm': float(torch.linalg.vector_norm(exact_rhs_gap)),
            'exact_rhs_bound_norm': column_bound+reconstruction_norm,
            'identity_error_norm': float(torch.linalg.vector_norm(identity_error)),
            'propagation_identity_error_norm': propagation_identity_error,
            'norm_difference': abs(norm_true-norm_model),
            'effectivity': bound/gap_norm if gap_norm else None,
            'local_effectivity': local_bound/gap_norm if gap_norm else None,
            'dolgov_effectivity': dolgov_bound/gap_norm if gap_norm and dolgov_bound is not None else None,
            'bound_valid': valid(bound), 'local_bound_valid': valid(local_bound),
            'bound_strict_valid': bool(gap_norm <= bound),
            'dolgov_bound_valid': valid(dolgov_bound), 'row_pinv_bound_valid': valid(row_bound),
            'coordinate_bound_valid': valid(bound),
            'numeric_comparison_atol': numeric_atol,
            'gap_above_numeric_floor': bool(gap_norm > 10*numeric_atol),
            'coefficient_sigma_bound_violation': coefficient_violation,
            'coefficient_row_bound_violation': coefficient_row_violation,
            'small_full_column_rank': full_rank,
            'small_sigma_min': float(singular[-1]),
            'reduced_column_consistency_norm': reduced_column_consistency,
            'prefix_small_residuals': rho,
            'eps_basis': float(state['eps_b']), 'eps_solution': float(state['eps_x']),
        }
