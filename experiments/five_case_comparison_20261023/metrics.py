"""Offline backward-error diagnostics, excluded from algorithm timings.

For M=A**(a+1) and c=A**a b, the plotted quantity is
    ||c-Mx||_2 / (||M||_F ||x||_2 + ||c||_2).
The default auto backend uses dense vectors and matrix-free original-MPO
actions when their predicted explicit memory fits. Otherwise formal TT
differences and nontruncating QR are used. Neither path assembles a global
matrix, introduces truncation, nor subtracts squared norms of large terms.
"""
from __future__ import annotations

import math
import time

from . import backend


def stable_tt_norm(vector):
    """Compute a TT vector norm by the existing, nontruncating QR routine."""
    value = float(backend.core.ttn_norm(vector))
    if not math.isfinite(value) or value < 0:
        raise FloatingPointError("TT QR norm is nonfinite")
    return value


def stable_difference_norm(left, right):
    """Norm of an explicitly represented difference, without Gram cancellation."""
    return stable_tt_norm(backend.sum_tt([left, right], [1.0, -1.0]))


def _ratio(numerator, denominator):
    if denominator > 0:
        return float(numerator / denominator)
    return 0.0 if numerator == 0 else float("inf")


def _dense_expansion_bytes(vector):
    """Conservative live TT-to-dense buffers; excludes stored input cores."""
    prefix, previous, peak = 1, 1, 0
    for g in vector.cores:
        following = prefix * g.shape[1] * g.shape[2]
        peak = max(peak, (previous + following + g.numel()) * g.element_size())
        prefix *= g.shape[1]
        previous = following
    return int(peak)


def dense_vector(vector):
    """Expand a TT vector by prefix matrix products, without a TT sum."""
    value = vector.cores[0].reshape(vector.shape[0], -1)
    for g in vector.cores[1:]:
        value = (value @ g.reshape(g.shape[0], -1)).reshape(-1, g.shape[2])
    return value[:, 0].reshape(vector.shape)


def _mpo_dense_workspace_bytes(operator):
    """Upper bound for explicit environment/GEMM/permutation buffers.

    Input/output vectors retained by the caller are budgeted separately. This
    does not promise a bound on BLAS-internal packing or the entire process.
    """
    remaining = math.prod(int(h.shape[2]) for h in operator)
    prefix, peak = 1, 0
    for h in operator:
        left, nout, nin, right = map(int, h.shape)
        remaining //= nin
        before = left * prefix * nin * remaining
        after = right * prefix * nout * remaining
        peak = max(peak, (2 * (before + after) + h.numel()) * h.element_size())
        prefix *= nout
    return int(peak)


def apply_mpo_dense(operator, vector):
    """Apply an MPO to a dense tensor without constructing its global matrix.

    E[a,P,i,T] -> Enew[b,P,o,T] contracts H[a,o,i,b] against the
    current physical input and left MPO bond. Environments contain at most
    h_max times the number of tensor entries for square local dimensions.
    """
    operator = tuple(operator)
    if not operator or tuple(vector.shape) != tuple(int(h.shape[2]) for h in operator):
        raise ValueError("Dense tensor shape does not match MPO input modes")
    if vector.dtype != backend.torch.float64 or vector.device.type != "cpu":
        raise TypeError("Dense diagnostics require CPU float64 tensors")
    previous_rank = 1
    for h in operator:
        if h.ndim != 4 or h.shape[0] != previous_rank:
            raise ValueError("MPO bonds are inconsistent")
        if h.dtype != vector.dtype or h.device != vector.device:
            raise TypeError("MPO cores and dense tensor must share CPU float64 dtype")
        previous_rank = h.shape[-1]
    if previous_rank != 1:
        raise ValueError("MPO right boundary rank must be one")
    remaining, prefix = vector.numel(), 1
    environment = vector.reshape(1, 1, -1)
    output_shape = []
    for h in operator:
        left, nout, nin, right = map(int, h.shape)
        remaining //= nin
        environment = environment.reshape(left, prefix, nin, remaining)
        contracted_inputs = environment.permute(0, 2, 1, 3).reshape(left * nin, prefix * remaining)
        local_matrix = h.permute(3, 1, 0, 2).reshape(right * nout, left * nin)
        product = local_matrix @ contracted_inputs
        del contracted_inputs, local_matrix, environment
        environment = product.reshape(right, nout, prefix, remaining).permute(0, 2, 1, 3).contiguous()
        del product
        prefix *= nout
        environment = environment.reshape(right, prefix, remaining)
        output_shape.append(nout)
    return environment.reshape(output_shape)


def _dense_norm(vector):
    value = float(backend.torch.linalg.vector_norm(vector.reshape(-1)))
    if not math.isfinite(value) or value < 0:
        raise FloatingPointError("Dense diagnostic norm is nonfinite")
    return value


class BackwardErrorEvaluator:
    """Prepare exact norm scales once and diagnose a stored TT candidate.

    Construction must occur before starting the solver timer. __call__ adds
    only diagnostic fields to a history row; it does not decide convergence.
    A power exceeding the explicit memory budget raises MemoryError instead
    of replacing the exact Frobenius scale with an undocumented estimate.
    """

    def __init__(self, problem, config=None):
        started = time.perf_counter()
        config = {} if config is None else config
        self.operator = tuple(problem["operator_cores"])
        self.b = problem["b"]
        self.reference = problem.get("reference")
        self.index = int(problem["index"])
        self.backend_requested = str(config.get("diagnostic_backend", "auto"))
        if self.backend_requested not in {"auto", "tt", "dense_matrix_free"}:
            raise ValueError("diagnostic_backend must be auto, tt, or dense_matrix_free")
        self.dense_max_entries = int(config.get("diagnostic_dense_max_entries", 4_000_000))
        self.dense_budget_bytes = int(config.get("diagnostic_dense_budget_bytes", 512 * 1024**2))
        if min(self.dense_max_entries, self.dense_budget_bytes) < 1:
            raise ValueError("Dense diagnostic entry and memory limits must be positive")
        self.N = math.prod(self.b.shape)
        # Reserve candidate, RHS, residuals/intermediates and optional reference
        # in addition to the matrix-free contraction's explicit working arrays.
        self.dense_vector_reserve_bytes = (5 + int(self.reference is not None)) * self.N * 8
        self.dense_action_workspace_bytes = _mpo_dense_workspace_bytes(self.operator)
        expansion = max(_dense_expansion_bytes(self.b),
                        _dense_expansion_bytes(self.reference) if self.reference is not None else 0)
        self.dense_predicted_bytes = self.dense_vector_reserve_bytes + max(
            self.dense_action_workspace_bytes, expansion)
        self.selected_backend, self.backend_selection_reason = self._choose_backend(self.dense_predicted_bytes)
        self._dense_b = self._dense_reference = None
        self.power_budget_bytes = int(config.get(
            "diagnostic_power_budget_bytes", 256 * 1024**2))
        if self.index < 0:
            raise ValueError("Drazin index must be nonnegative")
        self.transformed_operator = backend.mpo_power(
            self.operator, self.index + 1, budget=self.power_budget_bytes)
        self.c = self.b
        for _ in range(self.index):
            self.c = backend.canonicalize(backend.apply_mpo(self.operator, self.c))
        self.operator_frobenius_norm = float(backend.mpo_norm(self.operator))
        self.transformed_operator_frobenius_norm = float(
            backend.mpo_norm(self.transformed_operator))
        self.b_norm = stable_tt_norm(self.b)
        self.c_norm = stable_tt_norm(self.c)
        self.reference_norm = (None if self.reference is None
                               else stable_tt_norm(self.reference))
        if self.selected_backend == "dense_matrix_free":
            self._dense_b = dense_vector(self.b)
            self._dense_reference = None if self.reference is None else dense_vector(self.reference)
        for value in (self.operator_frobenius_norm,
                      self.transformed_operator_frobenius_norm):
            if not math.isfinite(value) or value < 0:
                raise FloatingPointError("MPO Frobenius norm is nonfinite")
        self.setup_seconds = time.perf_counter() - started
        self.metadata = dict(
            metric="transformed_normwise_backward_error_frobenius",
            definition="norm(A^a b - A^(a+1) x)/(norm(A^(a+1),'fro')*norm(x)+norm(A^a b))",
            norm_evaluation=("dense vectors; matrix-free original MPO actions without truncation"
                             if self.selected_backend == "dense_matrix_free" else
                             "exact formal TT difference followed by nontruncating QR"),
            diagnostic_backend_requested=self.backend_requested,
            diagnostic_backend=self.selected_backend,
            diagnostic_backend_selection_reason=self.backend_selection_reason,
            diagnostic_dense_max_entries=self.dense_max_entries,
            diagnostic_dense_budget_bytes=self.dense_budget_bytes,
            diagnostic_dense_predicted_bytes=self.dense_predicted_bytes,
            diagnostic_dense_memory_scope="explicit dense vectors, contractions, GEMM outputs and permutation copies; excludes stored TT/MPO cores, allocator overhead and BLAS-internal packing",
            diagnostic_dense_operator_policy="repeated original A actions; no global matrix or powered dense operator",
            diagnostic_power_budget_bytes=self.power_budget_bytes,
            operator_frobenius_norm=self.operator_frobenius_norm,
            transformed_operator_frobenius_norm=self.transformed_operator_frobenius_norm,
            b_norm=self.b_norm, transformed_rhs_norm=self.c_norm,
            setup_seconds=self.setup_seconds,
        )

    def _choose_backend(self, predicted):
        if self.backend_requested == "tt":
            return "tt", "explicit_tt"
        if self.N > self.dense_max_entries:
            return "tt", "dense_entry_limit"
        if predicted > self.dense_budget_bytes:
            return "tt", "dense_memory_budget"
        return "dense_matrix_free", "within_entry_and_memory_limits"

    def _dense_metrics(self, candidate):
        x = dense_vector(candidate)
        x_norm = _dense_norm(x)
        solution_error = (None if self._dense_reference is None else
                          _ratio(_dense_norm(x - self._dense_reference), self.reference_norm))
        image = apply_mpo_dense(self.operator, x)
        residual = self._dense_b - image
        del image, x
        original_residual_norm = _dense_norm(residual)
        for _ in range(self.index):
            residual = apply_mpo_dense(self.operator, residual)
        return x_norm, _dense_norm(residual), original_residual_norm, solution_error

    def _tt_metrics(self, candidate):
        x_norm = stable_tt_norm(candidate)
        transformed_image = backend.apply_mpo(self.transformed_operator, candidate)
        transformed_residual_norm = stable_difference_norm(self.c, transformed_image)
        original_image = backend.apply_mpo(self.operator, candidate)
        original_residual_norm = stable_difference_norm(self.b, original_image)
        solution_error = (None if self.reference is None else _ratio(
            stable_difference_norm(candidate, self.reference), self.reference_norm))
        return x_norm, transformed_residual_norm, original_residual_norm, solution_error

    def __call__(self, candidate, row):
        started = time.perf_counter()
        row["diagnostic_backend"] = self.selected_backend
        row["diagnostic_backend_selection_reason"] = self.backend_selection_reason
        row["diagnostic_dense_predicted_bytes"] = self.dense_predicted_bytes
        if candidate is None:
            row.update(backward_error=None, original_backward_error=None,
                       relative_solution_error=None, diagnostic_seconds=0.0)
            return row
        if candidate.shape != self.b.shape:
            raise ValueError("Candidate shape differs from the problem shape")
        predicted = self.dense_vector_reserve_bytes + max(
            self.dense_action_workspace_bytes, _dense_expansion_bytes(candidate))
        actual_backend, reason = self._choose_backend(max(predicted, self.dense_predicted_bytes))
        row["diagnostic_backend"] = actual_backend
        row["diagnostic_backend_selection_reason"] = reason
        row["diagnostic_dense_predicted_bytes"] = max(predicted, self.dense_predicted_bytes)
        if actual_backend == "dense_matrix_free":
            x_norm, transformed_residual_norm, original_residual_norm, solution_error = self._dense_metrics(candidate)
        else:
            x_norm, transformed_residual_norm, original_residual_norm, solution_error = self._tt_metrics(candidate)
        row.update(
            backward_error=_ratio(transformed_residual_norm,
                self.transformed_operator_frobenius_norm * x_norm + self.c_norm),
            original_backward_error=_ratio(original_residual_norm,
                self.operator_frobenius_norm * x_norm + self.b_norm),
            transformed_residual_norm=transformed_residual_norm,
            original_residual_norm=original_residual_norm,
            transformed_relative_residual=_ratio(transformed_residual_norm, self.c_norm),
            solution_norm=x_norm,
            relative_solution_error=solution_error,
        )
        row["diagnostic_seconds"] = time.perf_counter() - started
        return row
