"""Low-degree Chebyshev polynomial right preconditioning in TT format.

With residual order m, r_m(t)=T_m((c-t)/f)/T_m(c/f), the polynomial
B_m(t)=(1-r_m(t))/t has degree m-1.  It is evaluated by a normalized
recurrence using only A actions, TT sums and ordinary TT-round; neither
division by A nor MPO powers are formed.  B_m(0) is finite and nonzero.

The default four-term expression is assembled exactly then rounded once per
stage. A separate sequential mode rounds partial sums to reduce workspace,
at the price of extra rounds and a different finite-precision approximation.
TT truncation, especially a hard rank cap, makes the implemented map inexact
and nonlinear. No global approximation-error certificate is claimed.
"""
from __future__ import annotations

import math
import time

from experiments.neumann_papertruncation_20261024.shared import core, add_tt, np


def _bytes(x):
    return sum(g.numel()*g.element_size() for g in x.cores)


def _rank(x):
    return max(x.ranks, default=1)


def _sum_bytes(vectors):
    return 8*sum((1 if k == 0 else sum(v.cores[k].shape[0] for v in vectors))*n*
                 (1 if k == vectors[0].d-1 else sum(v.cores[k].shape[2] for v in vectors))
                 for k, n in enumerate(vectors[0].shape))


def coefficients(lower, upper, degree):
    """Normalized Chebyshev coefficients; degree means residual order m."""
    lower, upper, degree = float(lower), float(upper), int(degree)
    if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower < upper):
        raise ValueError("Require 0 < lower < upper for the nonzero spectrum")
    if not 1 <= degree <= 128:
        raise ValueError("Polynomial residual degree must be in [1,128]")
    c, f = (upper+lower)/2, (upper-lower)/2
    t0 = c/f
    theta = 2*math.asinh(math.sqrt(lower/(upper-lower)))
    gamma = f/c
    stages = []
    for j in range(2, degree+1):
        next_gamma = 1/(2*t0-gamma)
        tau = next_gamma*gamma
        alpha = 2*next_gamma/f
        # beta=2*c*gamma/f = 1+tau. The latter enforces the normalization
        # identity without a subtractive cancellation at t=0.
        stages.append(dict(stage=j, gamma=next_gamma, previous_gamma=gamma,
                           alpha=alpha, beta=1+tau, tau=tau))
        gamma = next_gamma
    exponent = degree*theta
    eta = 1/math.cosh(exponent) if exponent < 700 else 2*math.exp(-exponent)
    zero_gain = degree*math.tanh(exponent)/(math.sqrt(lower)*math.sqrt(upper))
    sample = np.geomspace(lower, upper, 2049)
    older = np.ones_like(sample)
    previous = 1-sample/c
    for stage in stages:
        newer = stage["alpha"]*(c-sample)*previous-stage["tau"]*older
        older, previous = previous, newer
    return dict(lower=lower, upper=upper, c=c, f=f, theta=theta,
                residual_degree=degree, polynomial_degree=degree-1,
                initial_scale=1/c, stages=stages,
                exact_zero_mode_gain=zero_gain,
                exact_residual_uniform_bound=eta,
                sampled_residual_max=float(np.max(np.abs(previous))),
                scalar_check_points=len(sample),
                exact_range_condition_bound_for_Hermitian=(1+eta)/(1-eta) if eta < 1 else None)


class PolynomialRightPreconditioner:
    """Apply B_m(A) without reference data or nullspace information.

    The interval is taken from the original operator's metadata.  Bounds on
    the ideal scalar polynomial do not include TT compression errors.
    """
    def __init__(self, problem, degree=4, round_tolerance=1e-12, rank_cap=30,
                 guard=None, sum_strategy="fused"):
        begun = time.perf_counter()
        self.shape = tuple(problem["shape"])
        self._action = problem["action"]
        self._operator = problem.get("operator_cores")
        self.guard = guard
        self.degree = int(degree)
        self.round_tolerance = float(round_tolerance)
        self.requested_rank_cap = int(rank_cap)
        self.rank_cap = min(1000, self.requested_rank_cap)
        if not (0 <= self.round_tolerance < 1) or self.rank_cap < 1:
            raise ValueError("Require 0<=round_tolerance<1 and rank_cap>=1")
        if sum_strategy not in ("fused", "sequential"):
            raise ValueError("sum_strategy must be fused or sequential")
        self.sum_strategy = sum_strategy
        metadata = problem["metadata"]
        self.coefficients = coefficients(metadata["smallest_positive_eigenvalue"],
            metadata["operator_spectral_norm"], self.degree)
        self.calls = self.successful_calls = self.A_applications = self.round_calls = 0
        self.apply_seconds = self.A_seconds = self.round_seconds = 0.
        self.peak_input_rank = self.peak_output_rank = self.peak_expression_rank = 1
        self.peak_action_rank = 1
        self.last = None
        self.setup_seconds = time.perf_counter()-begun

    def _check(self, phase, amount):
        if self.guard is not None:
            self.guard(phase, int(amount))

    def _round(self, x, tolerance):
        self._check("polynomial_round_workspace", 5*_bytes(x))
        at = time.perf_counter()
        answer = core.round_tt(x, tolerance, self.rank_cap)
        self.round_seconds += time.perf_counter()-at
        self.round_calls += 1
        self.peak_expression_rank = max(self.peak_expression_rank, _rank(x))
        self.peak_output_rank = max(self.peak_output_rank, _rank(answer))
        return answer

    def _apply_a(self, x):
        if self._operator is None:
            predicted = 8*_bytes(x)
        else:
            predicted = 3*_bytes(x)+8*sum(
                a.shape[0]*g.shape[0]*n*a.shape[3]*g.shape[2]
                for n, a, g in zip(x.shape, self._operator, x.cores))
        self._check("polynomial_A_action", predicted)
        at = time.perf_counter()
        y = self._action(x)
        self.A_seconds += time.perf_counter()-at
        self.A_applications += 1
        self.peak_action_rank = max(self.peak_action_rank, _rank(y))
        return y

    def _sum(self, terms, tolerance):
        active = [(weight, value) for weight, value in terms if weight != 0]
        if self.sum_strategy == "fused":
            self._check("polynomial_four_term_sum", 5*_sum_bytes([x for _, x in active]))
            total = None
            for weight, value in active:
                term = core.scale_left(value, weight)
                total = term if total is None else add_tt(total, term)
            return self._round(total, tolerance)
        # Explicit opt-in low-workspace variant. Compressing the A image
        # first prevents its doubled MPO bond from setting the partial-sum
        # rank. Its extra approximation and round count are reported.
        total = None
        for weight, value in active:
            if _rank(value) > self.rank_cap:
                value = self._round(value, tolerance)
            term = core.scale_left(value, weight)
            if total is None:
                total = term
            else:
                self._check("polynomial_partial_sum", 5*_sum_bytes([total, term]))
                total = self._round(add_tt(total, term), tolerance)
        return total

    def __call__(self, x, tol=None):
        if x.shape != self.shape:
            raise ValueError("Preconditioner and vector shapes differ")
        tolerance = self.round_tolerance if tol is None else float(tol)
        if not 0 <= tolerance < 1:
            raise ValueError("Require 0<=tol<1")
        begun = time.perf_counter()
        before_A, before_round = self.A_applications, self.round_calls
        self.calls += 1
        self.peak_input_rank = max(self.peak_input_rank, _rank(x))
        completed_stages = 0
        try:
            previous = self._round(core.scale_left(x, self.coefficients["initial_scale"]), tolerance)
            completed_stages = 1
            older = None
            for stage in self.coefficients["stages"]:
                image = self._apply_a(previous)
                terms = [(stage["alpha"], x), (stage["beta"], previous),
                         (-stage["alpha"], image)]
                if older is not None:
                    terms.append((-stage["tau"], older))
                newer = self._sum(terms, tolerance)
                older, previous = previous, newer
                completed_stages = stage["stage"]
            self.successful_calls += 1
            return previous
        finally:
            elapsed = time.perf_counter()-begun
            self.apply_seconds += elapsed
            self.last = dict(seconds=elapsed, completed_stages=completed_stages,
                requested_stages=self.degree, successful=completed_stages==self.degree,
                A_applications=self.A_applications-before_A,
                round_calls=self.round_calls-before_round,
                per_stage_round_tolerance=tolerance)

    def statistics(self):
        return dict(kind="low-degree Chebyshev polynomial right preconditioner",
            residual_degree=self.degree, polynomial_degree=self.degree-1,
            A_actions_per_successful_apply=self.degree-1,
            interval=[self.coefficients["lower"],self.coefficients["upper"]],
            coefficients=self.coefficients,
            zero_mode="finite nonzero gain; no q projection or zeroing",
            zero_mode_gain=self.coefficients["exact_zero_mode_gain"],
            setup_seconds=self.setup_seconds, apply_seconds=self.apply_seconds,
            calls=self.calls, successful_calls=self.successful_calls,
            A_vector_applications=self.A_applications, round_calls=self.round_calls,
            A_seconds=self.A_seconds, round_seconds=self.round_seconds,
            peak_input_rank=self.peak_input_rank, peak_output_rank=self.peak_output_rank,
            peak_expression_rank=self.peak_expression_rank, peak_action_rank=self.peak_action_rank,
            requested_rank_cap=self.requested_rank_cap, rank_cap=self.rank_cap,
            round_tolerance=self.round_tolerance, summation=self.sum_strategy,
            compression="ordinary source TT-round, per-stage relative tolerance; hard rank cap may override tolerance",
            TT_compression_error_certificate=False,
            exact_polynomial_definition="B_m(t)=(1-T_m((c-t)/f)/T_m(c/f))/t, with polynomial continuation at zero",
            recurrence="B0x=0; B1x=x/c; Bjx=alpha*x+beta*Bprevx-alpha*A(Bprevx)-tau*Bolderx",
            reference_used=False, nullspace_information_used=False,
            dense_global_objects=False, assembled_operator_powers=False,
            last_apply=self.last)
