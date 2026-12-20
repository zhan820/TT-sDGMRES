"""Sidi--Kanevsky DCA (Algorithm 4.1), index one, in TT arithmetic.

The original recurrence approximates lambda**(-2), not lambda**(-1): the
starting direction is A*b.  Each delta expression and solution update uses
one ordinary source-style TT-round.  This TT adaptation is not a claim that
the untruncated paper's convergence theorem survives fixed-rank compression.

The solver reads only b, A/action, shape, index and spectral bounds.  It does
not read q or a manufactured reference, construct a projected SPD problem,
form an inverse, use sketching, or store a growing Arnoldi basis.
"""
from __future__ import annotations

import math
import time

from experiments.neumann_papertruncation_20261024.shared import core, add_tt, torch, np


def spectral_coefficients(lower, upper):
    """Closed form of paper (4.10) for a=1 and a positive real interval.

    delta_0=c/s**3, delta_k=2*(-r)**k*(c+k*s)/s**3 for k>=1,
    where c=(upper+lower)/2, f=(upper-lower)/2, s=sqrt(lower*upper),
    r=f/(c+s).  Ratios, rather than delta_k themselves, avoid underflow.
    """
    lower, upper = float(lower), float(upper)
    if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower < upper):
        raise ValueError("DCA requires 0 < lower < upper for the nonzero spectrum")
    c, f = (upper+lower)/2, (upper-lower)/2
    s = math.sqrt(lower)*math.sqrt(upper)
    r = f/(c+s)
    return dict(lower=lower, upper=upper, c=c, f=f, s=s, r=r,
                delta0=c/(s*s*s), delta1_over_f=-2/(s*s*s))


def coefficient_ratios(k, spectral):
    """Return delta_k/delta_(k-1), delta_k/delta_(k-2), k>=2.

    k=2 crosses delta_0, whose Chebyshev normalization differs by 2.
    """
    k = int(k)
    if k < 2:
        raise ValueError("DCA recurrence ratios start at k=2")
    c, s, r = (spectral[name] for name in ("c", "s", "r"))
    one = -r*((c+k*s)/(c+(k-1)*s))
    two = r*r*((c+k*s)/(c+(k-2)*s))
    if k == 2:
        two *= 2
    return one, two


def _nbytes(x):
    return sum(g.numel()*g.element_size() for g in x.cores)


def _rank(x):
    return max(x.ranks, default=1)


def _sum_bytes(vectors):
    shape = vectors[0].shape
    return 8*sum((1 if mu == 0 else sum(x.cores[mu].shape[0] for x in vectors))
                 *n*(1 if mu == len(shape)-1 else sum(x.cores[mu].shape[2] for x in vectors))
                 for mu, n in enumerate(shape))


def _combine(terms):
    result = None
    for coefficient, vector in terms:
        if coefficient == 0:
            continue
        term = core.scale_left(vector, coefficient)
        result = term if result is None else add_tt(result, term)
    return core.zero_tt(terms[0][1].shape) if result is None else result


def solve(problem, config, hook=None, guard=None):
    """Return (latest complete TT iterate, check history, measured summary).

    ``iterations`` counts solution updates (first update is paper x_(a+1)).
    History/hook rows occur at actual residual checks, not on every update.
    Both the diagnostic checks and hook logging are charged to the clock.
    """
    cfg = dict(config)
    maxit = int(cfg.get("maxit", 50000))
    every = int(cfg.get("check_every", 20))
    eps = float(cfg.get("round_eps", 1e-10))
    cap = min(1000, int(cfg.get("rank_cap", cfg.get("basis_cap", 30))))
    tol = float(cfg.get("stop_tol", 1e-9))
    seconds = float(cfg.get("max_seconds", 1800.))
    workspace = int(float(cfg.get("workspace_mib", 1536))*1024**2)
    if maxit < 1 or every < 1 or cap < 1 or workspace < 1:
        raise ValueError("Positive maxit, check interval, rank cap and workspace required")
    if not (0 <= eps < 1 and 0 < tol < 1 and math.isfinite(seconds) and seconds > 0):
        raise ValueError("Invalid truncation tolerance, stop tolerance or time budget")
    if int(problem.get("index", cfg.get("index", 1))) != 1:
        raise ValueError("This implementation is the a=1 DCA specialization")
    b, action = problem["b"], problem["action"]
    if problem.get("x0") is not None and core.norm_tt(problem["x0"]) != 0:
        raise ValueError("This Drazin benchmark uses x0=0")
    metadata = problem["metadata"]
    spectral = spectral_coefficients(metadata["smallest_positive_eigenvalue"],
                                     metadata["operator_spectral_norm"])
    c, f = spectral["c"], spectral["f"]
    operator = problem.get("operator_cores")
    began = time.perf_counter()
    history = []
    candidate = previous = older = u = None
    completed = applications = rounds = checks = 0
    action_seconds = round_seconds = check_seconds = 0.0
    peak_rank = peak_expression_rank = 1
    last_checked_iteration = 0
    last_checked_residual = None
    status, failure = "iteration_limit", None

    def check(phase, amount):
        if guard is not None:
            guard(phase, int(amount))
        elif amount > workspace:
            raise MemoryError(f"{phase}: predicted additional workspace exceeds configured budget")

    def apply_a(vector):
        nonlocal applications, action_seconds
        if operator is None:
            estimate = 5*_nbytes(vector)
        else:
            estimate = 3*_nbytes(vector)+8*sum(
                a.shape[0]*g.shape[0]*n*a.shape[3]*g.shape[2]
                for n, a, g in zip(vector.shape, operator, vector.cores))
        check("dca_A_action", estimate)
        at = time.perf_counter()
        result = action(vector)
        action_seconds += time.perf_counter()-at
        applications += 1
        return result

    def rounded_expression(terms, phase):
        nonlocal rounds, round_seconds, peak_rank, peak_expression_rank
        active = [(coefficient, vector) for coefficient, vector in terms if coefficient != 0]
        check(phase, 5*_sum_bytes([vector for _, vector in active]))
        at = time.perf_counter()
        expression = _combine(active)
        peak_expression_rank = max(peak_expression_rank, _rank(expression))
        result = core.round_tt(expression, eps, cap)
        round_seconds += time.perf_counter()-at
        rounds += 1
        peak_rank = max(peak_rank, _rank(result))
        return result

    try:
        # Original algorithm's u=A^a r0, a=1 and r0=b. It is not rounded.
        u = apply_a(b)
        check("dca_initial_norm", 4*_nbytes(u))
        denominator = core.norm_tt(u)
        if not math.isfinite(denominator):
            raise FloatingPointError("Nonfinite transformed RHS norm")
        if denominator == 0:
            candidate = core.zero_tt(b.shape)
            status = "zero_transformed_rhs"
        else:
            current = core.zero_tt(b.shape)
            for iteration in range(1, maxit+1):
                if time.perf_counter()-began >= seconds:
                    status = "time_limit"
                    break
                k = iteration-1
                if k == 0:
                    delta = rounded_expression([(spectral["delta0"], u)], "dca_initial_delta_round")
                elif k == 1:
                    au = apply_a(u)
                    factor = spectral["delta1_over_f"]
                    delta = rounded_expression([(factor, au), (-factor*c, u)],
                                               "dca_second_delta_round")
                    del au
                else:
                    one, two = coefficient_ratios(k, spectral)
                    image = apply_a(previous)
                    factor = (2/f)*one
                    delta = rounded_expression([(factor, image), (-factor*c, previous),
                                                (-two, older)], "dca_delta_recurrence_round")
                    del image
                updated = rounded_expression([(1., current), (1., delta)], "dca_solution_update_round")
                # Only a complete delta/update pair commits a new candidate.
                current = candidate = updated
                older, previous = previous, delta
                completed = iteration
                if iteration % every == 0 or iteration == maxit:
                    check_at = time.perf_counter()
                    ax = apply_a(candidate)
                    aax = apply_a(ax)
                    # Retain the fixed transformed RHS, as the convergence
                    # target. This stores no operator power or growing basis.
                    g = u
                    check("dca_native_residual", 4*_sum_bytes([g, aax]))
                    residual = _combine([(1., g), (-1., aax)])
                    relative = core.norm_tt(residual)/denominator
                    check("dca_delta_check_norm", 4*_nbytes(delta))
                    delta_norm = core.norm_tt(delta)
                    checks += 1
                    check_seconds += time.perf_counter()-check_at
                    if not (math.isfinite(relative) and math.isfinite(delta_norm)):
                        raise FloatingPointError("Nonfinite DCA native residual or increment norm")
                    last_checked_iteration, last_checked_residual = iteration, relative
                    row = dict(iteration=iteration, paper_iterate_index=iteration+1,
                        actual_transformed_relative_residual=relative,
                        delta_norm=delta_norm, solution_rank=_rank(candidate), delta_rank=_rank(delta),
                        elapsed_seconds=time.perf_counter()-began,
                        A_vector_applications=applications, round_calls=rounds,
                        native_check=True, native_check_uses_reference=False)
                    history.append(row)
                    if hook is not None:
                        hook(row)
                    del ax, aax, g, residual
                    if relative <= tol:
                        status = "native_transformed_tolerance"
                        break
                    if delta_norm == 0:
                        status = "zero_increment"
                        break
                if time.perf_counter()-began >= seconds:
                    status = "time_limit"
                    break
    except Exception as error:
        status = "resource_limit" if isinstance(error, (MemoryError, OSError)) else "error"
        failure = f"{type(error).__name__}: {error}"
    elapsed = time.perf_counter()-began
    summary = dict(status=status, error=failure, algorithm_seconds=elapsed,
        returned_solution=candidate is not None, iterations=completed,
        iteration_kind="DCA solution update", paper_iterate_index=completed+1,
        maxit=maxit, check_every=every, native_checks=checks,
        last_checked_iteration=last_checked_iteration,
        last_checked_transformed_relative_residual=last_checked_residual,
        latest_transformed_relative_residual=(last_checked_residual if last_checked_iteration==completed else None),
        native_stop="norm(Ab-A^2*x)/norm(Ab) <= stop_tol, measured at configured checks",
        native_stop_tol=tol, A_vector_applications=applications, round_calls=rounds,
        action_seconds=action_seconds, round_seconds=round_seconds,
        native_check_seconds=check_seconds, peak_rank=peak_rank,
        peak_expression_rank=peak_expression_rank,
        final_rank=_rank(candidate) if candidate is not None else None,
        round_eps=eps, rank_cap=cap, index=1, spectral_coefficients=spectral,
        method="Drazin-Chebyshev Acceleration; paper Algorithm 4.1, a=1",
        coefficient_formula="delta0=c/s^3; deltak=2*(-r)^k*(c+k*s)/s^3 for k>=1; ratio recurrence avoids underflow",
        TT_adaptation="one ordinary deterministic TT-round per delta expression and per x update; rank cap may override eps",
        starting_vector="u=Ab, x0=0; paper x_a=x0 with a=1",
        reference_used=False, nullspace_projection=False, spd_reformulation=False,
        preconditioning=False, sketching=False, restarting=False, whitening=False,
        growing_basis_storage=False, dense_global_objects=False,
        timing="all recurrence, rounding, native residual checks and logging included; external post-solve diagnostics excluded")
    return candidate, history, summary
