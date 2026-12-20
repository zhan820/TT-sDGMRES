"""Full-Arnoldi TT-DGMRES with the manuscript's Hessenberg-product model.

Algorithm 2.2 uses j=k+a Arnoldi steps to obtain k correction directions.
Its small matrix is Hbar_j ... Hbar_k; an invariant-subspace breakdown uses
the leading k columns of H_j**(a+1). TT truncation perturbs this model. The
benchmark's explicit user override stops on its model residual, without a
physical-residual acceptance check, and uses deterministic TT-round.

Only TT/MPO cores and small Hessenberg matrices are stored. Per-candidate
diagnostics and nonterminal reconstruction are excluded from algorithm time.
"""
from __future__ import annotations

import math
import time

from .backend import (np, la, torch, core, sum_tt, canonicalize, apply_mpo,
                      make_rounder, effective_rank_cap, tt_norm)


def _field(problem, key, default=None):
    return problem.get(key, default) if isinstance(problem, dict) else getattr(problem, key, default)


def _bytes(x):
    return sum(g.numel() * g.element_size() for g in x.cores)


def _rank(x):
    return max(x.ranks, default=1)


def _formal_sum_bytes(vectors):
    total = 0
    for mu, n in enumerate(vectors[0].shape):
        left = 1 if mu == 0 else sum(x.cores[mu].shape[0] for x in vectors)
        right = 1 if mu == vectors[0].d - 1 else sum(x.cores[mu].shape[2] for x in vectors)
        total += left * n * right * vectors[0].cores[mu].element_size()
    return total


def hessenberg_product(hessenberg, k, a):
    """Hbar_(k+a) ... Hbar_k, with shape (k+a+1, k)."""
    matrix = hessenberg[:k + 1, :k].copy()
    for ell in range(k + 1, k + a + 1):
        matrix = hessenberg[:ell + 1, :ell] @ matrix
    return matrix


def _cap_counts(audits):
    keys = ("calls", "rank_cap_hits", "forced_rank_cap_acceptances", "tolerance_unmet_calls")
    return {key: sum(int(a.get("stats", {}).get(key, 0)) for a in audits) for key in keys}


def solve_baseline(problem, config=None, observer=None):
    """Return summary/history/solution using m=config['max_iterations'].

    History iteration counts actual Arnoldi actions j, not corrections k.
    No candidate exists during the first a steps unless breakdown occurs.
    An observer may add metrics to its row but must not mutate the TT tensor.
    Its outputs do not affect the model stopping decision.
    """
    config = {} if config is None else dict(config)
    m = int(config.get("max_iterations", 60))
    tol = float(config.get("tolerance", 1e-8))
    basis_eps = float(config.get("basis_round_tolerance", 1e-10))
    update_eps = float(config.get("update_round_tolerance", basis_eps))
    budget = int(config.get("max_basis_bytes", 512 * 1024**2))
    max_seconds = float(config.get("max_seconds", 300.))
    delta_bd = float(config.get("breakdown_relative_tolerance", 64 * np.finfo(float).eps))
    if m < 1 or budget < 1 or tol <= 0 or max_seconds <= 0 or min(basis_eps, update_eps, delta_bd) < 0:
        raise ValueError("Positive budgets/tolerance and nonnegative truncation tolerances are required")
    if not all(math.isfinite(z) for z in (tol, basis_eps, update_eps, delta_bd)):
        raise ValueError("Tolerances must be finite")
    A, b = tuple(_field(problem, "operator_cores")), _field(problem, "b")
    a = int(_field(problem, "index"))
    if a < 0 or a != _field(problem, "index"):
        raise ValueError("The Drazin index must be a nonnegative integer")
    shape = tuple(_field(problem, "shape", b.shape))
    seed = int(config.get("seed", 20261023))
    seeds = dict(basis_round=int(config.get("round_seed", seed + 307)),
                 update_round=int(config.get("update_seed", seed + 401)))
    cap = effective_rank_cap(config, "deterministic")
    rounder = make_rounder("deterministic", seeds["basis_round"], config)
    xbase = _field(problem, "x0")
    if xbase is None:
        xbase = core._ttn_zero(shape)
    solution = last_candidate = xbase
    history, events, basis, seed_audits = [], [], [], []
    hessenberg = np.zeros((m + a + 1, m + a))
    started = time.perf_counter()
    excluded = diagnostics_seconds = reconstruction_seconds = actual_update_seconds = 0.
    setup_seconds = 0.
    diagnostic_failures = attempted = arnoldi_actions = completed_steps = returned_iteration = 0
    diagnostic_reconstruction_failures = 0
    setup_actions = peak_rank = peak_basis_bytes = warmup_steps = 0
    last_reconstruction_seconds = 0.
    last_candidate_charged = True
    last_candidate_iteration = 0
    last_candidate_row = None
    beta_true = beta_model = fixed_norm = None
    starting_defect = 0.
    status, error = "iteration_limit", None
    start_info = None

    def seconds():
        return time.perf_counter() - started - excluded

    def action(x, compact=False):
        predicted = sum(h.shape[0] * g.shape[0] * h.shape[1] * h.shape[3] *
                        g.shape[2] * g.element_size() for h, g in zip(A, x.cores))
        if predicted > budget:
            raise MemoryError("Arnoldi/setup operator image exceeds max_basis_bytes")
        value = apply_mpo(A, x)
        return canonicalize(value) if compact else value

    def setup_action(x, exponent):
        nonlocal setup_actions
        for _ in range(exponent):
            x = action(x, compact=True)
            setup_actions += 1
        return x

    def reconstruct(vectors, coefficients, step):
        updater = make_rounder("deterministic", seeds["update_round"] + step, config)
        value = xbase
        for vi, yi in zip(vectors, coefficients):
            if float(yi) == 0.:
                continue
            if _formal_sum_bytes([value, vi]) > budget:
                raise MemoryError("Sequential solution TT update exceeds max_basis_bytes")
            value = updater.sum_round([value, vi], [1., float(yi)], update_eps)
        audit = dict(stats=dict(getattr(updater, "stats", {})),
                     last_info=dict(getattr(updater, "last_info", {})))
        return value, audit

    def emit(value, row):
        nonlocal diagnostics_seconds, diagnostic_failures, excluded
        begin = time.perf_counter()
        if observer is not None and value is not None:
            try:
                additions = observer(value, row)
                if isinstance(additions, dict):
                    row.update(additions)
            except Exception as exc:
                diagnostic_failures += 1
                row["diagnostic_error"] = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - begin
        diagnostics_seconds += elapsed
        excluded += elapsed
        row["diagnostic_seconds"] = elapsed
        history.append(row)

    try:
        ab = setup_action(b, a)
        fixed_norm = float(tt_norm(ab))
        if float(tt_norm(xbase)) == 0.:
            g = ab
        else:
            ax = setup_action(xbase, 1)
            if _formal_sum_bytes([b, ax]) > budget:
                raise MemoryError("Initial residual TT sum exceeds max_basis_bytes")
            g = setup_action(canonicalize(sum_tt([b, ax], [1., -1.])), a)
        beta_true = float(tt_norm(g))
        if not math.isfinite(beta_true) or not math.isfinite(fixed_norm):
            raise FloatingPointError("Nonfinite initial transformed residual")
        threshold = tol * fixed_norm
        if fixed_norm == 0.:
            solution = core._ttn_zero(shape)
            status = "zero_transformed_rhs"
        elif beta_true <= threshold:
            status = "converged"
        else:
            direction = g
            if cap is not None and _rank(g) > cap:
                direction = rounder.round(g, basis_eps)
                start_info = dict(getattr(rounder, "last_info", {}))
                starting_defect = float(start_info.get("absolute_error", 0.))
                seed_audits.append(dict(cycle=0, input_rank=_rank(g),
                    output_rank=_rank(direction), rounding=start_info))
            beta_model = float(tt_norm(direction))
            if not math.isfinite(beta_model) or beta_model == 0.:
                raise FloatingPointError("Rank-capped initial direction is zero or nonfinite")
            basis = [direction.scaled(1. / beta_model)]
            peak_rank, peak_basis_bytes = _rank(basis[0]), _bytes(basis[0])
            setup_seconds = seconds()
            for j in range(1, m + a + 1):
                if seconds() >= max_seconds:
                    status = "time_limit"
                    break
                active_bytes = sum(_bytes(v) for v in basis)
                peak_basis_bytes = max(peak_basis_bytes, active_bytes)
                if active_bytes > budget:
                    raise MemoryError("Active TT basis storage exceeds max_basis_bytes")
                attempted = j
                raw = action(basis[j - 1])
                arnoldi_actions += 1
                gamma = float(tt_norm(raw))
                w = rounder.round(raw, basis_eps)
                del raw
                for i in range(j):
                    coefficient = float(core.ttn_inner(basis[i], w))
                    hessenberg[i, j - 1] = coefficient
                    if _formal_sum_bytes([w, basis[i]]) + active_bytes > budget:
                        raise MemoryError("Full Arnoldi TT projection exceeds max_basis_bytes")
                    w = rounder.sum_round([w, basis[i]], [1., -coefficient], basis_eps)
                hnext = float(tt_norm(w))
                if not math.isfinite(hnext) or not math.isfinite(gamma):
                    raise FloatingPointError("Nonfinite Arnoldi residual norm")
                hessenberg[j, j - 1] = hnext
                completed_steps = j
                breakdown = hnext <= delta_bd * gamma
                if breakdown:
                    k = min(j, m)
                    matrix = np.linalg.matrix_power(hessenberg[:j, :j], a + 1)[:, :k]
                    model_kind = "invariant_subspace_H_power"
                elif j <= a:
                    basis.append(w.scaled(1. / hnext))
                    peak_rank = max(peak_rank, _rank(basis[-1]))
                    warmup_steps += 1
                    continue
                else:
                    k = j - a
                    matrix = hessenberg_product(hessenberg, k, a)
                    model_kind = "Hessenberg_product"
                rhs = np.zeros(matrix.shape[0])
                rhs[0] = beta_model
                if not np.isfinite(matrix).all():
                    raise FloatingPointError("Nonfinite Hessenberg product")
                coefficients, _, ls_rank, _ = la.lstsq(matrix, rhs, lapack_driver="gelsd",
                                                       check_finite=False)
                residual_norm = float(la.norm(matrix @ coefficients - rhs))
                converged = residual_norm <= threshold
                final = converged or k == m or breakdown
                step_events = ["Arnoldi_breakdown"] if breakdown else []
                if converged:
                    status = "converged"
                elif breakdown:
                    status = "breakdown"
                begin = time.perf_counter()
                reconstruction_error = None
                update_audit = {}
                try:
                    candidate, update_audit = reconstruct(basis[:k], coefficients, j)
                except Exception as exc:
                    if final:
                        actual_update_seconds += time.perf_counter() - begin
                        raise
                    # A nonterminal tensor exists only for offline diagnostics.
                    # Its failure must not alter the Arnoldi/model trajectory.
                    candidate = None
                    diagnostic_reconstruction_failures += 1
                    reconstruction_error = f"{type(exc).__name__}: {exc}"
                elapsed = time.perf_counter() - begin
                if final:
                    actual_update_seconds += elapsed
                else:
                    reconstruction_seconds += elapsed
                    excluded += elapsed
                row = dict(iteration=j, arnoldi_steps=j, correction_dimension=k, cycle=0,
                    algorithm_seconds=seconds(), ls_relative_residual=residual_norm / fixed_norm,
                    ls_residual_norm=residual_norm, rank=_rank(candidate) if candidate is not None else None,
                    basis_rank=_rank(basis[j - 1]), basis_condition=None, auxiliary_rank=None,
                    ls_rank=int(ls_rank), orthogonalization="full_MGS",
                    whitening_active=False, completed_restarts=0, events=step_events,
                    reconstruction_seconds=elapsed, reconstruction_charged_to_algorithm=final,
                    active_basis_bytes=active_bytes, next_basis_generated=not final,
                    max_tt_rank=cap, seed_rounding=start_info if not history else None,
                    basis_rounding_stats=dict(rounder.stats), image_rounding_stats=None,
                    update_rounding=update_audit, residual_model=model_kind,
                    initial_true_beta=beta_true, initial_model_beta=beta_model,
                    initial_rhs_truncation_error=starting_defect)
                if reconstruction_error is not None:
                    row["diagnostic_reconstruction_error"] = reconstruction_error
                    row["backward_error"] = None
                if candidate is not None:
                    last_candidate = candidate
                    last_candidate_iteration = j
                    last_candidate_row = row
                    last_reconstruction_seconds, last_candidate_charged = elapsed, final
                emit(candidate, row)
                events.extend(dict(iteration=j, cycle=0, event=e) for e in step_events)
                if candidate is not None:
                    solution, returned_iteration = candidate, j
                if final:
                    break
                basis.append(w.scaled(1. / hnext))
                peak_rank = max(peak_rank, _rank(basis[-1]))
    except Exception as exc:
        status = "memory_limit" if isinstance(exc, MemoryError) else "failed"
        error = f"{type(exc).__name__}: {exc}"
        solution = last_candidate
        returned_iteration = last_candidate_iteration

    # A previously diagnostic candidate becomes the actual return after a
    # resource stop. Charge precisely its already-performed reconstruction.
    if last_candidate_row is not None and not last_candidate_charged:
        excluded -= last_reconstruction_seconds
        reconstruction_seconds -= last_reconstruction_seconds
        actual_update_seconds += last_reconstruction_seconds
        last_candidate_row["reconstruction_charged_to_algorithm"] = True
        last_candidate_row["algorithm_seconds"] += last_reconstruction_seconds
    if setup_seconds == 0.:
        setup_seconds = seconds()
    actual_audits = [r["update_rounding"] for r in history if r["reconstruction_charged_to_algorithm"]]
    diagnostic_audits = [r["update_rounding"] for r in history if not r["reconstruction_charged_to_algorithm"]]
    summary = dict(method="tt_dgmres", status=status, error=error,
        iterations=arnoldi_actions, attempted_iterations=attempted,
        completed_arnoldi_steps=completed_steps, returned_iteration=returned_iteration,
        correction_dimension=history[-1]["correction_dimension"] if history else 0,
        returned_correction_dimension=last_candidate_row["correction_dimension"] if last_candidate_row else 0,
        history_count=len(history), warmup_steps_without_candidate=warmup_steps,
        maximum_correction_dimension=m, maximum_arnoldi_steps=m + a,
        iteration_axis="Arnoldi_steps_j_including_a_steps_before_first_regular_candidate",
        setup_operator_actions=setup_actions, algorithm_seconds=seconds(),
        wall_seconds=time.perf_counter() - started, diagnostic_seconds=diagnostics_seconds,
        diagnostic_failures=diagnostic_failures, diagnostic_reconstruction_seconds=reconstruction_seconds,
        diagnostic_reconstruction_failures=diagnostic_reconstruction_failures,
        actual_update_seconds=actual_update_seconds, setup_seconds=setup_seconds,
        power_setup_seconds=0., power_cache_status="disabled_for_baseline", power_cache_core_bytes=0,
        completed_restarts=0, whitening_activations=0, peak_basis_rank=peak_rank,
        peak_basis_bytes=max(peak_basis_bytes, sum(_bytes(v) for v in basis)),
        final_rank=_rank(solution), events=events, seeds=seeds, rounder_stats=dict(rounder.stats),
        image_rounder_stats=None, max_tt_rank=cap,
        rank_cap_policy="accept_at_user_cap_and_report_tolerance_gap",
        rank_cap_scope="rounded vector outputs and generated basis; exact products, RHS, operator and input x0 are not capped",
        seed_rounding_audits=seed_audits, initial_true_beta=beta_true, initial_model_beta=beta_model,
        initial_rhs_truncation_error=starting_defect,
        initial_rhs_model="rank_capped_transformed_residual" if start_info else "original_transformed_residual",
        actual_update_rounding=_cap_counts(actual_audits), diagnostic_update_rounding=_cap_counts(diagnostic_audits),
        actual_update_audits=actual_audits, image_round_tolerance=None, image_qr_dropped_column_norms=[],
        least_squares="Arnoldi_Hessenberg_product", least_squares_has_image_truncation=False,
        least_squares_has_Arnoldi_truncation=True, solution_assembly="sequential_TT_round",
        stopping_criterion="Hessenberg_model_transformed_residual", observer_affects_stopping=False,
        manuscript_overrides=["deterministic_TT_round", "no_physical_residual_acceptance_check"])
    return dict(summary=summary, history=history, solution=solution)
