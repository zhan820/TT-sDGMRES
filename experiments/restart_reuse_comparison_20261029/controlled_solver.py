"""Isolated four-arm restart/operator-reuse comparison.

Adapted from the frozen five-case solver snapshot beside this file. All arms
use ell=1 and the same deterministic TT-round and sequential solution update.
Only restart/monitoring and exact Kronecker-sum power reuse are switched.
Whitening and direction selection are disabled. Diagnostic observations never
affect stopping; their reconstruction and evaluation costs are excluded and
reported. All actual updates, setup/probes, and restart work are included.
"""
from __future__ import annotations

import math
import time

from experiments.five_case_comparison_20261023.backend import (
    np, la, torch, core, sum_tt, canonicalize, apply_mpo, mpo_power,
    make_sketch, apply_operator_chain, make_rounder, effective_rank_cap, tt_norm,
)
from experiments.five_case_comparison_20261023.stability_controls import IncrementalSketchQR, choose_operator_cache
from experiments.adaptive_ttstack_20261027.solver import fused_operator_chain as apply_operator_chain


METHODS = ("plain", "reuse_only", "restart_only", "restart_reuse")
SUPPORTED_METHODS = METHODS


def exact_kronsum_power(operator, exponent, budget=256*1024**2):
    """Exact cumulative-degree MPO for a validated upper rank-two sum.

    Source states have first core [I,M], middle [[I,M],[0,I]], last
    [M,I]^T. The output sums all degree-p multinomial terms with bond p+1.
    Unsupported MPO layouts are rejected rather than approximated.
    """
    p = int(exponent)
    if p != exponent or p < 1 or len(operator) < 2:
        raise ValueError("Require integer exponent >=1 and order >=2")
    locals_ = []
    for mu, h in enumerate(operator):
        n = h.shape[1]
        wanted = (1 if mu == 0 else 2, n, n, 1 if mu == len(operator)-1 else 2)
        if tuple(h.shape) != wanted or h.dtype != torch.float64 or h.device.type != "cpu":
            raise ValueError("Unsupported canonical Kronecker-sum MPO")
        eye = torch.eye(n, dtype=h.dtype)
        expected = torch.zeros_like(h)
        if mu == 0:
            matrix = h[0, :, :, 1]
            expected[0, :, :, 0], expected[0, :, :, 1] = eye, matrix
        elif mu == len(operator)-1:
            matrix = h[0, :, :, 0]
            expected[0, :, :, 0], expected[1, :, :, 0] = matrix, eye
        else:
            matrix = h[0, :, :, 1]
            expected[0, :, :, 0], expected[1, :, :, 1] = eye, eye
            expected[0, :, :, 1] = matrix
        if not torch.equal(h, expected) or not bool(torch.isfinite(h).all()):
            raise ValueError("Unsupported canonical Kronecker-sum blocks")
        locals_.append(matrix)
    count = sum((1 if mu == 0 else p+1)*m.shape[0]*m.shape[1]*
                (1 if mu == len(locals_)-1 else p+1)*8
                for mu, m in enumerate(locals_))
    if count > budget:
        raise MemoryError("Exact Kronecker-sum power exceeds its core budget")
    result = []
    for mu, m in enumerate(locals_):
        powers = [torch.eye(m.shape[0], dtype=m.dtype)]
        for k in range(1, p+1):
            powers.append((powers[-1] @ m)/k)
        h = torch.zeros(p+1, m.shape[0], m.shape[1], p+1, dtype=m.dtype)
        for alpha in range(p+1):
            for beta in range(alpha, p+1):
                h[alpha, :, :, beta] = powers[beta-alpha]
        if mu == 0:
            h = h[0:1].clone()
            h *= math.factorial(p)
        if mu == len(locals_)-1:
            h = h[:, :, :, p:p+1].clone()
        if not bool(torch.isfinite(h).all()):
            raise FloatingPointError("Nonfinite Kronecker-sum power core")
        result.append(h.contiguous())
    return tuple(result)


def _field(problem, name, default=None):
    return problem.get(name, default) if isinstance(problem, dict) else getattr(problem, name, default)


def _array(x):
    return x.detach().cpu().numpy().copy() if isinstance(x, torch.Tensor) else np.asarray(x, dtype=float)


def _bytes(x):
    return sum(g.numel() * g.element_size() for g in x.cores)


def _rank(x):
    return max(x.ranks, default=1)


def _formal_sum_bytes(vectors):
    if not vectors:
        return 0
    total = 0
    for mu, n in enumerate(vectors[0].shape):
        left = 1 if mu == 0 else sum(x.cores[mu].shape[0] for x in vectors)
        right = 1 if mu == vectors[0].d - 1 else sum(x.cores[mu].shape[2] for x in vectors)
        total += left * n * right * 8
    return total


class _Timer:
    def __init__(self):
        self.start = time.perf_counter()
        self.excluded = 0.0

    def seconds(self):
        return time.perf_counter() - self.start - self.excluded


def solve(problem, method, config=None, observer=None, acceptance_evaluator=None):
    """Return {summary, history, solution}; observer(candidate, row) adds metrics.

    Optional acceptance_evaluator(candidate, row) enables actual-error stopping
    at shared global checkpoints, ignoring small-model convergence alone. It
    returns a scalar backward error or a dict containing spectral_backward_error,
    backward_error, or eta. All acceptance evaluation and required reconstruction
    work is charged, while observer-only diagnostic work remains excluded.

    Required problem fields: operator_cores, b, index, shape. Optional x0 is
    accepted; the benchmark uses zero initial guesses. An observer must never
    alter candidate TT cores. A returned dictionary from it is merged into row.
    """
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unknown method {method!r}; choose {SUPPORTED_METHODS}")
    config = {} if config is None else dict(config)
    maxit = int(config.get("max_iterations", 60))
    cycle_length = int(config.get("cycle_length", 40))
    tol = float(config.get("tolerance", 1e-8))
    actual_mode = acceptance_evaluator is not None
    actual_target = float(config.get("actual_target", 1e-8))
    monitor_every = int(config.get("monitor_every", 8))
    if monitor_every < 1 or not math.isfinite(actual_target) or not 0 < actual_target < 1:
        raise ValueError("monitor_every must be positive and actual_target must be in (0,1)")
    basis_eps = float(config.get("basis_round_tolerance", 1e-10))
    update_eps = float(config.get("update_round_tolerance", basis_eps))
    image_eps = config.get("image_round_tolerance")
    image_eps = basis_eps if image_eps is None else float(image_eps)
    budget = int(config.get("max_basis_bytes", 512 * 1024**2))
    max_seconds = float(config.get("max_seconds", 300))
    white_threshold = math.inf  # Whitening is disabled in every arm.
    restart_threshold = float(config.get("restart_threshold", 1e6))
    max_restarts = int(config.get("max_restarts", 4))
    rescue_after = maxit + 1  # Direction selection is disabled in every arm.
    rescue_directions = int(config.get("rescue_directions", 4))
    seed = int(config.get("seed", 20261023))
    seeds = dict(sketch=int(config.get("sketch_seed", seed + 101)),
                 auxiliary=int(config.get("auxiliary_seed", seed + 211)),
                 basis_round=int(config.get("round_seed", seed + 307)),
                 update_round=int(config.get("update_seed", seed + 401)))
    if min(maxit, cycle_length, budget, rescue_directions) < 1 or max_restarts < 0:
        raise ValueError("Iteration limits, memory budget and selection budget must be positive")
    if min(tol, basis_eps, update_eps, image_eps, max_seconds, white_threshold) <= 0:
        raise ValueError("Tolerances and runtime limits must be positive")
    if int(config.get("power_cache_probe_repeats", 3)) < 1:
        raise ValueError("power_cache_probe_repeats must be positive")
    A = tuple(_field(problem, "operator_cores"))
    b = _field(problem, "b")
    a = int(_field(problem, "index"))
    shape = tuple(_field(problem, "shape", b.shape))
    if a < 0 or a != _field(problem, "index"):
        raise ValueError("The Drazin index must be a nonnegative integer")
    accelerated = method in ("restart_only", "restart_reuse")
    reuse_enabled = method in ("reuse_only", "restart_reuse")
    plain_ell1 = not accelerated
    local_orthogonalization = True
    sketched = True
    round_kind = "deterministic"
    rank_cap = effective_rank_cap(config, round_kind)
    timer = _Timer()
    rounder = make_rounder(round_kind, seeds["basis_round"], config)
    image_rounder = None
    history, events = [], []
    diagnostics_seconds = reconstruction_seconds = actual_update_seconds = 0.0
    acceptance_seconds = 0.0
    acceptance_calls = acceptance_reconstruction_calls = 0
    acceptance_reconstruction_seconds = 0.0
    acceptance_last_value = None
    diagnostic_failures = 0
    diagnostic_reconstruction_failures = 0
    setup_seconds = power_setup_seconds = 0.0
    peak_rank = peak_basis_bytes = 0
    completed_restarts = whitening_count = 0
    cycle = iteration = 0
    power_cache = None
    power_candidate = None
    cache_decision = None
    cache_probe_seconds = 0.0
    prefetched_image = None
    power_cache_status = "not_requested"
    solution = _field(problem, "x0")
    if solution is None:
        solution = core.TTN([torch.zeros((1, n, 1), dtype=torch.float64)
                             if j == 0 else torch.ones((1, n, 1), dtype=torch.float64)
                             for j, n in enumerate(shape)])
    xbase = solution
    returned_iteration = 0
    status, error = "iteration_limit", None
    last_candidate = solution
    last_candidate_iteration = 0
    last_candidate_reconstruction = 0.0
    last_candidate_charged = True
    last_reconstruction_audit = {}
    extra_actual_update_audits = []
    seed_rounding_audits = []
    image_qr = None
    basis = []

    def guarded_sum(vectors, weights):
        if _formal_sum_bytes(vectors) > budget:
            raise MemoryError("Exact TT sum exceeds max_basis_bytes")
        return sum_tt(vectors, weights)

    def action(x, exponent, compact=False):
        result = x
        for _ in range(exponent):
            predicted = sum(h.shape[0] * g.shape[0] * h.shape[1] *
                            h.shape[3] * g.shape[2] * 8 for h, g in zip(A, result.cores))
            if predicted > budget:
                raise MemoryError("Untruncated operator image exceeds max_basis_bytes")
            result = apply_mpo(A, result)
            if compact:
                result = canonicalize(result)
        return result

    def transformed_residual(x):
        # QR at every layer prevents avoidable formal bond growth. This does
        # not impose the rank cap or SVD-truncate the true cycle RHS.
        residual = canonicalize(guarded_sum([b, action(x, 1, compact=True)], [1, -1]))
        return action(residual, a, compact=True)

    def rounding_audit(obj):
        return dict(stats=dict(getattr(obj, "stats", {})),
                    last_info=dict(getattr(obj, "last_info", {})))

    def total_cap_counts(audits):
        keys = ("calls", "rank_cap_hits", "forced_rank_cap_acceptances", "tolerance_unmet_calls")
        return {key: sum(int(item.get("stats", {}).get(key, 0)) for item in audits) for key in keys}

    def reconstruct(base, vectors, coefficients, step, purpose="final"):
        nonlocal last_reconstruction_audit
        update_seed = seeds["update_round"] + int(step) + (1_000_003 if purpose == "restart" else 0)
        update_rounder = make_rounder(round_kind, update_seed, config)
        if True:  # All actual/diagnostic updates use identical ordered TT-round.
            # Algorithm 3.1 accumulates the final solution in basis order,
            # applying the method's rounder after each two-term addition.
            candidate = base
            for vi, yi in zip(vectors, coefficients):
                if float(yi) == 0.0:
                    continue
                if round_kind == "deterministic" and _formal_sum_bytes([candidate, vi]) > budget:
                    raise MemoryError("Sequential solution TT update exceeds max_basis_bytes")
                candidate = update_rounder.sum_round(
                    [candidate, vi], [1.0, float(yi)], update_eps)
        else:
            # Section 3.2 Eq. (3.11) specifies a separate fused restart sum.
            candidate = update_rounder.sum_round([base] + list(vectors),
                                                [1.0] + list(coefficients), update_eps)
        last_reconstruction_audit = rounding_audit(update_rounder)
        last_reconstruction_audit["purpose"] = purpose
        return candidate

    def emit(candidate, row):
        nonlocal diagnostics_seconds, diagnostic_failures
        begin = time.perf_counter()
        if observer is not None and candidate is not None:
            try:
                result = observer(candidate, row)
                if isinstance(result, dict):
                    row.update(result)
            except Exception as exc:
                diagnostic_failures += 1
                row["diagnostic_error"] = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - begin
        diagnostics_seconds += elapsed
        timer.excluded += elapsed
        row["diagnostic_seconds"] = elapsed
        history.append(row)

    try:
        rows = int(config.get("sketch_rows", 128))
        aux_rows = int(config.get("auxiliary_rows", 128))
        block_rank = int(config.get("sketch_block_rank", 8))
        workspace = int(config.get("sketch_workspace_bytes", 64 * 1024**2))
        if sketched and rows < (min(cycle_length, maxit) if accelerated else maxit) + 1:
            raise ValueError("sketch_rows must exceed the largest cycle basis dimension")
        if accelerated and aux_rows < min(cycle_length, maxit):
            raise ValueError("auxiliary_rows must cover the largest cycle basis dimension")
        S = make_sketch(shape, rows, seeds["sketch"], block_rank, workspace) if sketched else None
        theta = make_sketch(shape, aux_rows, seeds["auxiliary"], block_rank, workspace) if accelerated else None
        if reuse_enabled:
            begin = time.perf_counter()
            try:
                power_candidate = exact_kronsum_power(A, a + 1, int(config.get("power_cache_bytes", 256 * 1024**2)))
                power_cache_status = "awaiting_amortization_probe"
            except MemoryError:
                power_cache_status = "direct_chain_budget_fallback"
            power_setup_seconds = time.perf_counter() - begin
        else:
            power_cache_status = "not_requested"
        fixed_norm = (float(la.norm(_array(apply_operator_chain(S, A, b, a))))
                      if sketched else float(tt_norm(action(b, a))))
        g = transformed_residual(xbase)
        setup_seconds = timer.seconds()
        if fixed_norm == 0:
            # Zero RHS in the transformed equation uses an absolute criterion.
            denominator = 1.0
        else:
            denominator = fixed_norm

        emit(solution, dict(iteration=0, algorithm_seconds=0.0, cycle=0, cycle_iteration=0,
                            ls_relative_residual=1.0, completed_restarts=0, events=[], initial=True))

        while iteration < maxit:
            beta = float(tt_norm(g))
            if beta == 0:
                status = "zero_transformed_residual"
                solution = xbase
                break
            initial_direction = g
            initial_rounding = None
            direction_norm = beta
            if rank_cap is not None and _rank(initial_direction) > rank_cap:
                initial_direction = rounder.round(g, basis_eps)
                direction_norm = float(tt_norm(initial_direction))
                initial_rounding = dict(getattr(rounder, "last_info", {}))
                seed_rounding_audits.append(dict(cycle=cycle, input_rank=_rank(g),
                    output_rank=_rank(initial_direction), rounding=initial_rounding))
            if not math.isfinite(direction_norm) or direction_norm == 0:
                raise FloatingPointError("Rank-capped starting direction is zero or nonfinite")
            basis = [initial_direction.scaled(1 / direction_norm)]
            if power_candidate is not None:
                # Sample actual direct contractions on the first stored basis
                # vector. No TT rounding or new random draws enter this probe.
                probe_start = time.perf_counter()
                cached_times, chain_times = [], []
                for _ in range(int(config.get("power_cache_probe_repeats", 3))):
                    probe_begin = time.perf_counter()
                    probe_chain_image = _array(apply_operator_chain(S, A, basis[0], a + 1))
                    chain_times.append(time.perf_counter() - probe_begin)
                    probe_begin = time.perf_counter()
                    probe_cache_image = _array(apply_operator_chain(S, power_candidate, basis[0], 1))
                    cached_times.append(time.perf_counter() - probe_begin)
                cache_probe_seconds = time.perf_counter() - probe_start
                expected = config.get("power_cache_expected_uses")
                expected = maxit if expected is None else int(expected)
                cache_decision = choose_operator_cache(
                    preparation_seconds=power_setup_seconds,
                    cached_apply_seconds=cached_times, chain_apply_seconds=chain_times,
                    expected_uses=expected,
                    cache_bytes=sum(h.numel()*h.element_size() for h in power_candidate),
                    memory_budget_bytes=int(config.get("power_cache_bytes", 256 * 1024**2)))
                cache_decision["expected_uses_source"] = "iteration_limit" if config.get("power_cache_expected_uses") is None else "configured"
                cache_decision["probe_seconds"] = cache_probe_seconds
                if cache_decision["use_cache"]:
                    power_cache = power_candidate
                    power_cache_status = "exact_cached_kronsum_MPO"
                    prefetched_image = probe_cache_image
                else:
                    power_cache_status = "direct_chain_amortization_fallback"
                    prefetched_image = probe_chain_image
                power_candidate = None
                setup_seconds = timer.seconds()
            columns, auxiliary_columns = [], []
            rhs = _array(S.apply(g)) if sketched else None
            if accelerated:
                auxiliary_columns.append(_array(theta.apply(basis[0])))
                monitor = IncrementalSketchQR(rows=aux_rows)
                monitor_state = monitor.append(auxiliary_columns[-1])
            white_active = False
            best_relative, best_y, best_k, best_iteration = math.inf, None, 0, None
            rescue_active = accelerated and completed_restarts >= rescue_after
            restart_requested = False

            for k in range(1, (cycle_length if accelerated else maxit) + 1):
                if iteration >= maxit:
                    break
                if timer.seconds() >= max_seconds:
                    status = "time_limit"
                    break
                active_bytes = sum(_bytes(v) for v in basis)
                if image_qr is not None:
                    active_bytes += image_qr.storage_bytes
                peak_basis_bytes = max(peak_basis_bytes, active_bytes)
                if active_bytes > budget:
                    raise MemoryError("Active TT basis storage exceeds max_basis_bytes")
                iteration += 1
                step_events = []
                v = basis[-1]
                u = action(v, 1)
                u_norm = float(tt_norm(u))
                if prefetched_image is not None:
                    image, prefetched_image = prefetched_image, None
                else:
                    image = (_array(apply_operator_chain(S, power_cache, v, 1)) if power_cache is not None
                             else _array(apply_operator_chain(S, A, v, a + 1)))
                columns.append(image)
                matrix = np.column_stack(columns)

                condition = None
                auxiliary_rank = k
                triangular = None
                if accelerated:
                    Z = np.column_stack(auxiliary_columns)
                    triangular = monitor_state["triangular"]
                    auxiliary_rank = monitor_state["rank"]
                    condition = monitor_state["condition"]
                if sketched:
                    if white_active and auxiliary_rank == k:
                        C = la.solve_triangular(triangular.T, matrix.T, lower=True, check_finite=False).T
                        z, _, ls_rank, _ = la.lstsq(C, rhs, lapack_driver="gelsd", check_finite=False)
                        y = la.solve_triangular(triangular, z, check_finite=False)
                    else:
                        y, _, ls_rank, _ = la.lstsq(matrix, rhs, lapack_driver="gelsd", check_finite=False)
                    residual_norm = float(la.norm(matrix @ y - rhs))
                if not np.all(np.isfinite(y)) or not math.isfinite(residual_norm):
                    raise FloatingPointError("Nonfinite least-squares result")
                relative = residual_norm / denominator
                # Check the current small problem before activating a new
                # stabilization, as required after Eq. (3.10).
                if accelerated and relative > tol and condition >= white_threshold and auxiliary_rank == k and not white_active:
                    white_active = True
                    whitening_count += 1
                    step_events.append("whitening_on")
                    C = la.solve_triangular(triangular.T, matrix.T, lower=True, check_finite=False).T
                    z, _, ls_rank, _ = la.lstsq(C, rhs, lapack_driver="gelsd", check_finite=False)
                    y = la.solve_triangular(triangular, z, check_finite=False)
                    residual_norm = float(la.norm(matrix @ y - rhs))
                    if not np.all(np.isfinite(y)) or not math.isfinite(residual_norm):
                        raise FloatingPointError("Nonfinite whitened least-squares result")
                    relative = residual_norm / denominator
                if relative < best_relative:
                    best_relative, best_y, best_k, best_iteration = relative, y.copy(), k, iteration

                # With actual acceptance enabled, a tiny projected residual is
                # insufficient both for stopping and for suppressing the next
                # direction. All arms use the same global acceptance schedule.
                converged = not actual_mode and relative <= tol
                # Condition/rank/cycle triggers are already known. Do not
                # construct a next direction that will be discarded on restart.
                known_restart = accelerated and not converged and iteration < maxit and (
                    auxiliary_rank < k or condition >= restart_threshold or k >= cycle_length)
                need_next = not converged and iteration < maxit and not known_restart
                # Plain ell=1 variants share the same image objective and
                # rounders, but never allocate Theta, monitor conditioning,
                # whiten, restart, select old directions, or cache A powers.
                orthogonalization = ("full_MGS" if not local_orthogonalization else
                                     "pinv_top_q" if rescue_active else "ell_1")
                hnext = None
                if not need_next:
                    w = None
                elif not local_orthogonalization:
                    w = rounder.round(u, basis_eps)
                    for vi in basis:
                        coefficient = float(core.ttn_inner(vi, w))
                        w = rounder.sum_round([w, vi], [1, -coefficient], basis_eps)
                    orthogonalization = "full_MGS"
                elif rescue_active:
                    c, _, _, _ = la.lstsq(Z, _array(theta.apply(u)), lapack_driver="gelsd", check_finite=False)
                    chosen = np.argsort(-np.abs(c), kind="stable")[:min(rescue_directions, k)]
                    w = rounder.sum_round([u] + [basis[i] for i in chosen],
                                          [1.0] + [-float(c[i]) for i in chosen], basis_eps)
                    orthogonalization = "pinv_top_q"
                else:
                    coefficient = float(core.ttn_inner(v, u))
                    w = rounder.sum_round([u, v], [1, -coefficient], basis_eps)
                    orthogonalization = "ell_1"
                if w is not None:
                    hnext = float(tt_norm(w))
                if hnext is not None and not math.isfinite(hnext):
                    raise FloatingPointError("Nonfinite next-vector norm")
                peak_rank = max(peak_rank, _rank(v), _rank(w) if w is not None else 1)
                breakdown = hnext is not None and hnext <= float(config.get("breakdown_relative_tolerance", 64 * np.finfo(float).eps)) * max(u_norm, np.finfo(float).tiny)
                needs_restart = known_restart or (accelerated and not converged
                    and iteration < maxit and breakdown)
                final = converged or iteration >= maxit or (breakdown and not accelerated)
                if needs_restart and completed_restarts >= max_restarts:
                    final, needs_restart, status = True, False, "restart_limit"
                if needs_restart:
                    restart_requested = True
                    reason = ("rank_loss" if auxiliary_rank < k else "condition"
                              if condition >= restart_threshold else "breakdown" if breakdown else "cycle_length")
                    step_events.append("restart_" + reason)
                if converged:
                    status = "converged"
                elif final and status != "restart_limit":
                    status = "breakdown" if breakdown else "iteration_limit"

                begin = time.perf_counter()
                reconstruction_error = None
                try:
                    acceptance_due = actual_mode and (iteration == 1 or iteration % monitor_every == 0 or iteration == maxit)
                    due = final or restart_requested or iteration % monitor_every == 0 or iteration == 1
                    candidate = reconstruct(xbase, basis, y, iteration) if due else None
                except Exception as exc:
                    if final:
                        raise
                    # A diagnostic-only reconstruction must not prevent the
                    # actual fused restart or further basis generation.
                    candidate = None
                    reconstruction_error = f"{type(exc).__name__}: {exc}"
                    diagnostic_reconstruction_failures += 1
                    last_reconstruction_audit = {"purpose": "diagnostic",
                        "error": reconstruction_error, "stats": {}}
                reconstruction_elapsed = time.perf_counter() - begin
                # Reuse the diagnostic iterate exactly when it is the update.
                use_current = final
                if use_current:
                    actual_update_seconds += reconstruction_elapsed
                else:
                    reconstruction_seconds += reconstruction_elapsed
                    timer.excluded += reconstruction_elapsed
                if candidate is not None:
                    last_candidate = candidate
                    last_candidate_iteration = iteration
                    last_candidate_reconstruction = reconstruction_elapsed
                    last_candidate_charged = use_current
                row = dict(iteration=iteration, algorithm_seconds=timer.seconds(), cycle=cycle,
                           cycle_iteration=k, ls_relative_residual=relative,
                           ls_residual_norm=residual_norm, rank=_rank(candidate) if candidate is not None else None,
                           basis_rank=_rank(v), basis_condition=condition,
                           auxiliary_rank=auxiliary_rank if accelerated else None,
                           ls_rank=int(ls_rank), orthogonalization=orthogonalization,
                           whitening_active=bool(white_active and auxiliary_rank == k),
                           completed_restarts=completed_restarts, events=step_events,
                           reconstruction_seconds=reconstruction_elapsed,
                           reconstruction_charged_to_algorithm=use_current,
                           active_basis_bytes=active_bytes,
                           next_basis_generated=bool(w is not None),
                           max_tt_rank=rank_cap,
                           seed_rounding=initial_rounding if k == 1 else None,
                           basis_rounding_stats=dict(rounder.stats),
                           image_rounding_stats=dict(image_rounder.stats) if image_rounder else None,
                           update_rounding=last_reconstruction_audit if candidate is not None else {},
                           diagnostic_checkpoint=candidate is not None)
                if reconstruction_error:
                    row.update(diagnostic_reconstruction_error=reconstruction_error,
                               backward_error=None)
                if accelerated:
                    row["auxiliary_qr_stats"] = dict(monitor.stats)
                if actual_mode and acceptance_due and candidate is not None:
                    # This reconstruction is required to decide whether the
                    # algorithm has met its target, even if it has not. Charge
                    # it once instead of hiding it among plot-only diagnostics.
                    if not use_current:
                        timer.excluded -= reconstruction_elapsed
                        reconstruction_seconds -= reconstruction_elapsed
                        actual_update_seconds += reconstruction_elapsed
                        use_current = True
                        last_candidate_charged = True
                        row["reconstruction_charged_to_algorithm"] = True
                    acceptance_reconstruction_seconds += reconstruction_elapsed
                    acceptance_reconstruction_calls += 1
                    acceptance_calls += 1
                    accept_began = time.perf_counter()
                    try:
                        measured = acceptance_evaluator(candidate, row)
                    finally:
                        acceptance_seconds += time.perf_counter() - accept_began
                    if isinstance(measured, dict):
                        row.update(measured)
                        key = next((key for key in ("spectral_backward_error", "backward_error", "eta")
                                    if key in measured), None)
                        if key is None:
                            raise ValueError("Acceptance evaluator dict lacks a backward-error value")
                        actual_value = float(measured[key])
                    else:
                        actual_value = float(measured)
                    if not math.isfinite(actual_value) or actual_value < 0:
                        raise FloatingPointError("Nonfinite or negative actual acceptance metric")
                    acceptance_last_value = actual_value
                    row.update(acceptance_metric=actual_value, acceptance_target=actual_target,
                               acceptance_evaluated=True, acceptance_seconds=acceptance_seconds,
                               actual_target_met=actual_value <= actual_target)
                    if actual_value <= actual_target:
                        status, final, converged = "actual_target_met", True, True
                        restart_requested = False
                        step_events[:] = [event for event in step_events if not event.startswith("restart_")]
                        row["events"] = step_events
                    row["algorithm_seconds"] = timer.seconds()
                emit(candidate, row)
                events.extend(dict(iteration=iteration, cycle=cycle, event=e) for e in step_events)
                if final:
                    solution, returned_iteration = candidate, iteration
                    break
                if restart_requested:
                    begin = time.perf_counter()
                    solution = reconstruct(xbase, basis[:best_k], best_y, best_iteration, purpose="restart")
                    actual_update_seconds += time.perf_counter() - begin
                    last_reconstruction_audit.update(source_iteration=best_iteration,
                        applied_at_iteration=iteration, assembly="sequential_TT_round",
                        output_rank=_rank(solution))
                    extra_actual_update_audits.append(last_reconstruction_audit)
                    last_candidate = solution
                    last_candidate_iteration = best_iteration
                    last_candidate_charged = True
                    returned_iteration = best_iteration
                    xbase = solution
                    g = transformed_residual(xbase)
                    completed_restarts += 1
                    cycle += 1
                    break
                basis.append(w.scaled(1 / hnext))
                if accelerated:
                    auxiliary_columns.append(_array(theta.apply(basis[-1])))
                    monitor_state = monitor.append(auxiliary_columns[-1])
            if not restart_requested:
                # A soft time limit can fire before the next iteration. The
                # most recent candidate is still returned rather than lost.
                if status == "time_limit" and best_y is not None:
                    begin = time.perf_counter()
                    solution = reconstruct(xbase, basis[:best_k], best_y, best_iteration)
                    actual_update_seconds += time.perf_counter() - begin
                    last_reconstruction_audit.update(source_iteration=best_iteration,
                        applied_at_iteration=iteration, assembly="sequential_TT_round",
                        output_rank=_rank(solution))
                    extra_actual_update_audits.append(last_reconstruction_audit)
                    last_candidate = solution
                    last_candidate_iteration = best_iteration
                    last_candidate_charged = True
                    returned_iteration = best_iteration
                elif status == "time_limit":
                    solution = xbase
                break
    except Exception as exc:
        status = "memory_limit" if isinstance(exc, MemoryError) else "failed"
        error = f"{type(exc).__name__}: {exc}"
        solution = last_candidate
        returned_iteration = last_candidate_iteration
        if not last_candidate_charged:
            # This diagnostic iterate has become the actual returned update.
            timer.excluded -= last_candidate_reconstruction
            reconstruction_seconds -= last_candidate_reconstruction
            actual_update_seconds += last_candidate_reconstruction
            returned_row = next((row for row in history if row["iteration"] == last_candidate_iteration), None)
            if returned_row is not None:
                returned_row["reconstruction_charged_to_algorithm"] = True
                returned_row["algorithm_seconds"] += last_candidate_reconstruction

    actual_update_audits = extra_actual_update_audits + [
        row.get("update_rounding", {}) for row in history if row.get("reconstruction_charged_to_algorithm")]
    diagnostic_update_audits = [row.get("update_rounding", {}) for row in history
                                if not row.get("reconstruction_charged_to_algorithm")]
    summary = dict(method=method, status=status, error=error, iterations=iteration,
                   attempted_iterations=iteration, returned_iteration=returned_iteration,
                   algorithm_seconds=timer.seconds(), wall_seconds=time.perf_counter() - timer.start,
                   diagnostic_seconds=diagnostics_seconds,
                   diagnostic_failures=diagnostic_failures,
                   diagnostic_reconstruction_failures=diagnostic_reconstruction_failures,
                   diagnostic_reconstruction_seconds=reconstruction_seconds,
                   acceptance_seconds=acceptance_seconds, acceptance_calls=acceptance_calls,
                   acceptance_reconstruction_seconds=acceptance_reconstruction_seconds,
                   acceptance_reconstruction_calls=acceptance_reconstruction_calls,
                   acceptance_last_value=acceptance_last_value,
                   actual_target=actual_target if actual_mode else None,
                   actual_update_seconds=actual_update_seconds, setup_seconds=setup_seconds,
                   power_setup_seconds=power_setup_seconds, power_cache_status=power_cache_status,
                   power_cache_decision=cache_decision, power_cache_probe_seconds=cache_probe_seconds,
                   power_cache_core_bytes=sum(h.numel() * h.element_size() for h in power_cache) if power_cache is not None else 0,
                   completed_restarts=completed_restarts, whitening_activations=whitening_count,
                   peak_basis_rank=peak_rank, peak_basis_bytes=peak_basis_bytes,
                   final_rank=_rank(solution), events=events, seeds=seeds,
                   rounder_stats=dict(rounder.stats),
                   image_rounder_stats=dict(image_rounder.stats) if image_rounder is not None else None,
                    max_tt_rank=rank_cap,
                    rank_cap_policy="accept_at_user_cap_and_report_tolerance_gap",
                    rank_cap_scope="rounded vector outputs and generated basis; exact products, RHS, operator and input x0 are not capped",
                    seed_rounding_audits=seed_rounding_audits,
                    actual_update_rounding=total_cap_counts(actual_update_audits),
                    diagnostic_update_rounding=total_cap_counts(diagnostic_update_audits),
                    actual_update_audits=actual_update_audits,
                   image_round_tolerance=image_eps if not sketched else None,
                   image_qr_dropped_column_norms=image_qr.dropped_column_norms if image_qr is not None else [],
                   least_squares="direct_TTStack_operator_images",
                   least_squares_has_image_truncation=False,
                   solution_assembly="sequential_TT_round",
                   restart_assembly="sequential_TT_round" if accelerated else None,
                   auxiliary_qr="incremental_two_pass_MGS" if accelerated else None,
                   truncation_tolerance_policy="fixed_per_call_as_Algorithm_3_1",
                   stopping_criterion="actual_backward_error_at_shared_global_checkpoints" if actual_mode else "direct_small_transformed_residual",
                   observer_affects_stopping=False)
    summary.update(
        algorithm_profile="controlled_restart_operator_reuse",
        orthogonalization_window=1, rounding_kind="deterministic",
        condition_monitoring=accelerated, restarting_enabled=accelerated,
        whitening_enabled=False, direction_rescue_enabled=False,
        operator_reuse_requested=reuse_enabled,
        operator_reuse_enabled=power_cache is not None,
        effective_cycle_length=cycle_length if accelerated else maxit,
        monitor_every=int(config.get("monitor_every", 8)),
        timing_policy="all setup/cache probes, monitored QR, restarts, final updates and actual-acceptance evaluation/reconstruction charged; observer-only diagnostic checkpoint reconstruction/evaluation excluded")
    return dict(summary=summary, history=history, solution=solution)
