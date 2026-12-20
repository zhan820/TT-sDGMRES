"""Official scikit-tt two-site MALS on the constrained Neumann problem.

Only TT cores and local two-site projected systems are stored. The upstream
algorithm is vendored verbatim; wrappers add budgets, sweep observations, an
explicit iterate-change criterion, and a matrix-free local CG backend when
the direct projected solve would exceed the local policy or memory budget.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys
import time
import inspect

from experiments.five_case_comparison_20261023.backend import (
    core, torch, canonicalize, sum_tt, tt_norm,
)
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
from .common import make_neumann_spd


VENDOR = Path(__file__).resolve().parent / "vendor" / "mals"


def _load_vendor():
    """Load the pinned core-only subset without installing a global package."""
    expected = (VENDOR / "scikit_tt" / "__init__.py").resolve()
    if "scikit_tt" in sys.modules:
        actual = Path(sys.modules["scikit_tt"].__file__).resolve()
        if actual != expected:
            raise ImportError("A different scikit_tt is loaded; use a clean worker process")
    sys.path.insert(0, str(VENDOR))
    try:
        tensor_train = importlib.import_module("scikit_tt.tensor_train")
        sle = importlib.import_module("scikit_tt.solvers.sle")
    finally:
        sys.path.remove(str(VENDOR))
    return tensor_train.TT, sle


def _to_core(x):
    return core.TTN([torch.from_numpy(np.ascontiguousarray(g[:, :, 0, :])).clone()
                     for g in x.cores])


class _BudgetStop(RuntimeError):
    pass


class _ProjectedTwoSite(LinearOperator):
    """The exact MALS projected operator, applied by four TT contractions."""
    def __init__(self, left, first, second, right, initial, clock, max_seconds):
        self.left, self.first, self.second, self.right = left, first, second, right
        self.local_shape = (left.shape[0], first.shape[2], second.shape[2], right.shape[0])
        self.initial = np.asarray(initial).reshape(-1).copy()
        self.clock, self.max_seconds = clock, max_seconds
        n = int(np.prod(self.local_shape))
        super().__init__(dtype=np.dtype(np.float64), shape=(n, n))
        ld = np.einsum("uau->ua", left)
        fd = np.einsum("aiib->aib", first)
        sd = np.einsum("bjjc->bjc", second)
        rd = np.einsum("wcw->wc", right)
        diagonal = np.einsum("ua,aib,bjc,wc->uijw", ld, fd, sd, rd,
                             optimize=True).reshape(-1)
        if not np.all(np.isfinite(diagonal)) or np.min(diagonal) <= 0.:
            raise FloatingPointError("The projected SPD operator has a nonpositive diagonal")
        self.diagonal = diagonal

    def _matvec(self, vector):
        if self.clock() >= self.max_seconds:
            raise _BudgetStop("time_limit")
        x = np.asarray(vector).reshape(self.local_shape)
        y = np.tensordot(self.left, x, axes=(0, 0))
        y = np.tensordot(y, self.first, axes=([0, 2], [0, 2]))
        y = np.tensordot(y, self.second, axes=([4, 1], [0, 2]))
        y = np.tensordot(y, self.right, axes=([1, 4], [0, 1]))
        return y.reshape(-1)


@contextmanager
def _guard_local_work(sle, budget, clock, max_seconds, stats,
                      local_tolerance=1e-11, local_maxiter=500,
                      direct_max_dimension=1024):
    """Wrap upstream entry points; retain all numerical operations unchanged.

    The bound includes the two largest tensor-contraction intermediates, the
    dense projected matrix, conservative LAPACK copies, and TT/resident stacks.
    It is checked *before* upstream constructs the dense local matrix.
    """
    name_matrix = "__construct_micro_matrix_mals"
    name_update = "__update_core_mals"
    original_matrix = getattr(sle, name_matrix)
    original_update = getattr(sle, name_update)
    original_lin = sle.lin

    def matrix(i, left, right, operator, solution):
        if clock() >= max_seconds:
            raise _BudgetStop("time_limit")
        rl, rr = solution.ranks[i], solution.ranks[i + 2]
        ni, nj = operator.row_dims[i:i + 2]
        cols_i, cols_j = operator.col_dims[i:i + 2]
        mid_op, right_op = operator.ranks[i + 1:i + 3]
        rows, cols = rl * ni * nj * rr, rl * cols_i * cols_j * rr
        intermediate_one = rl * rl * ni * cols_i * mid_op
        intermediate_two = rl * rl * ni * cols_i * nj * cols_j * right_op
        dense_bytes = rows * cols * 8
        resident = sum(g.nbytes for t in (operator, solution) for g in t.cores)
        resident += sum(g.nbytes for stacks in (left, right) for g in stacks if g is not None)
        needed = resident + 4 * dense_bytes + 8 * (intermediate_one + intermediate_two + 4 * rows)
        stats["max_local_dimension"] = max(stats["max_local_dimension"], rows)
        if needed <= budget and rows <= direct_max_dimension:
            stats["max_estimated_local_workspace_bytes"] = max(
                stats["max_estimated_local_workspace_bytes"], int(needed))
            stats["direct_local_solves"] += 1
            return original_matrix(i, left, right, operator, solution)
        # The dense matrix is never formed on this branch. Local contractions
        # hold only O(r_left*r_right*n_i*n_j*operator_rank) entries.
        largest_rank = max(operator.ranks[i:i + 3])
        factorized_workspace = resident + 8 * (20 * rows + 12 * rows * largest_rank
                                              + 8 * rl * ni * nj * rr)
        stats["max_estimated_local_workspace_bytes"] = max(
            stats["max_estimated_local_workspace_bytes"], int(factorized_workspace))
        stats["max_avoided_dense_workspace_bytes"] = max(
            stats["max_avoided_dense_workspace_bytes"], int(needed))
        if factorized_workspace > budget:
            stats["budget_blocked_local_dimension"] = int(rows)
            raise _BudgetStop("local_workspace_limit")
        # Upstream forward MALS intentionally retains only the left SVD
        # factor: the next pair is reoptimized. Its stale pair cores therefore
        # need not match the new outer ranks. Use a neutral zero local guess.
        initial = np.zeros(rows, dtype=np.float64)
        stats["matrix_free_local_solves"] += 1
        setup_tick = time.perf_counter()
        projected = _ProjectedTwoSite(left[i], operator.cores[i], operator.cores[i + 1],
                                      right[i + 1], initial, clock, max_seconds)
        stats["local_cg_preconditioner_setup_seconds"] += time.perf_counter() - setup_tick
        return projected

    class LinearBackend:
        def __getattr__(self, key):
            return getattr(original_lin, key)

        def solve(self, matrix, rhs, **kwargs):
            if not isinstance(matrix, _ProjectedTwoSite):
                return original_lin.solve(matrix, rhs, **kwargs)
            b = np.asarray(rhs).reshape(-1)
            preconditioner = LinearOperator(matrix.shape,
                matvec=lambda v: np.asarray(v).reshape(-1) / matrix.diagonal,
                dtype=np.float64)
            iterations = [0]

            def count(_):
                iterations[0] += 1

            options = dict(x0=matrix.initial, maxiter=local_maxiter,
                           M=preconditioner, callback=count, atol=0.)
            # Both SciPy 1.10 (tol) and current SciPy (rtol) are supported.
            options["rtol" if "rtol" in inspect.signature(cg).parameters else "tol"] = local_tolerance
            result, info = cg(matrix, b, **options)
            stats["local_cg_iterations"] += iterations[0]
            stats["max_local_cg_iterations"] = max(
                stats["max_local_cg_iterations"], iterations[0])
            if info != 0:
                stats["local_cg_failure_info"] = int(info)
                raise _BudgetStop("local_cg_not_converged")
            return result.reshape(-1, 1)

    def update(i, micro_op, micro_rhs, solution, solver, threshold, max_rank, direction):
        result = original_update(i, micro_op, micro_rhs, solution, solver,
                                 threshold, max_rank, direction)
        stats["local_solves"] += 1
        stats["peak_tt_rank"] = max(stats["peak_tt_rank"], max(solution.ranks))
        return result

    setattr(sle, name_matrix, matrix)
    setattr(sle, name_update, update)
    sle.lin = LinearBackend()
    try:
        yield
    finally:
        setattr(sle, name_matrix, original_matrix)
        setattr(sle, name_update, original_update)
        sle.lin = original_lin


def solve(problem, config, observer=None):
    """Return summary/history/core.TTN; observer(x, row) runs outside timing.

    tol/tolerance controls relative change between completed MALS sweeps.
    roundtol/basis_round_tolerance is the upstream relative singular-value
    cutoff, *not* a global TT Frobenius-error guarantee. The wrapper does not
    inspect the reference solution or accept/reject by the true residual.
    """
    tolerance = float(config.get("tol", config.get("tolerance", 1e-8)))
    cutoff = float(config.get("roundtol", config.get("basis_round_tolerance", 1e-10)))
    max_rank = int(config.get("maxrank", config.get("max_tt_rank", 1000)))
    max_sweeps = int(config.get("max_sweeps", 20))
    min_sweeps = max(2, int(config.get("min_sweeps", 2)))
    max_seconds = float(config.get("max_seconds", 300.))
    budget = int(config.get("local_workspace_bytes", 512 * 1024**2))
    local_tolerance = float(config.get("mals_local_tolerance", min(1e-11, tolerance * .01)))
    local_maxiter = int(config.get("mals_local_maxiter", 500))
    direct_max_dimension = int(config.get("mals_direct_max_dimension", 1024))
    seed = int(config.get("seed", 20261023)) + 1907
    if not (0 < tolerance < 1 and 0 < cutoff < 1 and max_rank >= 1 and max_sweeps >= 1):
        raise ValueError("Invalid MALS tolerance, cutoff, rank cap, or sweep limit")

    # Vendor import is dependency loading; Neumann reformulation, conversions,
    # initialization, solves, and iterate-change checks are all algorithm time.
    TT, sle = _load_vendor()
    started = time.perf_counter()
    offline_seconds = 0.

    def elapsed():
        return time.perf_counter() - started - offline_seconds

    operator_cores, rhs, reformulation = make_neumann_spd(problem)
    operator = TT([g.detach().cpu().numpy().copy() for g in operator_cores])
    right_hand_side = TT([g.detach().cpu().numpy()[:, :, None, :].copy() for g in rhs.cores])
    rng = np.random.default_rng(seed)
    initial = TT([rng.standard_normal((1, n, 1, 1)) for n in problem["shape"]])
    initial = initial * (1. / initial.norm())
    initial.ortho_right()
    current = initial
    stable = _to_core(current)
    stats = dict(local_solves=0, peak_tt_rank=1, max_local_dimension=0,
                 max_estimated_local_workspace_bytes=0,
                 max_avoided_dense_workspace_bytes=0, direct_local_solves=0,
                 matrix_free_local_solves=0, local_cg_iterations=0,
                 max_local_cg_iterations=0,
                 local_cg_preconditioner_setup_seconds=0.)
    history = []
    status = "sweep_limit"
    failure = None

    def observe(row, x):
        nonlocal offline_seconds
        history.append(row)
        if observer is not None:
            tick = time.perf_counter()
            try:
                extra = observer(x, row)
                if extra:
                    row.update(extra)
            finally:
                offline_seconds += time.perf_counter() - tick

    observe(dict(iteration=0, sweep=0, algorithm_seconds=elapsed(),
                 candidate_available_seconds=elapsed(), max_tt_rank=1,
                 local_solves=0), stable)
    with _guard_local_work(sle, budget, elapsed, max_seconds, stats,
                          local_tolerance, local_maxiter, direct_max_dimension):
        for sweep in range(1, max_sweeps + 1):
            if elapsed() >= max_seconds:
                status = "time_limit"
                break
            local_before = stats["local_solves"]
            tick = elapsed()
            try:
                trial = sle.mals(operator, current, right_hand_side, repeats=1,
                                 solver="solve", threshold=cutoff, max_rank=max_rank)
                candidate = _to_core(trial)
                candidate_norm = float(tt_norm(candidate))
                change = float(tt_norm(canonicalize(sum_tt([candidate, stable], [1., -1.]))))
                relative_change = change / max(candidate_norm, np.finfo(float).tiny)
                if not np.isfinite(relative_change):
                    raise FloatingPointError("Nonfinite MALS iterate change")
            except _BudgetStop as exc:
                status = str(exc)
                break
            except (np.linalg.LinAlgError, FloatingPointError) as exc:
                status, failure = "numerical_failure", str(exc)
                break
            current, stable = trial, candidate
            when = elapsed()
            observe(dict(iteration=sweep, sweep=sweep, algorithm_seconds=when,
                         candidate_available_seconds=when, sweep_seconds=when - tick,
                         max_tt_rank=int(max(trial.ranks)), ranks=list(map(int, trial.ranks)),
                         local_solves=stats["local_solves"],
                         local_cg_iterations=stats["local_cg_iterations"],
                         local_solves_this_sweep=stats["local_solves"] - local_before,
                         relative_iterate_change=relative_change), stable)
            if sweep >= min_sweeps and relative_change <= tolerance:
                status = "iterate_change_tolerance_met"
                break

    total = elapsed()
    manifest = json.loads((VENDOR / "SOURCE.json").read_text(encoding="utf-8"))
    summary = dict(method="mals", label="MALS (scikit-tt two-site sweep; matrix-free local CG)",
                   status=status, converged=False,
                   internal_stopping_criterion="relative change of successive completed MALS sweeps <= tolerance; minimum two sweeps",
                   convergence_claim="iterate change only; actual accuracy is assessed offline",
                   algorithm_seconds=total, offline_observer_seconds=offline_seconds,
                   sweeps=len(history) - 1, iterations=len(history) - 1,
                   max_sweeps=max_sweeps, tolerance=tolerance,
                   svd_relative_singular_value_cutoff=cutoff, max_tt_rank=max_rank,
                   final_max_tt_rank=int(max(stable.ranks)), initial_tt_rank=1,
                   initialization="independent Gaussian rank-one TT, normalized and right-orthogonalized",
                   initialization_seed=seed, local_workspace_limit_bytes=budget,
                   local_backend="direct_if_fits_else_matrix_free_CG",
                   direct_max_dimension=direct_max_dimension,
                   local_cg_tolerance=local_tolerance,
                   local_cg_maxiter=local_maxiter,
                   local_cg_preconditioner="diagonal of the exact local projected SPD matrix",
                   local_cg_initial_guess="zero in the current two-site frame",
                   global_dense_matrix=False, global_dense_vector=False,
                   reformulation=reformulation, upstream=manifest,
                   additional_wrapper_policy="rebuild exact contraction stacks once per complete sweep; guard local allocations and time; exact factorized projected matvec and Jacobi-CG replace only large local direct solves; upstream two-site SVD updates unchanged",
                   **stats)
    if failure is not None:
        summary["failure"] = failure
    return dict(summary=summary, history=history, solution=stable)
