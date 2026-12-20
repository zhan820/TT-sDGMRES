"""Official TorchTT AMEn on the exact zero-mean Neumann constraint system.

Only the pinned Python implementation is used. Per-sweep observations do not
alter its local-residual stopping rule. No full physical tensor is constructed.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import warnings

from experiments.five_case_comparison_20261023.backend import core, torch, tt_norm
from .common import make_neumann_spd

_VENDOR = Path(__file__).resolve().parent / "vendor/amen"
for _folder in (_VENDOR / "dependencies", _VENDOR / "upstream"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="(?s).*C\\+\\+ implementation not available.*")
    import torchtt
    _spec = importlib.util.spec_from_file_location("torchtt._comparison_amen_solvers", _VENDOR / "instrumented_solvers.py")
    _solver = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _solver
    _spec.loader.exec_module(_solver)


class _BudgetStop(RuntimeError):
    pass


def source_metadata():
    return json.loads((_VENDOR / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))


def solve(problem, config, observer=None):
    """Return summary/history/solution using the shared core.TTN format.

    `observer(candidate, row)` may add diagnostics to `row`; only that callback's
    wall time is excluded. All reformulation, TT conversion, initialization,
    enrichment and final extraction are charged to the algorithm.
    """
    started = time.perf_counter()
    excluded = 0.
    history = []
    peak_rank = 1
    peak_estimated_bytes = 0
    budget = int(config.get("local_workspace_bytes", 512 * 1024**2))
    seconds = float(config.get("max_seconds", 300.))
    max_rank = int(config.get("max_tt_rank", 1000))
    tolerance = float(config.get("tolerance", 1e-8))
    sweeps = int(config.get("max_sweeps", 20))
    if max_rank < 1 or sweeps < 1 or budget < 1024 or seconds <= 0:
        raise ValueError("Invalid AMEn resource settings")
    local_iterations = int(config.get("amen_local_iterations", 40))
    max_full = int(config.get("amen_max_full", 256))
    kickrank = int(config.get("amen_kickrank", 4))
    last_candidate = None

    def elapsed():
        return time.perf_counter() - started - excluded

    def observe(candidate, row):
        nonlocal excluded, last_candidate, peak_rank
        last_candidate = candidate
        peak_rank = max(peak_rank, max(candidate.ranks))
        row.update(algorithm_seconds=elapsed(), max_rank=max(candidate.ranks),
                   ranks=list(candidate.ranks), iteration=int(row["sweep"]),
                   iteration_kind="AMEn sweep")
        history.append(row)
        if observer is not None:
            before = time.perf_counter()
            observer(candidate, row)
            excluded += time.perf_counter() - before

    operator, rhs, constraint = make_neumann_spd(problem)
    A = torchtt.TT(list(operator))
    b = torchtt.TT([g.clone() for g in rhs.cores])
    # Preserve the official AMEn default rather than constructing a start from
    # the manufactured reference. Its nonzero constant component is documented.
    x0 = torchtt.ones(b.N, dtype=torch.float64, device="cpu")
    initial = core.TTN([g.clone() for g in x0.cores])
    observe(initial, dict(sweep=0, native_local_residual=None, native_max_change=None,
                          final_native_sweep=False, stage="initial"))

    def hook(sweep, x_cores, normx, max_res, max_dx, last):
        # This is exactly the normalization restoration at upstream return.
        factor = math.exp(sum(math.log(float(n)) for n in normx) / len(x_cores))
        candidate = core.TTN([g * factor for g in x_cores])
        observe(candidate, dict(sweep=sweep, native_local_residual=max_res,
                                native_max_change=max_dx, final_native_sweep=last,
                                stage="sweep"))

    def guard(sweep, k, phase, x_cores, z_cores, *environments):
        nonlocal peak_estimated_bytes, peak_rank
        if elapsed() >= seconds:
            raise _BudgetStop("time_limit")
        shape = x_cores[k].shape
        left, mode, right = map(int, shape)
        peak_rank = max(peak_rank, left, right)
        if max(left, right) > max_rank:
            raise _BudgetStop("rank_limit")
        seen = set()
        resident = 0
        for group in (x_cores, z_cores, list(operator), list(rhs.cores), *environments):
            for tensor in group:
                if tensor is not None and id(tensor) not in seen:
                    seen.add(id(tensor))
                    resident += tensor.numel() * tensor.element_size()
        local_size = left * mode * right
        bond = max(int(operator[k].shape[0]), int(operator[k].shape[3]))
        # Explicit contraction intermediates, local restarted GMRES, reduced
        # SVD/QR arrays, and live environments. This conservative guard is not
        # represented as a measurement of process RSS or hidden BLAS workspace.
        intermediate = 8 * local_size * max(1, bond)
        krylov = 8 * local_size * (local_iterations + 6)
        svd = 8 * (4 * local_size + 3 * min(left * mode, right)**2)
        direct = 8 * local_size**2 * 3 if local_size < max_full else 0
        estimate = 2 * resident + 6 * intermediate + krylov + svd + direct
        peak_estimated_bytes = max(peak_estimated_bytes, estimate)
        if estimate > budget:
            raise _BudgetStop("workspace_limit")

    status = "sweep_limit"
    failure = None
    solution = None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(config.get("seed", 20261023)))
        try:
            result = _solver._amen_solve_python(
                A, b, nswp=sweeps, x0=x0, eps=tolerance, rmax=max_rank,
                max_full=max_full, kickrank=kickrank, kick2=0,
                trunc_norm="res", local_solver=1,
                local_iterations=local_iterations, resets=2, verbose=False,
                preconditioner=None, use_single_precision=False,
                band_diagonal=-1, comparison_hook=hook,
                comparison_guard=guard)
            solution = core.TTN([g.clone() for g in result.cores])
            if history[-1].get("final_native_sweep"):
                status = "converged_local_residual"
        except _BudgetStop as error:
            status = str(error)
            solution = last_candidate
        except (RuntimeError, ValueError) as error:
            status = "solver_error"
            failure = f"{type(error).__name__}: {error}"
            solution = last_candidate
    if solution is None:
        solution = initial
    algorithm_seconds = elapsed()
    provenance = source_metadata()
    summary = dict(method="amen", method_label="AMEn (TorchTT, Python)",
                   status=status, converged=status == "converged_local_residual",
                   algorithm_seconds=algorithm_seconds,
                   diagnostic_seconds=excluded, sweeps=len(history)-1,
                   iterations=len(history)-1, iteration_kind="AMEn sweep",
                   final_max_rank=max(solution.ranks), peak_basis_rank=peak_rank,
                   max_tt_rank=max_rank, peak_estimated_working_bytes=peak_estimated_bytes,
                   working_bytes_guard=budget, tolerance=tolerance,
                   native_stop="upstream max local pre-update relative residual < eps followed by final sweep",
                   native_local_residual=history[-1].get("native_local_residual"),
                   initial_guess="official default rank-one all-ones tensor (nonzero)",
                   initial_norm=float(tt_norm(initial)), constraint=constraint,
                   seed=int(config.get("seed", 20261023)), reference_used=False,
                   explicit_global_matrix=False, failure=failure,
                   backend="TorchTT official pure Python / PyTorch CPU float64",
                   source_commit=provenance["commit"],
                   source_sha256=provenance["files_sha256"]["upstream/torchtt/solvers.py"],
                   instrumented_sha256=provenance["instrumented_sha256"],
                   source_url=provenance["repository"], license=provenance["license"],
                   local_iterations=local_iterations, local_max_full=max_full,
                   kickrank=kickrank, preconditioner=None,
                   notes="No global true-residual acceptance check; diagnostics are observer-only. Rank enrichment alone is clipped at the common hard cap.")
    return dict(summary=summary, history=history, solution=solution)
