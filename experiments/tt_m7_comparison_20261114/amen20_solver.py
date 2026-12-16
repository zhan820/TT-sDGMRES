"""Known-projector AMEn comparator for the index-one Kronecker sums.

For A 1 = 0, pi^T A = 0, pi^T 1 = 1 and f = b - 1(pi^T b),
solve (A + gamma e e^T) u = f, with e = 1 / sqrt(N). Multiplying by
pi^T gives e^T u = 0. The driver must apply x = u - 1(pi^T u) once
after this solve. The two projections differ for nonsymmetric generators.
"""
import importlib.util
import math
from pathlib import Path
import sys
import time
import warnings

from engine import core, stable_norm, torch


_HERE = Path(__file__).resolve().parent
_ROOT = _HERE if (_HERE / "experiments").is_dir() else _HERE.parents[1]
_VENDOR = _ROOT / "experiments/neumann_external_comparison_20261024/vendor/amen"
sys.path[:0] = [str(_VENDOR / "upstream"), str(_VENDOR / "dependencies")]
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r"(?s).*C\+\+ implementation not available.*")
    import torchtt
    if Path(torchtt.__file__).resolve().parent != (_VENDOR / "upstream/torchtt").resolve():
        raise ImportError("Load the bundled TorchTT before other TorchTT installations")
    _spec = importlib.util.spec_from_file_location(
        "torchtt._comparison_amen_solvers", _VENDOR / "instrumented_solvers.py")
    _solver = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _solver
    _spec.loader.exec_module(_solver)


def _shifted_operator(p):
    """Exact TT sum with the uniform gauge term. Only local spectra are used."""
    local = torch.as_tensor(p["local"], dtype=torch.float64, device=p["b"].device)
    eig = torch.linalg.eigvals(local)
    eps = 100 * torch.finfo(local.dtype).eps * eig.abs().amax(-1, keepdim=True)
    positive = torch.where(eig.real > eps, eig.real, torch.inf).amin(-1)
    if not torch.isfinite(positive).all():
        raise ValueError("Every local factor needs a positive spectral gap")
    gamma = float(positive.min())
    mpo = p["powers"][1]
    blocks = []
    for k, a in enumerate(mpo):
        left, n, _, right = a.shape
        first, last = k == 0, k == len(mpo) - 1
        block = a.new_zeros((left + int(not first), n, n, right + int(not last)))
        block[:left, :, :, :right] = a
        block[-1, :, :, -1] = (gamma if first else 1.) / n
        blocks.append(block)
    return torchtt.TT(blocks), gamma


class _StopAMEn(Exception):
    """Return the last fully reconstructed sweep when a common target is met."""


@torch.no_grad()
def run_amen(p, pi, centered, job, assess):
    """Run pinned TorchTT AMEn. Include setup and original residual checks in time."""
    device = centered.device
    if centered.dtype != torch.float64 or centered.shape != pi.shape or centered.d < 2:
        raise ValueError("Expected matching FP64 TT data with at least two modes")
    cap, tol = int(job["rank_cap"]), float(job["tol"])
    budget, sweeps = float(job["seconds"]), int(job.get("nswp", 40))
    seed = int(job["seed"])
    if min(cap, tol, budget, sweeps) <= 0 or max(centered.ranks) > cap:
        raise ValueError("Invalid budget, tolerance, or rank cap for initial guess")

    def stamp():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    trace, peak = [], max(centered.ranks)
    start = stamp()
    torch.manual_seed(seed)
    operator, gamma = _shifted_operator(p)
    rhs = torchtt.TT(list(centered.cores))
    norm = stable_norm(centered)
    if not norm > 0:
        raise ValueError("Relative residual requires a nonzero projected right-hand side")
    candidate = centered.scaled(1. / norm)
    initial = torchtt.TT(list(candidate.cores))
    setup_s = stamp() - start

    def observe(step, x, **native):
        nonlocal candidate, peak
        candidate = x
        peak = max(peak, max(x.ranks))
        eta = float(assess(x)["eta"])
        if not math.isfinite(eta):
            raise FloatingPointError("Nonfinite AMEn transformed residual")
        elapsed = stamp() - start
        trace.append(dict(step=step, seconds=elapsed, rank=max(x.ranks),
                          ranks=list(x.ranks), eta=eta, **native))
        if peak > cap:
            raise _StopAMEn("rank_limit")
        if elapsed > budget:
            raise _StopAMEn("time_limit")
        if eta <= tol:
            raise _StopAMEn("converged")

    def hook(sweep, x_cores, normx, max_res, max_dx, last):
        # Undo TorchTT's per-bond norm scaling exactly as at its return.
        factor = math.exp(sum(math.log(float(n)) for n in normx) / len(x_cores))
        x = core.TTN([g * factor for g in x_cores])
        observe(sweep, x, local_residual=max_res, max_change=max_dx, native_last=last)

    def guard(sweep, k, phase, x_cores, z_cores, *env):
        nonlocal peak
        left, _, right = x_cores[k].shape
        peak = max(peak, left, right)
        if peak > cap:
            raise _StopAMEn("rank_limit")
        if stamp() - start >= budget:
            raise _StopAMEn("time_limit")

    try:
        observe(0, candidate)
        _solver._amen_solve_python(
            operator, rhs, x0=initial, eps=tol * .1, nswp=sweeps, rmax=cap,
            comparison_hook=hook, comparison_guard=guard)
        status = "native_stop" if trace[-1].get("native_last") else "sweep_limit"
    except _StopAMEn as stop:
        status = str(stop)
    elapsed = stamp() - start
    return dict(method="amen", _solution=candidate, trace=trace, seconds=elapsed,
                peak_rank=peak, status=status, converged=status == "converged",
                steps=trace[-1]["step"], residual=trace[-1]["eta"],
                solution_rank=max(candidate.ranks), gamma=gamma, seed=seed,
                setup_s=setup_s, local_tol=tol * .1, initial_guess="normalized_centered",
                iteration_unit="sweep", gauge="A + gamma e e^T, e = ones / sqrt(N)")
