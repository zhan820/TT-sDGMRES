"""Common core-only problems and TT-sDGMRES for the sketch comparison.

All outer sketches see exactly the same unrounded A**(a+1) images. Local
compression uses the existing adaptive Gaussian-KRP random rounder, with an
RNG independent of the outer sketch. The *only* convergence test in solve is
the sketched least-squares residual. diagnose is separate and never called by
solve. No physical tensor or full-system matrix is assembled here.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2] / "pytorch_version"
sys.path.insert(0, str(BACKEND))
import runtime_setup  # noqa: F401; configure Windows MKL before numpy/scipy.
import numpy as np
import scipy.linalg
import torch
import tt_core as core

ROOT = Path(__file__).resolve().parents[2]
_RR_SPEC = importlib.util.spec_from_file_location(
    "sketch_comparison_random_round", ROOT / "experiments/rounding_comparison_20261016/random_round.py")
_RR = importlib.util.module_from_spec(_RR_SPEC)
_RR_SPEC.loader.exec_module(_RR)
KRPRounder = _RR.KRPRounder


def _rank_one(factors):
    return core.TTN([torch.as_tensor(v, dtype=torch.float64).reshape(1, -1, 1)
                     for v in factors])


def setup_problem(n, d, seed, family="neumann"):
    """Singular Neumann systems with known Drazin solutions.

    x_star is a sum of three rank-one terms, each built from mixtures of
    several local cosine eigenvectors. It is mean zero and is the Drazin
    solution of b=A*x_star+0.1*q, where q is the unit constant tensor. The
    reference is used exclusively by diagnose, never by solve or build_basis.
    For jordan_neumann, d is the total tensor order: prepend a two-dimensional
    Jordan mode to d-1 spatial modes, use A=I2 kron L+.2*J2 kron I, and add
    .1*(e2 kron q) to the RHS. The index is then two and A**2 removes this
    generalized-nullspace contamination.
    """
    n, d = int(n), int(d)
    if family not in ("neumann", "jordan_neumann"):
        raise ValueError("family must be 'neumann' or 'jordan_neumann'.")
    if n < 3 or d < 2:
        raise ValueError("Require n>=3 and d>=2.")
    if family == "jordan_neumann" and d < 3:
        raise ValueError("jordan_neumann requires total order d>=3.")
    jordan = family == "jordan_neumann"
    spatial_d = d - 1 if jordan else d
    shape = (2,) + (n,) * spatial_d if jordan else (n,) * d
    core.configure_tt("cpu")
    rng = np.random.default_rng(int(seed))
    lap = np.diag(np.r_[1.0, np.full(n - 2, 2.0), 1.0])
    lap += np.diag(-np.ones(n - 1), 1) + np.diag(-np.ones(n - 1), -1)
    # ||sum L_mu||_2 < 1, with no artificial mass shift of its nullspace.
    local = torch.as_tensor(lap / (4.0 * spatial_d), dtype=torch.float64)
    operator_problem = {"d": d, "L_scaled": local}

    def action(x):
        if not jordan:
            return core.ttn_apply_A(x, operator_problem, round_eps=None)
        # Rank-two MPO representation of the heterogeneous Kronecker sum.
        # Its first local matrix is .2*J2, all others are scaled Neumann L.
        # This is the exact sum of the local mode-matrix actions, assembled
        # by block TT cores instead of a full tensor or full-system matrix.
        matrices = [torch.tensor([[0.0, 0.2], [0.0, 0.0]], dtype=torch.float64)]
        matrices += [local] * spatial_d
        result = []
        for mu, (g, matrix) in enumerate(zip(x.cores, matrices)):
            acted = torch.einsum("ij,ajb->aib", matrix, g)
            if mu == 0:
                new_g = torch.cat((acted, g), dim=2)
            elif mu == x.d - 1:
                new_g = torch.cat((g, acted), dim=0)
            else:
                new_g = torch.cat((torch.cat((g, torch.zeros_like(g)), dim=2),
                                   torch.cat((acted, g), dim=2)), dim=0)
            result.append(new_g)
        return core.TTN(result)

    grid = np.arange(n) + 0.5
    eig = np.cos(np.pi * grid[:, None] * np.arange(n)[None, :] / n)
    eig[:, 0] /= np.sqrt(n)
    eig[:, 1:] *= np.sqrt(2.0 / n)
    terms, frequency_records = [], []
    for term in range(3):
        factors, freq_record = [], []
        zero_mean_mode = term % spatial_d
        for mu in range(spatial_d):
            # The chosen forced mode excludes the constant eigenvector;
            # other factors contain one, yielding a broad sum spectrum.
            count = min(n - 1, 5)
            freqs = np.sort(rng.choice(np.arange(1, n), size=count, replace=False))
            if mu != zero_mean_mode:
                freqs = np.r_[0, freqs]
            weights = rng.normal(size=len(freqs)) / np.sqrt(1.0 + freqs)
            if mu != zero_mean_mode:
                weights[0] = 0.8 + 0.2 * rng.normal()
            factor = eig[:, freqs] @ weights
            factor /= np.linalg.norm(factor)
            factors.append(factor)
            freq_record.append([int(k) for k in freqs])
        if jordan:
            head = rng.normal(size=2)
            head /= np.linalg.norm(head)
            factors.insert(0, head)
        terms.append(_rank_one(factors).scaled(float(rng.normal())))
        frequency_records.append(freq_record)
    reference = terms[0]
    for term in terms[1:]:
        reference = core.ttn_add(reference, term)
    reference = reference.scaled(1.0 / core.ttn_norm(reference))
    constant_factors = [np.ones(n) / math.sqrt(n)] * spatial_d
    if jordan:
        null_basis = [_rank_one([np.array([1.0, 0.0])] + constant_factors),
                      _rank_one([np.array([0.0, 1.0])] + constant_factors)]
        constant = null_basis[-1]
    else:
        constant = _rank_one(constant_factors)
        null_basis = [constant]
    b = core.ttn_axpy(action(reference), constant, 0.1, eps=None)
    index = 2 if jordan else 1
    metadata = {
        "family": family, "n": n, "d": d, "N": math.prod(shape),
        "problem_seed": int(seed), "index": index, "reference_max_rank": max(reference.ranks),
        "operator": ("I2 kron (Neumann_sum/(4*(d-1))) + 0.2*J2 kron I" if jordan
                     else "Neumann path-graph Kronecker sum / (4*d)"),
        "rhs": ("A*x_star + 0.1*(e2 kron unit_constant)" if jordan
                else "A*x_star + 0.1*unit_constant"), "reference_terms": 3,
        "local_frequencies": frequency_records, "dense_global_objects": False,
    }
    # Keep the action above unchanged so the inner adaptive-rounding stream
    # and its floating-point input are identical to the original benchmark.
    # These small MPO cores expose the same operator for direct sketching.
    matrices = ([torch.tensor([[0.0, 0.2], [0.0, 0.0]], dtype=torch.float64)]
                + [local] * spatial_d) if jordan else [local] * d
    operator_cores = []
    for mu, matrix in enumerate(matrices):
        identity = torch.eye(matrix.shape[0], dtype=torch.float64)
        if mu == 0:
            mpo = torch.stack((matrix, identity), dim=-1).unsqueeze(0)
        elif mu == d - 1:
            mpo = torch.stack((identity, matrix), dim=0).unsqueeze(-1)
        else:
            mpo = torch.zeros(2, matrix.shape[0], matrix.shape[1], 2, dtype=torch.float64)
            mpo[0, :, :, 0] = identity
            mpo[1, :, :, 0] = matrix
            mpo[1, :, :, 1] = identity
        operator_cores.append(mpo)
    # Move the completed original problem without regenerating it.
    target = 'cuda'
    core.configure_tt(target)
    operator_problem['L_scaled'] = local.to(target)
    b, reference, constant = (x.to(target) for x in (b, reference, constant))
    null_basis = [x.to(target) for x in null_basis]
    operator_cores = [x.to(target) for x in operator_cores]
    return dict(shape=shape, b=b, reference=reference, action=action,
                operator_cores=tuple(operator_cores),
                index=index, constant=constant, null_basis=null_basis, metadata=metadata)


class _Timer:
    def __init__(self):
        self.times = defaultdict(float)
        self.counts = defaultdict(int)

    def call(self, key, fn, *args, **kwargs):
        tick = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            self.times[key] += time.perf_counter() - tick
            self.counts[key] += 1


class _DeterministicRounder:
    """Explicit optional control arm, never an implicit randomized fallback."""
    def __init__(self):
        self.stats = {"method": "deterministic_TT_SVD", "calls": 0}

    def round(self, x, eps):
        self.stats["calls"] += 1
        return core.ttn_round(x, eps)

    def sum_round(self, tensors, weights, eps):
        self.stats["calls"] += 1
        x = tensors[0].scaled(float(weights[0]))
        for xi, weight in zip(tensors[1:], weights[1:]):
            x = core.ttn_axpy(x, xi, float(weight), eps=None)
        return core.ttn_round(x, eps)


def _make_rounder(rounding, seed):
    if rounding in ("randomized", "randomadaptive", "adaptive_krp"):
        return KRPRounder(core, int(seed), initial_block=8, increment=8,
                          validation_samples=16, safety_factor=0.5)
    if rounding == "deterministic":
        return _DeterministicRounder()
    if str(rounding).startswith("ttstack_r"):
        from ttstack_round import TTStackRounder
        rank = int(str(rounding)[len("ttstack_r"):])
        return TTStackRounder(core, int(seed), block_rank=rank,
                              initial_block=8, increment=8,
                              validation_samples=16, safety_factor=0.5)
    raise ValueError("rounding must be 'randomized', 'deterministic', or 'ttstack_rK'.")


def _power(problem, x, exponent, timer):
    for _ in range(int(exponent)):
        x = timer.call("matvec", problem["action"], x)
    return x


def _next_basis(av, basis, rounder, eps, window, timer):
    w = timer.call("round", rounder.round, av, eps)
    for vi in basis[max(0, len(basis) - window):]:
        hij = timer.call("inner", core.ttn_inner, vi, w)
        w = timer.call("round", rounder.sum_round, [w, vi], [1.0, -hij], eps)
    wn = timer.call("norm", core.ttn_norm, w)
    if not math.isfinite(wn):
        raise FloatingPointError("Nonfinite Arnoldi norm.")
    # This only prevents dividing by a numerically vanishing direction;
    # it does not check or certify the physical residual.
    scale = max(timer.call("norm", core.ttn_norm, av), np.finfo(float).tiny)
    if wn <= 100.0 * np.finfo(float).eps * scale:
        return None, wn
    return w.scaled(1.0 / wn), wn


def build_basis(problem, maxit, round_eps=1e-8, window=2, seed=2026,
                rounding="randomized", max_seconds=180.0):
    """Frozen sketch-independent TT basis and exact operator-image chains."""
    if int(maxit) < 1 or int(window) < 1:
        raise ValueError("maxit and window must be positive.")
    tick, timer = time.perf_counter(), _Timer()
    rounder = _make_rounder(rounding, seed)
    g = _power(problem, problem["b"], problem["index"], timer)
    gn = timer.call("norm", core.ttn_norm, g)
    if not math.isfinite(gn) or gn == 0:
        raise ValueError("A**a*b must have a finite positive norm.")
    basis, images = [g.scaled(1.0 / gn)], []
    status = "iteration_limit"
    for j in range(int(maxit)):
        av = _power(problem, basis[j], 1, timer)
        images.append(_power(problem, av, problem["index"], timer))
        if time.perf_counter() - tick >= max_seconds:
            status = "time_limit"
            break
        if j + 1 == int(maxit):
            break
        v, _ = _next_basis(av, basis, rounder, round_eps, int(window), timer)
        if v is None:
            status = "basis_breakdown"
            break
        basis.append(v)
    # A time limit between steps may leave no unused extra vector.
    return dict(basis=basis[:len(images)], images=images, g=g,
                build_seconds=time.perf_counter() - tick, status=status,
                timings=dict(timer.times), rounding=rounding,
                round_stats=dict(rounder.stats))


def _as_numpy(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64).reshape(-1)


def solve(problem, sketch, maxit=60, tol=1e-6, round_eps=1e-8, window=2,
          seed=2026, rounding="randomized", max_seconds=180.0,
          max_basis_bytes=None, image_contraction="auto"):
    """Unrestarted TT-sDGMRES, x0=0; only the sketch residual stops it.

    sketch must expose apply(TTN), returning a vector (numpy or torch).
    Construction of sketch and all post-run diagnostics are outside timing.
    max_seconds is a soft limit checked at iteration boundaries; final
    reconstruction is always included, so total_seconds may exceed it.
    max_basis_bytes optionally bounds retained basis storage. It does not
    change truncation or convergence tolerances; reaching it returns a
    nonconverged resource-limited result rather than claiming convergence.
    image_contraction='fused' contracts S A**(a+1) v directly from MPO cores.
    'auto' selects this for Orthogonal TTStack and preserves the original
    assembled-image route for earlier sketch types. Inner rounding is unchanged.
    """
    maxit, window = int(maxit), int(window)
    if maxit < 1 or window < 1 or tol <= 0 or round_eps <= 0 or max_seconds <= 0:
        raise ValueError("All iteration counts and tolerances must be positive.")
    if image_contraction == "auto":
        image_contraction = ("fused" if getattr(sketch, "metadata", {}).get("orthogonal_cores", False)
                             else "assembled")
    if image_contraction not in {"assembled", "fused"}:
        raise ValueError("image_contraction must be auto, assembled, or fused.")
    if image_contraction == "fused":
        if "operator_cores" not in problem:
            raise ValueError("Fused sketching requires problem['operator_cores'].")
        fused_path = ROOT / "experiments/ttstack_paper_sync_20261018"
        if str(fused_path) not in sys.path:
            sys.path.insert(0, str(fused_path))
        from fused_sketch import apply_operator_chain
    tick, timer = time.perf_counter(), _Timer()
    local_rounder = _make_rounder(rounding, seed)
    # The final sum cannot alter the basis rounder's random stream.
    final_rounder = _make_rounder(rounding, int(seed) + 1000003)
    g = _power(problem, problem["b"], problem["index"], timer)
    gn = timer.call("norm", core.ttn_norm, g)
    if not math.isfinite(gn) or gn == 0:
        raise ValueError("A**a*b must have a finite positive norm.")
    sg = timer.call("sketch", lambda: _as_numpy(sketch.apply(g)))
    sgn = float(np.linalg.norm(sg))
    if not np.isfinite(sgn) or sgn == 0:
        raise ValueError("The initial residual has a zero or invalid sketch.")
    basis, columns, history = [g.scaled(1.0 / gn)], [], []
    basis_bytes = basis[0].storage * 8
    status, weights = "iteration_limit", None
    peak_rank = max(basis[0].ranks, default=1)
    peak_image_rank = 0
    peak_equivalent_image_rank = 0
    for j in range(maxit):
        if image_contraction == "assembled":
            av = _power(problem, basis[j], 1, timer)
            image = _power(problem, av, problem["index"], timer)
            peak_image_rank = max(peak_image_rank, max(image.ranks, default=1))
            peak_equivalent_image_rank = peak_image_rank
            columns.append(timer.call("sketch", lambda: _as_numpy(sketch.apply(image))))
            del image
        else:
            equivalent = max(g.shape[2] * h.shape[3] ** (problem["index"] + 1)
                             for g, h in zip(basis[j].cores, problem["operator_cores"]))
            peak_equivalent_image_rank = max(peak_equivalent_image_rank, equivalent)
            columns.append(timer.call("sketch", lambda: _as_numpy(apply_operator_chain(
                sketch, problem["operator_cores"], basis[j], problem["index"] + 1))))
        matrix = np.column_stack(columns)
        # LAPACK SVD least squares provides a common rank-revealing small solve.
        weights = timer.call("ls", lambda: scipy.linalg.lstsq(
            matrix, sg, cond=None, check_finite=False, lapack_driver="gelsd")[0])
        projected = float(np.linalg.norm(matrix @ weights - sg) / sgn)
        history.append(dict(iteration=j + 1, sketched_relative_residual=projected,
                            basis_max_rank=max(basis[j].ranks, default=1),
                            coefficient_norm=float(np.linalg.norm(weights)),
                            elapsed_seconds=time.perf_counter() - tick))
        if projected <= tol:
            status = "sketch_tolerance_met"
            break
        if time.perf_counter() - tick >= max_seconds:
            status = "time_limit"
            break
        if j + 1 == maxit:
            break
        if image_contraction == "fused":
            # Only Av is needed by the unchanged basis-generation algorithm;
            # the higher-power image has never been assembled.
            av = _power(problem, basis[j], 1, timer)
        vi, wn = _next_basis(av, basis, local_rounder, round_eps, window, timer)
        history[-1]["next_direction_norm"] = wn
        if vi is None:
            status = "basis_breakdown"
            break
        if max_basis_bytes is not None and basis_bytes + vi.storage * 8 > max_basis_bytes:
            status = "basis_storage_limit"
            break
        basis.append(vi)
        basis_bytes += vi.storage * 8
        peak_rank = max(peak_rank, max(vi.ranks, default=1))
    # Exactly one final reconstruction, by sequential TT sum-and-round.
    rec_tick = time.perf_counter()
    solution = problem["b"].scaled(0.0)
    for vi, yi in zip(basis, weights):
        solution = final_rounder.sum_round([solution, vi], [1.0, float(yi)], round_eps)
    timer.times["reconstruction"] += time.perf_counter() - rec_tick
    timer.counts["reconstruction"] += 1
    elapsed = time.perf_counter() - tick
    summary = dict(status=status, iterations=len(history), total_seconds=elapsed,
                   solver_seconds=elapsed, sketched_relative_residual=history[-1]["sketched_relative_residual"],
                   timings={key: float(timer.times.get(key, 0.0))
                            for key in ("sketch", "round", "matvec", "ls", "reconstruction", "inner", "norm")},
                   counts=dict(timer.counts), rounding=rounding, round_seed=int(seed),
                   maxit=maxit, tol=float(tol), round_eps=float(round_eps), window=window,
                   max_basis_bytes=max_basis_bytes,
                   peak_basis_rank=peak_rank, peak_unrounded_image_rank=peak_image_rank,
                   peak_equivalent_image_rank=peak_equivalent_image_rank,
                   image_contraction=image_contraction,
                   operator_images_materialized=(image_contraction == "assembled"),
                   solution_ranks=list(solution.ranks),
                   basis_storage_bytes=sum(v.storage * 8 for v in basis),
                   round_stats=dict(local_rounder.stats), final_round_stats=dict(final_rounder.stats),
                   physical_residual_checks_in_solver=0,
                   timing_note="Excludes sketch construction and post-run diagnostics; round excludes final reconstruction.")
    return dict(solution=solution, history=history, summary=summary)


def diagnose(problem, x):
    """Post-run measurements only: never used by the solver or parameter choice."""
    tick = time.perf_counter()
    action, exponent = problem["action"], int(problem["index"])
    residual = core.ttn_axpy(problem["b"], action(x), -1.0, eps=None)
    transformed, g = residual, problem["b"]
    for _ in range(exponent):
        transformed, g = action(transformed), action(g)
    nx = core.ttn_norm(x)
    reference = problem["reference"]
    forward = core.ttn_norm(core.ttn_axpy(x, reference, -1.0, eps=None)) / core.ttn_norm(reference)
    leakage = math.sqrt(sum(core.ttn_inner(q, x) ** 2 for q in problem["null_basis"])) / max(nx, np.finfo(float).tiny)
    return dict(transformed_rel_residual=core.ttn_norm(transformed) / core.ttn_norm(g),
                drazin_forward_error=forward, nullleak=leakage,
                ordinary_rel_residual=core.ttn_norm(residual) / core.ttn_norm(problem["b"]),
                solution_norm=nx, diagnostics_seconds=time.perf_counter() - tick)
