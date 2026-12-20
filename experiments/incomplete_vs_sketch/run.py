"""Neumann TT-DGMRES ablation with the same ell=1 direction recurrence.

The coordinate method minimizes a Hessenberg-product residual. The sketched
method minimizes a directly contracted KR image of the transformed residual.
Both recover iterates by the same deterministic TT sum and rounding.
"""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import scipy.linalg as la
import torch
import psutil
from experiments.neumann_papertruncation_20261024.shared import core as tt
from experiments.neumann_papertruncation_20261024.problem import build_problem
from experiments.neumann_three_pc_20261029.solver import make_kr_sketch
from experiments.neumann_large_pc_20261029.tt_problem import channels, fused_image

torch.set_num_threads(1)
DEFAULT_OUTPUT = ROOT / "output/experiments/incomplete_vs_sketch"


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def max_rank(x):
    return max(x.ranks, default=1)


def fingerprint(x):
    digest = hashlib.sha256()
    for g in x.cores:
        digest.update(g.contiguous().numpy().tobytes())
    return digest.hexdigest()


def least_squares(matrix, rhs):
    y, _, rank, singular = la.lstsq(
        matrix, rhs, cond=np.finfo(float).eps * max(matrix.shape),
        lapack_driver="gelsd", check_finite=True)
    if not np.isfinite(y).all():
        raise FloatingPointError("Nonfinite least-squares coefficients")
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else None
    return y, int(rank), condition


def recover(basis, weights, eps):
    result = tt.scale_left(basis[0], float(weights[0]))
    for vector, weight in zip(basis[1:], weights[1:]):
        if weight != 0:
            result = tt.round_tt(
                tt.add_tt(result, tt.scale_left(vector, float(weight))), eps)
    return tt.round_tt(result, eps)


def actual_metrics(problem, g, g_norm, x):
    """Untruncated TT contraction and QR norm of the saved iterate's residual."""
    ax = problem["action"](x)
    aax = problem["action"](ax)
    residual = tt.add_tt(g, tt.scale_left(aax, -1.0))
    residual_norm = tt.norm_tt(residual)
    x_norm = tt.norm_tt(x)
    norm_A = problem["metadata"]["operator_spectral_norm"]
    return dict(
        true_relative_residual=residual_norm / g_norm,
        backward_error=residual_norm / (norm_A**2 * x_norm + g_norm),
        residual_norm=residual_norm,
        solution_norm=x_norm,
        nullspace_component=abs(tt.inner_tt(problem["q"], x)),
        solution_rank=max_rank(x))


def solve(problem, config, method, directory):
    directory.mkdir(parents=True, exist_ok=True)
    is_sketch = method == "kr"
    sketch_path = config.get("sketch_path", "reuse_fused")
    if sketch_path not in ("separate", "reuse", "reuse_fused"):
        raise ValueError("Unknown sketch computation path")
    m = config["maxit"]
    eps = config["round_eps"]
    phase_names = ("initialization", "matvec", "orthogonalization", "rounding",
                   "normalization", "sketch", "least_squares", "recovery", "validation")
    phases = dict.fromkeys(phase_names, 0.0)
    start = time.perf_counter()
    history = []
    coordinates = []
    basis_hashes = []
    hessenberg = np.zeros((m + 2, m + 1))
    W = np.empty((config["rows"], m)) if is_sketch else None
    sketch = None
    fused_config = dict(workspace_mib=2048, sketch_workspace_mib=32)
    plan = channels(config["d"], 1, False)
    status = "iteration_limit"
    peak_rss = psutil.Process().memory_info().rss
    final_x = None
    sketch_column_seconds = 0.0

    @contextmanager
    def phase(name):
        before = time.perf_counter()
        try:
            yield
        finally:
            phases[name] += time.perf_counter() - before

    with phase("initialization"):
        g = problem["action"](problem["b"])
        g_norm = tt.norm_tt(g)
        rounded_g = tt.round_tt(g, eps)
        beta0 = tt.norm_tt(rounded_g)
        basis = [tt.scale_left(rounded_g, 1.0 / beta0)]
    if is_sketch:
        with phase("sketch"):
            sketch = make_kr_sketch(problem["shape"], config["rows"],
                                   1000 + config["seed"], 32 * 1024**2)
            rhs = sketch.apply(g).numpy()
            rhs_norm = la.norm(rhs)
    basis_hashes.append(fingerprint(basis[0]))
    initial = dict(iteration=0, arnoldi_steps=0, elapsed_seconds=0.0,
                   iteration_seconds=0.0, true_relative_residual=1.0,
                   model_relative_residual=1.0, backward_error=1.0,
                   basis_rank=max_rank(basis[0]), solution_rank=1,
                   nullspace_component=0.0)
    history.append(initial)
    with (directory / "progress.jsonl").open("w", encoding="utf-8") as log:
        log.write(json.dumps(initial) + "\n")
        for j in range(1, m + (1 if is_sketch else 2)):
            v = basis[-1]
            with phase("matvec"):
                u = problem["action"](v)
            if is_sketch:
                with phase("sketch"):
                    column_start = time.perf_counter()
                    if sketch_path == "reuse_fused":
                        W[:, j-1] = fused_image(sketch, u, 1.0 / (4*config["d"]),
                                                  plan, fused_config).numpy()
                    else:
                        first_image = problem["action"](v) if sketch_path == "separate" else u
                        second_image = problem["action"](first_image)
                        W[:, j-1] = sketch.apply(second_image).numpy()
                        del first_image, second_image
                    sketch_column_seconds += time.perf_counter() - column_start
            with phase("orthogonalization"):
                h = tt.inner_tt(v, u)
                remainder = tt.add_tt(u, tt.scale_left(v, -h))
            with phase("rounding"):
                w = tt.round_tt(remainder, eps)
            with phase("normalization"):
                subdiagonal = tt.norm_tt(w)
                next_v = tt.scale_left(w, 1.0 / subdiagonal) if subdiagonal > 0 else None
            hessenberg[j-1, j-1] = h
            hessenberg[j, j-1] = subdiagonal
            del u, remainder, w
            k = j if is_sketch else j-1
            if next_v is None and not is_sketch:
                k = min(j, m)
            if k > 0:
                with phase("least_squares"):
                    if is_sketch:
                        matrix = W[:, :k]
                        target = rhs
                        denominator = rhs_norm
                    elif next_v is None:
                        square = hessenberg[:j, :j]
                        matrix = (square @ square)[:, :k]
                        target = np.zeros(j)
                        target[0] = beta0
                        denominator = beta0
                    else:
                        matrix = hessenberg[:k+2, :k+1] @ hessenberg[:k+1, :k]
                        target = np.zeros(k+2)
                        target[0] = beta0
                        denominator = beta0
                    y, ls_rank, condition = least_squares(matrix, target)
                    model = float(la.norm(target-matrix @ y) / denominator)
                coordinate_row = dict(iteration=k, arnoldi_steps=j,
                    model_relative_residual=model, ls_rank=ls_rank,
                    ls_condition=condition, coefficient_norm=float(la.norm(y)),
                    basis_rank=max_rank(basis[k-1]), arnoldi_basis_rank=max_rank(v))
                coordinates.append(coordinate_row)
                checkpoint = (k == 1 or k % config["check_every"] == 0
                              or k == m or next_v is None)
                if checkpoint:
                    with phase("recovery"):
                        final_x = recover(basis[:k], y, config["update_eps"])
                    with phase("validation"):
                        metrics = actual_metrics(problem, g, g_norm, final_x)
                    peak_rss = max(peak_rss, psutil.Process().memory_info().rss)
                    row = dict(coordinate_row, **metrics,
                        elapsed_seconds=time.perf_counter()-start,
                        iteration_seconds=sum(phases[n] for n in phase_names
                                              if n not in ("recovery", "validation")),
                        phase_seconds=dict(phases))
                    history.append(row)
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    print(f"{method:10s} k={k:3d} rho={metrics['true_relative_residual']:.4e} "
                          f"model={model:.4e} rank(v,x)=({max_rank(v)},{metrics['solution_rank']}) "
                          f"time={row['elapsed_seconds']:.2f}s", flush=True)
                    if metrics["true_relative_residual"] <= config["target"]:
                        status = "true_residual_target_met"
                        break
            if next_v is None:
                status = "direction_breakdown"
                break
            basis.append(next_v)
            basis_hashes.append(fingerprint(next_v))
    result = dict(method=method, status=status, config=config, history=history,
                  coordinates=coordinates, phase_seconds=phases, basis_hashes=basis_hashes,
                  arnoldi_steps=j, correction_dimension=k,
                  peak_observed_rss_mib=peak_rss / 1024**2,
                  total_seconds=time.perf_counter()-start,
                  final=history[-1], true_diagnostic_uses_rounding=False,
                  baseline_objective="Hessenberg coordinate least squares",
                  sketch_objective="direct SAb - SA^2 V y",
                  solution_recovery="identical deterministic sequential TT-round",
                  sketch_path=sketch_path if is_sketch else None,
                  sketch_column_seconds=sketch_column_seconds,
                  operator_calls_for_direction=j, global_matrix_formed=False)
    save_json(directory / "result.json", result)
    np.savez_compressed(directory / "hessenberg.npz", H=hessenberg)
    if is_sketch:
        np.savez_compressed(directory / "sketch_data.npz", W=W[:, :k], rhs=rhs)
    if final_x is not None:
        torch.save(final_x.cores, directory / "solution.pt")
    return result


def execute(config, output):
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "config.json", config)
    problem = build_problem(config["n"], config["d"], seed=config["problem_seed"])
    metadata = dict(problem["metadata"])
    metadata["primary_metric"] = "||A(b-Ax)||_F / ||Ab||_F"
    save_json(output / "problem.json", metadata)
    # Warm up the imported dense linear algebra before either timed solver.
    warm = tt.round_tt(problem["b"], config["round_eps"])
    tt.norm_tt(warm)
    la.lstsq(np.eye(3), np.ones(3))
    order = config.get("method_order", ("coordinate", "kr"))
    results = [solve(problem, config, name, output/name) for name in order]
    common = min(len(r["basis_hashes"]) for r in results)
    identical = results[0]["basis_hashes"][:common] == results[1]["basis_hashes"][:common]
    if not identical:
        raise AssertionError("The two methods did not generate identical common TT directions")
    rows = []
    for result in results:
        for entry in result["history"]:
            rows.append(dict(method=result["method"], **{
                key: value for key, value in entry.items() if key != "phase_seconds"}))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output/"history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(config=config, common_basis_bitwise_identical=identical,
                   common_basis_count=common,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   python=sys.version, numpy=np.__version__, torch=torch.__version__,
                   thread_count=torch.get_num_threads(),
                   methods=[{key: result[key] for key in
                             ("method", "status", "final", "phase_seconds",
                              "total_seconds", "arnoldi_steps",
                              "correction_dimension", "peak_observed_rss_mib")}
                            for result in results])
    save_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--d", type=int, default=6)
    parser.add_argument("--maxit", type=int, default=50)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--round-eps", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--check-every", type=int, default=5)
    parser.add_argument("--sketch-path", choices=("separate", "reuse", "reuse_fused"),
                        default="reuse_fused")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    config = dict(n=args.n, d=args.d, maxit=args.maxit, rows=args.rows or 2*args.maxit,
                  seed=args.seed, problem_seed=2026, round_eps=args.round_eps,
                  update_eps=args.round_eps, target=1e-8, check_every=args.check_every,
                  window=1, preconditioner="none", restart=False, stta=False,
                  rank_cap=None, sketch_path=args.sketch_path)
    if config["rows"] < config["maxit"] or config["maxit"] < 1 or args.check_every < 1:
        raise ValueError("Require rows >= maxit >= 1 and check_every >= 1")
    execute(config, args.output)


if __name__ == "__main__":
    main()
