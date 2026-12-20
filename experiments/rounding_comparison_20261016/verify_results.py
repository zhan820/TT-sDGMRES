"""Independently audit saved Neumann TT-DGMRES comparisons after timing.

This script does not import the solver or its TT arithmetic. It expands only
the saved vectors, applies independently constructed sparse 1-D differences,
and obtains the Drazin reference with an orthonormal multidimensional DCT.
Never execute it concurrently with a timed experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path


DEFAULT_BACKEND = (Path(__file__).resolve().parents[1] / 'pytorch_version')


def expand_cores(cores):
    """Expand TT cores with NumPy contractions, independent of TTN.dense."""
    import numpy as np

    if not isinstance(cores, (list, tuple)) or not cores:
        raise ValueError("Expected a nonempty list of TT cores")
    arrays = [np.asarray(c.detach().cpu().numpy(), dtype=np.float64) for c in cores]
    if any(c.ndim != 3 or not np.all(np.isfinite(c)) for c in arrays):
        raise ValueError("Every saved TT core must be finite and three-dimensional")
    if arrays[0].shape[0] != 1 or arrays[-1].shape[-1] != 1:
        raise ValueError("Invalid TT boundary ranks")
    value = arrays[0][0]
    for previous, current in zip(arrays, arrays[1:]):
        if previous.shape[2] != current.shape[0]:
            raise ValueError("Adjacent TT ranks do not match")
        value = np.tensordot(value, current, axes=([-1], [0]))
    return value[..., 0]


def make_independent_operator(n, d):
    """Unit-spectral-norm Neumann Kronecker sum, without an N-by-N matrix."""
    import numpy as np
    import scipy.sparse

    diagonal = np.full(n, 2.0)
    diagonal[[0, -1]] = 1.0
    one_d = scipy.sparse.diags(
        (-np.ones(n - 1), diagonal, -np.ones(n - 1)),
        offsets=(-1, 0, 1), format="csr")
    # The mesh h^-2 factors cancel under the experiment's normalization.
    normalization = 2.0 * d * (1.0 + math.cos(math.pi / n))
    one_d = one_d / normalization

    def apply(tensor):
        if tuple(tensor.shape) != (n,) * d:
            raise ValueError("Dense vector shape disagrees with n and d")
        result = np.zeros(tensor.shape, dtype=np.float64)
        for axis in range(d):
            leading = np.moveaxis(tensor, axis, 0)
            product = one_d @ leading.reshape(n, -1)
            result += np.moveaxis(product.reshape(leading.shape), 0, axis)
        return result

    lambdas = np.zeros((n,) * d, dtype=np.float64)
    local = 2.0 * (1.0 - np.cos(np.pi * np.arange(n) / n)) / normalization
    for axis in range(d):
        broadcast = [1] * d
        broadcast[axis] = n
        lambdas += local.reshape(broadcast)
    return apply, lambdas


def dct_drazin(rhs, eigenvalues):
    """Solve on the nonzero spectrum, setting the constant-mode solution to zero."""
    import numpy as np
    from scipy.fft import dctn, idctn

    coefficients = dctn(rhs, type=2, norm="ortho")
    solution_coefficients = np.zeros_like(coefficients)
    np.divide(coefficients, eigenvalues, out=solution_coefficients,
              where=eigenvalues > 0)
    return idctn(solution_coefficients, type=2, norm="ortho")


def self_test():
    """Check sparse/DCT agreement and TT expansion on tiny analytical examples."""
    import numpy as np
    import torch
    from scipy.fft import dctn, idctn

    rng = np.random.default_rng(20261016)
    n, d = 4, 3
    apply, spectrum = make_independent_operator(n, d)
    x = rng.standard_normal((n,) * d)
    x -= np.mean(x)
    transformed = idctn(spectrum * dctn(x, type=2, norm="ortho"), type=2, norm="ortho")
    assert np.max(np.abs(apply(x) - transformed)) < 2e-14
    rhs = apply(x) + 0.2 * np.ones_like(x)
    reference = dct_drazin(rhs, spectrum)
    assert np.max(np.abs(reference - x)) < 3e-14
    assert abs(float(np.max(spectrum)) - 1.0) < 1e-14
    assert np.count_nonzero(spectrum == 0.0) == 1
    vectors = [rng.standard_normal(n) for _ in range(d)]
    cores = [torch.tensor(v.reshape(1, n, 1)) for v in vectors]
    expected = np.einsum("i,j,k->ijk", *vectors)
    assert np.max(np.abs(expand_cores(cores) - expected)) < 1e-14
    return {"passed": True, "shape": [n] * d,
            "tests": ["sparse action equals DCT diagonalization", "Drazin solution of incompatible RHS",
                      "unit operator norm and one zero eigenvalue", "independent TT expansion"]}


def audit_result(path, cached_problems, torch, max_unknowns):
    import numpy as np

    payload = json.loads(path.read_text(encoding="utf8"))
    summary = payload["summary"]
    metadata = summary["problem"]
    n, d = int(metadata["n_mode"]), int(metadata["d"])
    if int(metadata.get("index", 1)) != 1 or n < 3 or d < 2:
        raise ValueError("This verifier applies only to the index-1 Neumann experiment")
    if n ** d > max_unknowns:
        raise ValueError(f"Dense audit size {n ** d} exceeds the explicit cap {max_unknowns}")
    if tuple(metadata.get("shape", [n] * d)) != (n,) * d:
        raise ValueError("Unexpected problem shape")
    if not math.isclose(float(metadata.get("operator_norm_scaled", 1.0)), 1.0):
        raise ValueError("Expected the unit-norm normalized Neumann operator")
    vectors_path = path.parent / "problem_vectors.pt"
    cache_key = (str(vectors_path.resolve()), n, d)
    if cache_key not in cached_problems:
        saved = torch.load(vectors_path, map_location="cpu", weights_only=True)
        rhs = expand_cores(saved["b"])
        if rhs.shape != (n,) * d:
            raise ValueError("Saved RHS shape disagrees with metadata")
        apply, spectrum = make_independent_operator(n, d)
        reference = dct_drazin(rhs, spectrum)
        reference_norm = float(np.linalg.norm(reference.reshape(-1)))
        source_checks = {}
        if "xstar" in saved:
            stored_reference = expand_cores(saved["xstar"])
            relative_error = float(np.linalg.norm((stored_reference - reference).reshape(-1))) / max(reference_norm, 1e-300)
            source_checks["saved_reference_vs_independent_DCT"] = {
                "relative_difference": relative_error, "passed": relative_error < 1e-10}
        rhs_norm = float(np.linalg.norm(rhs.reshape(-1)))
        transformed_rhs_norm = float(np.linalg.norm(apply(rhs).reshape(-1)))
        incompatible_size = abs(float(np.sum(rhs))) / math.sqrt(rhs.size)
        source_checks["RHS_is_incompatible"] = {
            "nullspace_component_norm": incompatible_size,
            "passed": incompatible_size > 1e-12 * rhs_norm}
        cached_problems[cache_key] = (rhs, reference, apply, reference_norm, rhs_norm,
                                      transformed_rhs_norm, source_checks)
    rhs, reference, apply, reference_norm, rhs_norm, rhs_image_norm, source_checks = cached_problems[cache_key]
    solution_path = path.with_name(path.stem + "_solution.pt")
    solution = expand_cores(torch.load(solution_path, map_location="cpu", weights_only=True))
    if solution.shape != rhs.shape:
        raise ValueError("Solution shape differs from RHS")
    residual = rhs - apply(solution)
    transformed_norm = float(np.linalg.norm(apply(residual).reshape(-1)))
    solution_norm = float(np.linalg.norm(solution.reshape(-1)))
    denominator = solution_norm + rhs_image_norm
    independent = dict(
        eta=transformed_norm / denominator,
        transformed_relative_residual=transformed_norm / rhs_image_norm,
        ordinary_relative_residual=float(np.linalg.norm(residual.reshape(-1))) / rhs_norm,
        forward_error=float(np.linalg.norm((solution - reference).reshape(-1))) / max(reference_norm, 1e-300),
        relative_target_space_leakage=abs(float(np.sum(solution))) / (math.sqrt(solution.size) * max(solution_norm, 1e-300)),
        transformed_residual_norm=transformed_norm, solution_norm=solution_norm,
        transformed_rhs_norm=rhs_image_norm)
    target = float(summary.get("target_eta", summary.get("config", {}).get("target_eta", 1e-7)))
    independent["residual_target_met"] = bool(math.isfinite(independent["eta"]) and independent["eta"] <= target)
    independent["target_met"] = bool(independent["residual_target_met"]
                                      and independent["relative_target_space_leakage"] <= 1e-12)
    comparisons = {}
    for field in ("eta", "transformed_relative_residual", "ordinary_relative_residual", "forward_error",
                  "relative_target_space_leakage", "transformed_residual_norm", "solution_norm"):
        if summary.get(field) is None:
            continue
        reported, actual = float(summary[field]), independent[field]
        difference = abs(reported - actual)
        allowance = 1e-12 + 1e-6 * max(abs(reported), abs(actual))
        if field == "relative_target_space_leakage":
            allowance = 1e-11
        comparisons[field] = dict(independent=actual, reported=reported,
                                  absolute_difference=difference, allowed_difference=allowance,
                                  consistent=bool(math.isfinite(actual) and difference <= allowance))
    if "eta" not in comparisons or "target_met" not in summary:
        raise ValueError("Result must report eta and target_met")
    target_consistent = independent["target_met"] == bool(summary["target_met"])
    leakage_ok = independent["relative_target_space_leakage"] < 1e-10
    passed = (all(c["consistent"] for c in comparisons.values()) and target_consistent
              and leakage_ok and all(c["passed"] for c in source_checks.values()))
    return dict(source=str(path), solution=str(solution_path), method=summary.get("method"),
                seed=summary.get("seed", summary.get("config", {}).get("seed")),
                shape=list(solution.shape), unknowns=int(solution.size), passed=bool(passed),
                target_eta=target, target_classification_consistent=target_consistent,
                target_space_guard_passed=bool(leakage_ok), independent=independent,
                comparisons=comparisons, source_checks=source_checks,
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                solution_sha256=hashlib.sha256(solution_path.read_bytes()).hexdigest(),
                problem_vectors_sha256=hashlib.sha256(vectors_path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="+", help="JSONs or experiment directories")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backend", type=Path, default=DEFAULT_BACKEND)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-unknowns", type=int, default=2_000_000)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.max_unknowns < 1:
        parser.error("threads and max-unknowns must be positive")
    if not args.self_test and (not args.results or not args.output):
        parser.error("--results and --output are required unless using --self-test")
    sys.path.insert(0, str(args.backend.resolve()))
    import runtime_setup  # Only the Windows MKL environment policy is reused.
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        tests = self_test()
        print(json.dumps({"verifier_self_test": tests}), flush=True)
        if not args.results:
            return
        paths = []
        for source in args.results:
            paths.extend(sorted(source.glob("*__seed*.json")) if source.is_dir() else [source])
        paths = sorted(set(p.resolve() for p in paths))
        if not paths:
            raise FileNotFoundError("No trial JSONs were found")
        checks, problems = [], {}
        for path in paths:
            check = audit_result(path, problems, torch, args.max_unknowns)
            checks.append(check)
            print(json.dumps(dict(file=path.name, passed=check["passed"],
                                  target_met=check["independent"]["target_met"],
                                  independent_eta=check["independent"]["eta"],
                                  independent_forward_error=check["independent"]["forward_error"])), flush=True)
    report = dict(passed=all(c["passed"] for c in checks), count=len(checks), checks=checks,
                  all_targets_met=all(c["independent"]["target_met"] for c in checks),
                  method="Independent NumPy TT expansion, scipy sparse Neumann action, and orthonormal DCT Drazin reference",
                  scope="Post-timing verification; dense audit costs excluded from measured TT solver times",
                  note="passed means reported metrics and classifications are correct, not necessarily that every solve converged",
                  self_test=tests, python=sys.version, threads=args.threads,
                  verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if args.output is None:
        parser.error("--output is required when --results is provided")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    if not report["passed"]:
        raise SystemExit("Independent verification found inconsistent results: " + str(args.output))
    print("Independent verification passed: " + str(args.output), flush=True)


if __name__ == "__main__":
    main()
