"""Post-solve dense-vector audit with an independent sparse Neumann action.

No N-by-N matrix is constructed. Dense N-vectors are used ONLY here after
timing the TT solvers. Never run this audit concurrently with timing trials.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path


DEFAULT_BACKEND = (Path(__file__).resolve().parents[1] / 'pytorch_version')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="+", required=True,
                        help="Result JSON files or folders containing method__seed*.json.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", type=Path, default=DEFAULT_BACKEND)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")

    sys.path.insert(0, str(args.backend.resolve()))
    import runtime_setup  # Safe MKL policy must precede all numerical imports.
    import numpy as np
    import scipy.sparse
    import torch
    from threadpoolctl import threadpool_limits
    import tt_core as core
    from run import load_experiments

    torch.set_num_threads(args.threads)
    paths = []
    for source in args.results:
        paths.extend(sorted(source.glob("*__seed*.json")) if source.is_dir() else [source])
    paths = sorted(set(path.resolve() for path in paths))
    if not paths:
        raise FileNotFoundError("No saved solver result JSONs were found.")

    checks, problems = [], {}
    with threadpool_limits(limits=args.threads):
        engine = load_experiments(threads=args.threads)
        for path in paths:
            payload = json.loads(path.read_text(encoding="utf8"))
            summary = payload["summary"]
            metadata = summary["problem"]
            n, d = int(metadata["n_mode"]), int(metadata["d"])
            if metadata.get("index") != 1 or any(int(s) != n for s in metadata["shape"]):
                raise ValueError("This independent audit is specifically for the index-1 Neumann case.")
            key = (n, d, int(metadata["seed"]), int(metadata["cp_rank"]), float(metadata["null_ratio"]))
            if key not in problems:
                problem = engine.make_problem_nd(n_mode=n, d=d, seed=key[2], max_mode=n - 1,
                                                 cp_rank=key[3], null_ratio=key[4])
                rhs = problem["b"].dense().detach().cpu().numpy()
                reference = problem["xstar"].dense().detach().cpu().numpy()
                # Construct the scalar Neumann difference operator independently.
                # The h^-2 factors cancel in L / (d * lambda_max(L)).
                diagonal = np.full(n, 2.0)
                diagonal[[0, -1]] = 1.0
                laplacian = scipy.sparse.diags((-np.ones(n - 1), diagonal, -np.ones(n - 1)),
                                              offsets=(-1, 0, 1), format="csr")
                normalization = d * 2.0 * (1.0 + math.cos(math.pi / n))
                laplacian = laplacian / normalization

                def apply_dense(tensor, one_d=laplacian, dimension=d, mode_size=n):
                    result = np.zeros(tensor.shape, dtype=np.float64)
                    for axis in range(dimension):
                        leading = np.moveaxis(tensor, axis, 0)
                        mode_product = one_d @ leading.reshape(mode_size, -1)
                        result += np.moveaxis(mode_product.reshape(leading.shape), 0, axis)
                    return result

                transformed_rhs_norm = float(np.linalg.norm(apply_dense(rhs).reshape(-1)))
                problems[key] = (rhs, reference, apply_dense, transformed_rhs_norm)
            rhs, reference, apply_dense, transformed_rhs_norm = problems[key]
            solution_path = path.with_name(path.stem + "_solution.pt")
            cores = torch.load(solution_path, map_location="cpu", weights_only=True)
            solution_tt = core.TTN(cores)
            if solution_tt.shape != tuple(metadata["shape"]):
                raise ValueError("Saved TT solution shape differs from the problem metadata.")
            solution = solution_tt.dense().detach().cpu().numpy()
            residual = rhs - apply_dense(solution)
            transformed_residual = apply_dense(residual)
            solution_norm = float(np.linalg.norm(solution.reshape(-1)))
            transformed_norm = float(np.linalg.norm(transformed_residual.reshape(-1)))
            target = float(summary.get("target_eta", summary.get("config", {}).get("target_eta", 1e-7)))
            independent = dict(
                eta=transformed_norm / (solution_norm + transformed_rhs_norm),
                transformed_relative_residual=transformed_norm / transformed_rhs_norm,
                ordinary_relative_residual=float(np.linalg.norm(residual.reshape(-1)) / np.linalg.norm(rhs.reshape(-1))),
                forward_error=float(np.linalg.norm((solution - reference).reshape(-1)) / np.linalg.norm(reference.reshape(-1))),
                relative_target_space_leakage=abs(float(np.sum(solution))) / (math.sqrt(solution.size) * max(solution_norm, 1e-300)),
                transformed_residual_norm=transformed_norm,
                solution_norm=solution_norm,
                transformed_rhs_norm=transformed_rhs_norm,
            )
            independent["target_met"] = bool(math.isfinite(independent["eta"]) and independent["eta"] <= target)
            comparisons = {}
            for field in ("eta", "transformed_relative_residual", "ordinary_relative_residual",
                          "forward_error", "relative_target_space_leakage"):
                actual, reported = independent[field], float(summary[field])
                difference = abs(actual - reported)
                allowance = 1e-12 + 1e-6 * max(abs(actual), abs(reported))
                if field == "relative_target_space_leakage":
                    allowance = 1e-11
                comparisons[field] = dict(independent=actual, reported=reported,
                                          absolute_difference=difference, allowed_difference=allowance,
                                          consistent=bool(math.isfinite(actual) and difference <= allowance))
            passed = all(item["consistent"] for item in comparisons.values())
            passed = passed and independent["target_met"] == bool(summary["target_met"])
            check = dict(source=str(path), solution=str(solution_path), unknowns=int(solution.size),
                         shape=list(solution.shape), method=summary["method"],
                         target_eta=target, passed=passed, independent=independent, comparisons=comparisons,
                         source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         solution_sha256=hashlib.sha256(solution_path.read_bytes()).hexdigest())
            checks.append(check)
            print(json.dumps(dict(file=path.name, passed=passed, independent_eta=independent["eta"],
                                  independent_forward_error=independent["forward_error"])), flush=True)

    report = dict(passed=all(item["passed"] for item in checks), count=len(checks), checks=checks,
                  method="Dense tensor vectors with independently constructed 1D scipy.sparse Neumann actions on each mode; no full operator and no TT operator/norm calls.",
                  scope="Post-solve verification only; none of this time or dense memory belongs to the TT solve.",
                  verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  python=sys.version, threads=args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    if not report["passed"]:
        raise SystemExit("Independent verification found discrepancies; see " + str(args.output))
    print("All independent dense-vector checks passed: " + str(args.output), flush=True)


if __name__ == "__main__":
    main()
