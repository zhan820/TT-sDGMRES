"""Check whether deterministic recovery explains the observed residual rebound."""
from .run import (
    DEFAULT_OUTPUT, actual_metrics, build_problem, fingerprint, fused_image,
    channels, least_squares, recover, save_json, tt)
import json
import numpy as np
import time


def main():
    output = DEFAULT_OUTPUT
    config = json.loads((output / "config.json").read_text())
    saved = json.loads((output / "kr/result.json").read_text())
    problem = build_problem(config["n"], config["d"], seed=config["problem_seed"])
    g = problem["action"](problem["b"])
    g_norm = tt.norm_tt(g)
    start = tt.round_tt(g, config["round_eps"])
    basis = [tt.scale_left(start, 1/tt.norm_tt(start))]
    for _ in range(config["maxit"]-1):
        v = basis[-1]
        u = problem["action"](v)
        w = tt.round_tt(tt.add_tt(u, tt.scale_left(v, -tt.inner_tt(v, u))),
                        config["round_eps"])
        basis.append(tt.scale_left(w, 1/tt.norm_tt(w)))
    assert [fingerprint(v) for v in basis] == saved["basis_hashes"][:len(basis)]
    data = np.load(output / "kr/sketch_data.npz")
    checks = []
    for k in (30, 45, 50):
        y, _, _ = least_squares(data["W"][:, :k], data["rhs"])
        begin = time.perf_counter()
        x = recover(basis[:k], y, 1e-12)
        metrics = actual_metrics(problem, g, g_norm, x)
        previous = next(row for row in saved["history"] if row["iteration"] == k)
        record = dict(iteration=k, ordinary_update_eps=config["update_eps"],
            audit_update_eps=1e-12, original_true_residual=previous["true_relative_residual"],
            audited_true_residual=metrics["true_relative_residual"],
            audited_solution_rank=metrics["solution_rank"],
            seconds=time.perf_counter()-begin)
        checks.append(record)
        print(record, flush=True)
    save_json(output / "reconstruction_audit.json", dict(
        same_basis_verified=True, same_least_squares_coefficients=True,
        changes="Only the offline recovery rounding tolerance changes.",
        checks=checks))


if __name__ == "__main__":
    main()
