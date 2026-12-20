"""Measure reuse and fused contraction in the existing Neumann comparison."""
from .run import (
    DEFAULT_OUTPUT, ROOT, build_problem, fingerprint, fused_image, channels,
    make_kr_sketch, save_json, solve, tt)
from contextlib import redirect_stdout
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import scipy.linalg as la
import torch


PATHS = ("separate", "reuse", "reuse_fused")


def main():
    output = DEFAULT_OUTPUT / "sketch_paths"
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((DEFAULT_OUTPUT / "config.json").read_text())
    problem = build_problem(config["n"], config["d"], seed=config["problem_seed"])
    config.pop("method_order", None)
    save_json(output / "config.json", config)
    g = problem["action"](problem["b"])
    v = tt.round_tt(g, config["round_eps"])
    v = tt.scale_left(v, 1/tt.norm_tt(v))
    u = problem["action"](v)
    sketch = make_kr_sketch(problem["shape"], config["rows"], 1000+config["seed"],
                           32*1024**2)
    warm_images = [
        sketch.apply(problem["action"](problem["action"](v))),
        sketch.apply(problem["action"](u)),
        fused_image(sketch, u, 1/(4*config["d"]), channels(config["d"], 1, False),
                    dict(workspace_mib=2048, sketch_workspace_mib=32))]
    warm_differences = [
        float(torch.linalg.vector_norm(value-warm_images[0])
              / torch.linalg.vector_norm(warm_images[0]))
        for value in warm_images]
    assert max(warm_differences) < 1e-12
    tt.norm_tt(v)
    la.lstsq(np.eye(3), np.ones(3))
    runs = {name: [] for name in PATHS}
    timings = []
    for repeat in range(3):
        order = PATHS[repeat:] + PATHS[:repeat]
        for name in order:
            directory = output / f"repeat_{repeat+1}" / name
            directory.mkdir(parents=True, exist_ok=True)
            with (directory/"console.log").open("w", encoding="utf-8") as log:
                with redirect_stdout(log):
                    result = solve(problem, dict(config, sketch_path=name), "kr", directory)
            runs[name].append((directory, result))
            row = dict(repeat=repeat+1, path=name,
                       sketch_column_seconds=result["sketch_column_seconds"],
                       sketch_total_seconds=result["phase_seconds"]["sketch"],
                       total_seconds=result["final"]["elapsed_seconds"],
                       true_relative_residual=result["final"]["true_relative_residual"],
                       model_relative_residual=result["final"]["model_relative_residual"])
            timings.append(row)
            print(row, flush=True)
    reference_dir, reference = runs["separate"][0]
    reference_w = np.load(reference_dir / "sketch_data.npz")["W"]
    reference_x = tt.TTN(torch.load(reference_dir/"solution.pt", weights_only=True))
    reference_xnorm = tt.norm_tt(reference_x)
    verification = []
    for name in PATHS:
        directory, result = runs[name][0]
        assert result["basis_hashes"] == reference["basis_hashes"]
        data = np.load(directory / "sketch_data.npz")
        relative_w = float(la.norm(data["W"]-reference_w) / la.norm(reference_w))
        assert relative_w < 1e-12
        candidate = tt.TTN(torch.load(directory/"solution.pt", weights_only=True))
        difference = tt.add_tt(candidate, tt.scale_left(reference_x, -1.0))
        relative_solution = tt.norm_tt(difference) / reference_xnorm
        verification.append(dict(path=name, common_basis_bitwise_identical=True,
                                 relative_sketch_matrix_difference=relative_w,
                                 relative_final_solution_difference=relative_solution))
    aggregates = {}
    for name in PATHS:
        matching = [row for row in timings if row["path"] == name]
        keys = ("sketch_column_seconds", "sketch_total_seconds", "total_seconds",
                "true_relative_residual", "model_relative_residual")
        aggregates[name] = {
            key: dict(median=float(np.median([row[key] for row in matching])),
                      minimum=min(row[key] for row in matching),
                      maximum=max(row[key] for row in matching))
            for key in keys}
    with (output/"timings.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(timings[0]))
        writer.writeheader()
        writer.writerows(timings)
    summary = dict(config=config, repeats=3, warmup_relative_differences=warm_differences,
        methods=aggregates, verification=verification,
        primary_timing="Accumulated computation of the 50 sketch columns",
        total_timing="Complete solve including all checkpoint recovery and residual verification",
        paths=dict(
            separate="Compute Av for Arnoldi, separately recompute Av and A(Av), then apply S.",
            reuse="Reuse Arnoldi's unrounded Av, explicitly form A(Av), then apply S.",
            reuse_fused="Reuse Arnoldi's unrounded Av, directly contract S A(Av) with local Neumann kernels."),
        previous_experiment_path="reuse_fused",
        run_source_sha256=hashlib.sha256((ROOT/"experiments/incomplete_vs_sketch/run.py").read_bytes()).hexdigest(),
        driver_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save_json(output/"summary.json", summary)
    print("Verification", verification, flush=True)


if __name__ == "__main__":
    main()
