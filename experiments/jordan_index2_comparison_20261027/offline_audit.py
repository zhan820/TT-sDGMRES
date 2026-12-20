"""Post-run correctness audit; never called by a timed numerical solver."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    root = args.run_root.resolve()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    source = root/"source"
    sys.path.insert(0, str(source))
    from experiments.jordan_index2_comparison_20261027.problem import build_problem
    from experiments.neumann_papertruncation_20261024.shared import core, torch, add_tt, np
    from experiments.neumann_dense_pair_20261026.dense_problem import tt_to_dense
    from scipy.linalg.blas import dnrm2
    cfg = json.loads((root/"config.json").read_text(encoding="utf-8"))
    metadata = json.loads((root/"problem.json").read_text(encoding="utf-8"))
    p = build_problem(cfg["n"], d=cfg["d"], seed=cfg["problem_seed"],
        reference_terms=cfg["reference_terms"], null_component=cfg["null_component"],
        diffusion=cfg["diffusion"], jordan_index=cfg["jordan_index"],
        jordan_strength=cfg["jordan_strength"], tail_min=cfg["tail_min"], tail_max=cfg["tail_max"])
    digest = hashlib.sha256()
    for key in ("b", "q", "reference"):
        for g in p[key].cores:
            digest.update(g.numpy().tobytes())
    for g in p["operator_cores"]:
        digest.update(g.numpy().tobytes())
    assert digest.hexdigest() == metadata["input_sha256"], "Reconstructed reference belongs to a different input"
    reference_norm = float(core.norm_tt(p["reference"]))
    summaries = json.loads((root/"summary.json").read_text(encoding="utf-8"))
    rows = []
    for item in summaries:
        if not item.get("solution_path"):
            rows.append(dict(method=item["method"], audited=False, reason="No saved verified candidate"))
            continue
        if item["method"] == "dgmres":
            x = np.load(item["solution_path"], allow_pickle=False)
            ref = tt_to_dense(p["reference"])
            error = float(dnrm2(x-ref))/reference_norm
            del x, ref
        else:
            x = core.TTN(torch.load(item["solution_path"], map_location="cpu", weights_only=True))
            delta = add_tt(x, core.scale_left(p["reference"], -1.))
            error = float(core.norm_tt(delta))/reference_norm
            del x, delta
        rows.append(dict(method=item["method"], audited=True,
            transformed_backward_error=item["metrics"]["spectral_backward_error"],
            offline_relative_solution_error=error,
            relative_generalized_nullspace_component=item["metrics"].get("relative_generalized_nullspace_component"),
            used_for_stopping=False, used_for_direction_selection=False))
    report = dict(kind="post-run implementation/interpretation audit", primary_metric_unchanged=True,
        reference_generated_after_all_timed_runs=True, same_input_sha256=True, reference_norm=reference_norm,
        note="A small normalized transformed residual does not imply a similarly small Drazin solution error on an ill-conditioned high-index problem.",
        rows=rows)
    (root/"offline_correctness_audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
