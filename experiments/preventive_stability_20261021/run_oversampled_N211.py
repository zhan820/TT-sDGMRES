"""One controlled end-to-end follow-up, changing only the KRP small-cap rule."""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/triggered_stability_20261019"))
spec = importlib.util.spec_from_file_location(
    "original_triggered_runner", ROOT / "experiments/triggered_stability_20261019/run_experiments.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)  # The original runner configures the Windows runtime.
from oversampled_round import OversampledKRPRounder


def main():
    output_dir = ROOT / "output/experiments/preventive_stability_20261021/oversampled_rescue_N211"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "record.jsonl"
    if output.exists() or (output_dir / "protocol.json").exists():
        raise FileExistsError("This single run already has output; refusing to overwrite it")
    case = dict(name="N8x4", n=8, d=4, seed=103, family="neumann")
    config = dict(rows=480, auxiliary_rows=480,
                  solver=dict(maxit=240, tol=1e-9, round_eps=1e-11, check_every=1,
                              white_threshold=1e4, restart_threshold=1e6,
                              stagnation_window=10, stagnation_ratio=.9, white_wait=0,
                              max_restarts=6, fallback_budget=4, restart_requires_stagnation=False,
                              guard_innovation=.1, guard_budgets=(4, 8), restart_canonicalize=True,
                              max_seconds=120., max_basis_bytes=512 * 1024**2))
    common = runner.original_solver.common
    sources = [Path(__file__), Path(sys.modules["oversampled_round"].__file__),
               Path(runner.__file__), Path(runner.stability_solver.__file__),
               Path(runner.original_solver.__file__), Path(common.__file__),
               Path(common.core.__file__), Path(sys.modules["runtime_setup"].__file__),
               ROOT / "experiments/rounding_comparison_20261016/random_round.py",
               ROOT / "experiments/pure_rr_convergence_20261019/problems.py",
               ROOT / "experiments/sketch_select_orth_20261019/orthogonalization.py",
               ROOT / "experiments/sketch_scaling_20261018/bounded_sketches.py",
               ROOT / "experiments/sketch_comparison_20261018/sketches.py",
               ROOT / "experiments/ttstack_paper_sync_20261018/fused_sketch.py"]
    protocol = dict(case=case, method="rescue", sketch_seed=211, round_seed=20261022,
                    auxiliary_seed=7000214, config=config,
                    only_change="KRP cap<=initial_block uses all existing initial columns for its range basis",
                    stopping="Original direct sketched transformed residual only",
                    diagnostics="Original runner post-run dense basis and solution diagnostics",
                    evidence_scope="One follow-up run; timing is not evidence of speed improvement",
                    source_sha256={}, source_snapshots={})
    for path in sources:
        protocol["source_sha256"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            relative = Path("workspace") / path.relative_to(ROOT)
        except ValueError:
            relative = Path("external_runtime") / path.name
        destination = output_dir / "sources" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        assert hashlib.sha256(destination.read_bytes()).hexdigest() == protocol["source_sha256"][str(path)]
        protocol["source_snapshots"][str(path)] = str(Path("sources") / relative)
    (output_dir / "protocol.json").write_text(
        json.dumps(runner.finite(protocol), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    factory = common._make_rounder

    def modified_factory(mode, seed):
        if mode == "randomized":
            return OversampledKRPRounder(common.core, int(seed), initial_block=8, increment=8,
                                         validation_samples=16, safety_factor=.5)
        return factory(mode, seed)

    runner.torch.set_num_threads(1)
    runner.torch.set_num_interop_threads(1)
    common._make_rounder = modified_factory
    try:
        with runner.threadpool_limits(limits=1):
            runner.record_run(case, (211, 20261022), "rescue", config, output)
    finally:
        common._make_rounder = factory
    data = json.loads(output.read_text(encoding="utf-8"))
    data["rounder_variant"] = protocol["only_change"]
    output.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    runner.summarize(output)
    summary = dict(iterations=data["summary"]["iterations"],
                   status=data["summary"]["iteration_status"],
                   sketched_relative_residual=data["summary"]["sketched_relative_residual"],
                   completed_restarts=data["summary"]["completed_restarts"],
                   reconstruction=data["reconstructions"][0],
                   final_condition=data["final_cycle_physical_basis_condition"],
                   peak_condition=data["max_physical_basis_condition"],
                   seconds=data["total_seconds"])
    print(json.dumps(runner.finite(summary), ensure_ascii=False, indent=2, allow_nan=False))
    print("Saved", output)


if __name__ == "__main__":
    main()
