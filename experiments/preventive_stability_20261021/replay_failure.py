"""Capture and replay the historical N211 KRP failure without changing its run.

The live solve uses the original factory and original sum_round unchanged.
Only a failed call's inputs and pre-call RNG state are retained. Afterwards,
the original and oversampled rounders replay that same call independently.
Dense reference diagnostics run only after the solver and both local replays;
they never affect solver stopping or acceptance of the randomized truncation.
"""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in ("triggered_stability_20261019", "pure_rr_convergence_20261019",
               "sketch_scaling_20261018"):
    sys.path.insert(0, str(ROOT / "experiments" / folder))
import stability_solver  # Configure the Windows numerical runtime first.
from problems import setup_problem
from bounded_sketches import make_bounded_sketch
from oversampled_round import OversampledKRPRounder
import numpy as np
from threadpoolctl import threadpool_limits

common = stability_solver.common
torch = common.torch


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    return value


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tensor_digest(value):
    return digest(value.detach().cpu().contiguous().numpy().tobytes())


def dense(vector):
    """Independent contraction; extended precision only when supported locally."""
    cores = [g.detach().cpu().numpy().astype(np.longdouble) for g in vector.cores]
    answer = cores[0][0]
    for core in cores[1:]:
        answer = np.tensordot(answer, core, axes=([-1], [0]))
    return answer[..., 0].reshape(-1)


def vector_norm(value):
    return np.sqrt(np.sum(value * value, dtype=np.longdouble))


def replay(captured, experimental):
    options = captured["rounder_options"]
    rounder_type = OversampledKRPRounder if experimental else common.KRPRounder
    rounder = rounder_type(common.core, captured["factory_seed"], **options)
    rounder.generator.set_state(captured["rng_state"].clone())
    item = dict(method="oversampled" if experimental else "original",
                starting_rng_sha256=tensor_digest(rounder.generator.get_state()),
                eps=captured["eps"], rounder_options=options)
    answer = None
    try:
        answer = rounder.sum_round(captured["tensors"], captured["weights"], captured["eps"])
        item.update(status="ok", output_ranks=answer.ranks,
                    output_core_hashes=[tensor_digest(g) for g in answer.cores],
                    last_info=rounder.last_info)
    except Exception as exc:
        item.update(status="error", error=repr(exc))
    item["round_stats"] = dict(rounder.stats)
    item["ending_rng_sha256"] = tensor_digest(rounder.generator.get_state())
    return item, answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "output/experiments/preventive_stability_20261021/replay_N211")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("protocol.json", "result.json", "captured_call.pt"):
        if (args.output_dir / filename).exists():
            raise FileExistsError("Choose a new output directory; refusing to overwrite " + filename)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    config = dict(maxit=240, tol=1e-9, round_eps=1e-11, check_every=1,
                  white_threshold=1e4, restart_threshold=1e6,
                  stagnation_window=10, stagnation_ratio=.9, white_wait=0,
                  max_restarts=6, fallback_budget=4, restart_requires_stagnation=False,
                  guard_innovation=.1, guard_budgets=(4, 8), restart_canonicalize=True,
                  max_seconds=120., max_basis_bytes=512 * 1024**2)
    sources = [Path(__file__), Path(stability_solver.__file__),
               Path(sys.modules["oversampled_round"].__file__),
               Path(common.__file__), Path(common.core.__file__),
               Path(sys.modules["runtime_setup"].__file__),
               Path(stability_solver.original_solver.__file__),
               ROOT / "experiments/rounding_comparison_20261016/random_round.py",
               ROOT / "experiments/pure_rr_convergence_20261019/problems.py",
               ROOT / "experiments/sketch_select_orth_20261019/orthogonalization.py",
               ROOT / "experiments/sketch_scaling_20261018/bounded_sketches.py",
               ROOT / "experiments/sketch_comparison_20261018/sketches.py",
               ROOT / "experiments/ttstack_paper_sync_20261018/fused_sketch.py"]
    protocol = dict(case=dict(name="N8x4", n=8, d=4, seed=103, family="neumann"),
                    sketch_seed=211, round_seed=20261022, auxiliary_seed=7000214,
                    sketch="otts_r8", rows=480, auxiliary_rows=480,
                    solver=dict(method="rescue", **config),
                    capture="Original call and exception propagated unchanged; snapshot inputs only on failure",
                    replay="Both rounders reset to identical saved pre-call RNG state and inputs",
                    diagnostics="Post-run independent dense weighted sum; no solver residual checks",
                    dense_precision=dict(dtype=str(np.dtype(np.longdouble)),
                                         eps=float(np.finfo(np.longdouble).eps),
                                         extended_beyond_float64=bool(np.finfo(np.longdouble).eps < np.finfo(float).eps)),
                    source_sha256={str(path): digest(path.read_bytes()) for path in sources})
    protocol["source_snapshots"] = {}
    for path in sources:
        try:
            relative = Path("workspace") / path.relative_to(ROOT)
        except ValueError:
            relative = Path("external_runtime") / path.name
        destination = args.output_dir / "sources" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        assert digest(destination.read_bytes()) == protocol["source_sha256"][str(path)]
        protocol["source_snapshots"][str(path)] = str(Path("sources") / relative)
    (args.output_dir / "protocol.json").write_text(
        json.dumps(clean(protocol), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    captures = []
    factory = common._make_rounder

    def capturing_factory(mode, seed):
        rounder = factory(mode, seed)
        original_call = rounder.sum_round

        def capturing_call(tensors, weights, eps):
            tensors, weights = list(tensors), list(weights)
            state = rounder.generator.get_state().clone()
            try:
                return original_call(tensors, weights, eps)
            except Exception as exc:
                # The original implementation does not mutate its input cores.
                # Cloning on failure prevents later solver work from altering them.
                if not captures:
                    captures.append(dict(tensors=[x.copy() for x in tensors],
                                         weights=[float(a) for a in weights], eps=float(eps),
                                         rng_state=state, factory_seed=int(seed),
                                         original_exception=repr(exc),
                                         rounder_options=dict(initial_block=rounder.initial_block,
                                                              increment=rounder.increment,
                                                              validation_samples=rounder.validation_samples,
                                                              max_rank=rounder.max_rank,
                                                              safety_factor=rounder.safety_factor)))
                raise

        rounder.sum_round = capturing_call
        return rounder

    with threadpool_limits(limits=1):
        problem = setup_problem(8, 4, 103, "neumann")
        outer = make_bounded_sketch("otts_r8", problem["shape"], 480, 211,
                                    max_workspace_bytes=256 * 1024**2)
        auxiliary = make_bounded_sketch("otts_r8", problem["shape"], 480, 7000214,
                                        max_workspace_bytes=256 * 1024**2)
        common._make_rounder = capturing_factory
        try:
            result = stability_solver.solve(problem, outer, seed=20261022, method="rescue",
                                             auxiliary_sketch=auxiliary, **config)
        finally:
            common._make_rounder = factory
        report = dict(original_solver_summary=result["summary"],
                      original_events=result["events"], captured_failures=len(captures))
        if captures:
            captured = captures[0]
            report["captured_call"] = dict(
                factory_seed=captured["factory_seed"], eps=captured["eps"],
                weights=captured["weights"], original_exception=captured["original_exception"],
                input_ranks=[x.ranks for x in captured["tensors"]],
                input_core_hashes=[[tensor_digest(g) for g in x.cores] for x in captured["tensors"]],
                rng_sha256=tensor_digest(captured["rng_state"]),
                rounder_options=captured["rounder_options"])
            torch.save(dict(cores=[[g for g in x.cores] for x in captured["tensors"]],
                            weights=captured["weights"], eps=captured["eps"],
                            rng_state=captured["rng_state"], factory_seed=captured["factory_seed"],
                            rounder_options=captured["rounder_options"]),
                       args.output_dir / "captured_call.pt")
            report["captured_artifact_sha256"] = digest((args.output_dir / "captured_call.pt").read_bytes())
            original_replay, original_answer = replay(captured, experimental=False)
            modified_replay, modified_answer = replay(captured, experimental=True)
            reference = np.zeros(math.prod(problem["shape"]), dtype=np.longdouble)
            for value, coefficient in zip(captured["tensors"], captured["weights"]):
                reference += np.longdouble(coefficient) * dense(value)
            reference_norm = vector_norm(reference)
            report["dense_reference_norm"] = float(reference_norm)
            report["dense_reference_note"] = (
                "Independent full weighted sum of captured TT inputs, evaluated in the recorded "
                "floating-point precision; no TT truncation or random sketch in this reference.")
            for item, answer in ((original_replay, original_answer), (modified_replay, modified_answer)):
                if answer is not None:
                    error = vector_norm(dense(answer) - reference)
                    item["dense_absolute_error"] = float(error)
                    item["dense_relative_error"] = float(error / reference_norm) if reference_norm > 0 else None
            report["original_replay"] = original_replay
            report["oversampled_replay"] = modified_replay
            report["original_exception_exactly_reproduced"] = (
                original_replay.get("error") == captured["original_exception"])
            report["same_replay_starting_rng"] = (
                original_replay["starting_rng_sha256"] == modified_replay["starting_rng_sha256"])
            report["historical_failure_reproduced"] = (
                result["summary"]["iterations"] == 64
                and result["summary"]["iteration_error_phase"] == "basis_generation"
                and "core 2: rank=8" in captured["original_exception"])
        else:
            report["historical_failure_reproduced"] = False
            report["note"] = "No failure captured; no local repair conclusion can be drawn."

    (args.output_dir / "result.json").write_text(
        json.dumps(clean(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(clean({key: report.get(key) for key in (
        "historical_failure_reproduced", "original_exception_exactly_reproduced",
        "same_replay_starting_rng", "original_replay", "oversampled_replay")}),
        ensure_ascii=False, indent=2, allow_nan=False))
    print("Saved", args.output_dir / "result.json")


if __name__ == "__main__":
    main()
