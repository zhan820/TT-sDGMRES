"""Measure ordinary TT-DGMRES under the actual Neumann backward-error target.

The frozen full-MGS TT solver uses the Hessenberg-product small problem and
ordinary TT-round after each subtraction and each sequential final update.
This worker adds only external actual-solution checkpoints and their I/O.
Neither the solver nor the backward-error observer receives q or reference.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neumann_papertruncation_20261024.shared import core, torch, np
from experiments.neumann_papertruncation_20261024.problem import build_problem
from experiments.neumann_papertruncation_20261024.neumann_kernels import structured_action
from experiments.neumann_pair_accuracy_20261026.full_solver import solve
from experiments.neumann_backward_pair_20261026.metrics import evaluate_tt
from threadpoolctl import threadpool_limits
import psutil


CHECKPOINTS = [1,2,4,8,16,24,32,48,64,72,80,88,96,104,112,120,128,160,200]
METRIC_KEYS = ("spectral_backward_error", "transformed_relative_residual",
               "transformed_residual_norm", "solution_norm")
METHOD = "tt_dgmres"


def finite(value):
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [finite(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write(path, value):
    Path(path).write_text(json.dumps(finite(value), ensure_ascii=False,
        indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_digest(problem):
    """Match the archived input identity, outside solver/observer timing.

    q and the manufactured reference are hashed solely as input identity;
    neither is made available to direction construction or evaluation.
    """
    digest = hashlib.sha256()
    for name in ("b", "q", "reference"):
        for g in problem[name].cores:
            digest.update(g.numpy().tobytes())
    for g in problem["operator_cores"]:
        digest.update(g.numpy().tobytes())
    return digest.hexdigest()


class NoReference(dict):
    def __getitem__(self, key):
        if key in ("q", "reference"):
            raise AssertionError("Diagnostic-only input cannot enter solver or metrics")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in ("q", "reference"):
            raise AssertionError("Diagnostic-only input cannot enter solver or metrics")
        return super().get(key, default)


def tt_bytes(x):
    return sum(g.numel()*g.element_size() for g in x.cores)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--d", type=int, default=6)
    ap.add_argument("--maxit", type=int, default=200)
    ap.add_argument("--rank-cap", type=int, default=64)
    ap.add_argument("--round-eps", type=float, default=1e-12)
    ap.add_argument("--model-tol", type=float, default=1e-12)
    ap.add_argument("--target", type=float, default=1e-8)
    ap.add_argument("--max-seconds", type=float, default=600.)
    ap.add_argument("--workspace-mib", type=int, default=1536)
    ap.add_argument("--basis-mib", type=int, default=3072)
    ap.add_argument("--memory-reserve-mib", type=int, default=512)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    ap.add_argument("--expected-problem", type=Path,
                    help="Archived problem.json whose exact input identity must match")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.rank_cap < 1 or args.rank_cap > 1000:
        raise ValueError("Rank cap must be between 1 and the hard limit 1000")
    if args.maxit < 1 or not 0 < args.target < 1 or min(
            args.workspace_mib, args.basis_mib, args.memory_reserve_mib) < 1:
        raise ValueError("Require positive iteration, workspace, basis and reserve limits and target in (0,1)")
    args.out = args.out.resolve()
    if args.out.exists():
        raise FileExistsError("Use a fresh output directory and preserve archived runs")
    args.out.mkdir(parents=True)
    checkpoints_dir = args.out/(METHOD+"_checkpoints")
    checkpoints_dir.mkdir()
    dependencies = ["experiments/neumann_backward_three_20261026/run_tt.py",
        "experiments/neumann_pair_accuracy_20261026/full_solver.py",
        "experiments/neumann_backward_pair_20261026/metrics.py",
        "experiments/neumann_dense_pair_20261026/dense_problem.py"]
    dependencies += ["experiments/neumann_papertruncation_20261024/"+name
                     for name in ("shared.py", "problem.py", "neumann_kernels.py")]
    dependencies += ["experiments/paper_figure5_python_sourceport_20261024/"+name
                     for name in ("source_tt.py", "source_algorithms.py", "amen_source.py")]
    hashes = {relative: sha(ROOT/relative) for relative in dependencies}
    for relative in dependencies:
        dest = args.out/"source_snapshot"/relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, dest)

    with threadpool_limits(limits=1):
        at = time.perf_counter()
        p = build_problem(args.n, d=args.d)
        # Capture only operator information, even inside the action closure.
        operator_view = NoReference({key: p[key] for key in
            ("metadata", "index", "shape", "operator_cores")})
        p["action"] = lambda x: structured_action(operator_view, x)
        p["_abnorm"] = core.norm_tt(p["action"](p["b"]))
        assembly_seconds = time.perf_counter()-at
        digest = input_digest(p)
        expected = args.expected_problem
        if expected is None and (args.n, args.d) == (12, 6):
            expected = ROOT/"output/experiments/neumann_backward_pair_20261026/neumann_n12d6_02/problem.json"
        if expected is not None:
            expected_data = json.loads(expected.read_text(encoding="utf-8-sig"))
            if digest != expected_data["input_sha256"]:
                raise ValueError("Manufactured TT input differs from the archived paired comparison")
        solver_input = NoReference({key: value for key, value in p.items()
                                    if key not in ("q", "reference")})
        reserve = int(args.memory_reserve_mib*1024**2)
        available = int(psutil.virtual_memory().available)
        basis_budget = min(args.basis_mib*1024**2, max(0, available-reserve))
        if basis_budget < 2*tt_bytes(p["b"]):
            raise MemoryError("Too little available RAM for the initial ordinary TT basis")
        config = dict(maxit=args.maxit, rank_cap=args.rank_cap,
            basis_cap=args.rank_cap, round_eps=args.round_eps,
            update_round_eps=args.round_eps, stop_tol=args.model_tol,
            target=args.target, max_seconds=args.max_seconds,
            workspace_mib=args.workspace_mib, max_basis_bytes=basis_budget,
            requested_basis_bytes=args.basis_mib*1024**2,
            memory_reserve_bytes=reserve,
            checkpoints=sorted(set(args.checkpoints+[args.maxit])),
            native_monitor_gap=10, orthogonalization="full_MGS")
        timing = ("cumulative measured solve wall time includes all Arnoldi work, "
            "checkpoint sequential TT recovery, actual backward metrics, PT candidate saves, "
            "native and checkpoint logging; checkpoint timestamp follows evaluation/save and "
            "precedes its own JSON/console emission; final endpoint follows solver return; "
            "input assembly/Abnorm and post-solve archival serialization are reported/excluded")
        manifest = dict(label="Neumann ordinary TT-DGMRES backward-error measurement",
            n=args.n, d=args.d, N=args.n**args.d, methods=[METHOD],
            config=config, target=args.target, threads=1, dtype="float64",
            primary_metrics=["spectral_backward_error"], metric_keys=list(METRIC_KEYS),
            source_sha256=hashes, source_snapshot="source_snapshot",
            platform=platform.platform(), input_problem_sha256=digest,
            expected_problem=str(expected.resolve()) if expected is not None else None,
            input_matches_archived_pair=(True if expected is not None else None),
            representation_setup_seconds=assembly_seconds,
            available_bytes_after_representation_setup=available,
            basis_budget_policy="min(requested_basis_bytes, available_after_setup-reserve)",
            resource_policy="persistent basis budget and dynamic additional-workspace guard with OS reserve; failure retains the latest complete checkpoint",
            backward_error_definition="||A(b-Ax)||/(||A||_2^2 ||x||+||Ab||)",
            stopping="actual eta_D <= target; native Hessenberg-product tolerance only triggers evaluation",
            reference_use="manufactured RHS construction and archived input-identity hash only; no reference or q in solver, metrics or stopping",
            reference_used_for_benchmark_stopping=False,
            reference_used_for_directions=False,
            accuracy_interpretation="backward error for A^2 x=Ab; no forward-error or nullspace certification",
            timing=timing, representation="TT cores only; no full global vector or matrix",
            orthogonalization="one-pass full MGS; ordinary TT-round after each projection subtraction",
            small_problem="Hbar_(k+1) Hbar_k for index one; invariant breakdown uses H_j^2",
            iteration_axis="correction dimension k; Arnoldi j is recorded separately and normally equals k+1",
            final_recovery="sequential weighted TT basis sums with ordinary TT-round after each addition",
            ordinary_truncation=True, adaptive_truncation=False, STTA_used=False,
            sketching=False, preconditioner=None, restarts=0, whitening=False,
            operator_power_cache=False, global_matrix_formed=False,
            dense_global_vectors=False, comparison_scope="one continuous monitored solve")
        write(args.out/"manifest.json", manifest)
        write(args.out/"problem.json", dict(p["metadata"], input_sha256=digest,
            assembly_seconds=assembly_seconds,
            primary_metric=manifest["backward_error_definition"],
            benchmark_observer="actual backward-error-only metrics; no q/reference access"))
        rows = []
        observer_seconds = 0.
        last_candidate_id = None
        gc.collect()
        start = time.perf_counter()

        def guard(phase, amount):
            free = int(psutil.virtual_memory().available)
            allowed = min(args.workspace_mib*1024**2, max(0, free-reserve))
            if amount > allowed:
                raise MemoryError(f"{phase}: predicted additional {amount/1024**2:.1f} MiB exceeds available workspace {allowed/1024**2:.1f} MiB")

        def monitor(x, state):
            nonlocal observer_seconds, last_candidate_id
            at = time.perf_counter()
            # Exact A(b-Ax) doubles each internal operator bond twice;
            # reserve conservatively for residual cores and QR norm sweeps.
            guard("actual_backward_TT_monitor", 128*tt_bytes(x)+16*tt_bytes(p["b"]))
            metrics = evaluate_tt(x, solver_input)
            k = int(state.get("correction_dimension", state.get("iteration", 0)))
            accepted = math.isfinite(metrics["spectral_backward_error"]) and metrics["spectral_backward_error"] <= args.target
            saved = checkpoints_dir/f"k{k:05d}_{len(rows):03d}.pt"
            torch.save(x.cores, saved)
            row = finite(dict(state, **metrics, method=METHOD, k=k,
                iteration=k, target_met=accepted, backward_target_met=accepted,
                solution_path=str(saved), solution_rank=max(x.ranks),
                wall_seconds=time.perf_counter()-start))
            rows.append(row)
            write(args.out/"trajectory.json", rows)
            print(json.dumps(dict(event="checkpoint", method=METHOD, k=k,
                arnoldi_steps=state.get("arnoldi_steps"),
                eta=metrics["spectral_backward_error"], target_met=accepted,
                seconds=row["wall_seconds"])), flush=True)
            last_candidate_id = id(x)
            observer_seconds += time.perf_counter()-at
            return accepted

        def hook(row):
            with (args.out/(METHOD+"_native.jsonl")).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(finite(row), ensure_ascii=False)+"\n")
            if int(row.get("correction_dimension", 0)) % 10 == 0:
                print(json.dumps(finite(dict(event="native_progress", method=METHOD, **row))), flush=True)

        print(json.dumps(dict(event="start", method=METHOD, n=args.n,
            d=args.d, config=config, representation_setup_seconds=assembly_seconds)), flush=True)
        x, history, summary = solve(solver_input, config, hook=hook,
                                    guard=guard, monitor=monitor)
        if x is not None and last_candidate_id != id(x):
            monitor(x, dict(correction_dimension=summary.get("returned_correction_dimension", 0),
                arnoldi_steps=summary.get("returned_iteration", 0),
                phase="returned_final", final=True, native_status=summary["status"]))
        elapsed = time.perf_counter()-start
        if x is not None and rows:
            rows[-1].update(wall_seconds=elapsed, returned_final_endpoint=True)
            write(args.out/"trajectory.json", rows)
        metrics = {key: rows[-1][key] for key in METRIC_KEYS} if x is not None and rows else {}
        unchanged = input_digest(p) == digest
        summary.update(method=METHOD, n=args.n, d=args.d, N=args.n**args.d,
            algorithm_seconds=elapsed, elapsed_seconds=elapsed, metrics=metrics,
            target=args.target, target_met=bool(x is not None and rows and rows[-1]["target_met"]),
            observer_seconds=observer_seconds, returned_solution=x is not None,
            representation_setup_seconds=assembly_seconds, representation_setup=assembly_seconds,
            input_problem_sha256=digest, input_problem_unchanged=unchanged,
            input_matches_archived_pair=(True if expected is not None else None),
            config=config, timing=timing,
            reference_used_for_benchmark_stopping=False,
            reference_used_for_directions=False,
            external_monitor_reference_policy="q/reference unavailable; actual transformed backward error only",
            solution_path=rows[-1]["solution_path"] if x is not None and rows else None,
            first_target_checkpoint=next((r["k"] for r in rows if r["target_met"]), None),
            first_target_seconds=next((r["wall_seconds"] for r in rows if r["target_met"]), None))
        write(args.out/(METHOD+".json"), dict(summary=summary, history=history))
        write(args.out/"summary.json", [summary])
        sources_unchanged = all(sha(ROOT/rel) == expected_hash for rel, expected_hash in hashes.items())
        write(args.out/"completed.json", dict(completed=True, records=1,
            sources_unchanged=sources_unchanged, input_problem_unchanged=unchanged,
            target_met=summary["target_met"], trajectory_points=len(rows)))
        print(json.dumps(finite(dict(event="finished", **summary)), ensure_ascii=False), flush=True)
        if not unchanged or not sources_unchanged:
            raise RuntimeError("Input or frozen numerical source changed during the run")


if __name__ == "__main__":
    main()
