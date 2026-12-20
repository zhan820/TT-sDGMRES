"""Run isolated, sequential, matched trials of three TT compression policies."""
from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BACKEND = (Path(__file__).resolve().parents[1] / 'pytorch_version')
sys.path.insert(0, str(BACKEND))
import runtime_setup


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--d", type=int, default=5)
    p.add_argument("--problem-seed", type=int, default=20260906)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--maxit", type=int, default=240)
    p.add_argument("--max-seconds", type=float, default=300)
    p.add_argument("--round-eps", type=float, default=3e-8)
    p.add_argument("--target", type=float, default=1e-7)
    p.add_argument("--projected-tol", type=float, default=3e-6)
    p.add_argument("--check-every", type=int, default=10)
    p.add_argument("--stta-rank", type=int, default=50)
    p.add_argument("--oversampling", type=int, default=20)
    p.add_argument("--rr-block", type=int, default=8)
    p.add_argument("--rr-validation", type=int, default=16)
    p.add_argument("--methods", nargs="+", default=["stta", "rr", "hybrid"], choices=["stta", "rr", "hybrid"])
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    p.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args()


def write_json(path, payload):
    with path.open("x", encoding="utf8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)


def run_one(args):
    import numpy as np
    import torch
    import tt_core as core
    from threadpoolctl import threadpool_limits, threadpool_info
    from run import load_experiments
    from solver import Config, solve

    method, seed = args.methods[0], args.seeds[0]
    label = f"{method}__seed{seed}"
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / (label + ".json")).exists():
        raise FileExistsError("Refusing to overwrite " + label)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        tick = time.perf_counter()
        engine = load_experiments(threads=args.threads)
        problem = engine.make_problem_nd(n_mode=args.n, d=args.d, seed=args.problem_seed,
                                        max_mode=args.n - 1, cp_rank=3, null_ratio=0.1)
        setup_seconds = time.perf_counter() - tick
        if not (args.output / "problem_vectors.pt").exists():
            torch.save({name: [c.detach().clone() for c in problem[name].cores]
                        for name in ("b", "xstar", "q0")}, args.output / "problem_vectors.pt")
        action = lambda x: core.ttn_apply_A(x, problem, round_eps=None)
        project = lambda x: core.ttn_zero_mean_projection(x, problem["q0"])[0]
        for _ in range(2):
            core.ttn_norm(core.ttn_round(action(problem["b"]), args.round_eps))
        source_files = list(HERE.glob("*.py")) + [BACKEND / "tt_core.py", BACKEND / "backend_cells.json",
                            ROOT / "reproduce_tt_sgmres" / "tt_sgmres_pytorch.py",
                            ROOT / "experiments" / "sgmres_fourway_20261015" / "source_stta.py"]
        env = dict(python=sys.version, executable=sys.executable, torch=torch.__version__,
                   numpy=np.__version__, platform=platform.platform(), threads=args.threads,
                   threadpools=threadpool_info(), pid=os.getpid(),
                   common_problem_setup_seconds_excluded=setup_seconds,
                   source_sha256={str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in source_files},
                   engine_hash=engine.ENGINE_SOURCE_SHA256)
        cfg = Config(method=method, maxit=args.maxit, sketch_rows=2 * args.maxit,
                     round_eps=args.round_eps, target_eta=args.target, projected_tol=args.projected_tol,
                     check_every=args.check_every, stta_rank=args.stta_rank, oversampling=args.oversampling,
                     rr_initial_block=args.rr_block, rr_increment=args.rr_block,
                     rr_validation_samples=args.rr_validation, seed=seed, max_seconds=args.max_seconds)
        print(f"START {label} N={args.n}^{args.d}={args.n**args.d}", flush=True)
        stamp = time.perf_counter()
        try:
            result = solve(core, action, problem["b"], cfg, project=project,
                           reference=problem["xstar"], operator_norm=1.0)
            result["summary"].update(problem=problem["metadata"], problem_seed=args.problem_seed,
                                     measurement_wall_seconds=time.perf_counter() - stamp)
            torch.save([c.detach().clone() for c in result["solution"].cores],
                       args.output / (label + "_solution.pt"))
            rows = result["history"]
            if rows:
                fields = list(dict.fromkeys(k for row in rows for k in row))
                with (args.output / (label + "_history.csv")).open("x", newline="", encoding="utf8") as f:
                    writer = csv.DictWriter(f, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
            payload = dict(summary=result["summary"], history=rows, environment=env)
        except Exception as exc:
            payload = dict(summary=dict(method=method, config=cfg.__dict__, target_met=False,
                           status="exception", error=repr(exc), problem=problem["metadata"],
                           total_seconds=time.perf_counter() - stamp),
                           history=[], environment=env, traceback=traceback.format_exc())
        write_json(args.output / (label + ".json"), payload)
        print(json.dumps(payload["summary"], ensure_ascii=False, allow_nan=False), flush=True)


def main():
    args = arguments()
    if args.single:
        run_one(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    cases = []
    for offset, seed in enumerate(args.seeds):
        order = args.methods[offset % len(args.methods):] + args.methods[:offset % len(args.methods)]
        cases.extend((method, seed) for method in order)
    write_json(args.output / "protocol.json", dict(
        problem="Normalized Neumann-Poisson, incompatible RHS, CP rank 3, null_ratio=0.1",
        n=args.n, d=args.d, unknowns=args.n ** args.d, problem_seed=args.problem_seed,
        methods={"stta": "STTA local sums + deterministic tolerance postround; STTA final reconstruction",
                 "rr": "Adaptive KRP randomized local sums and final TT sum; retain all TT basis",
                 "hybrid": "Same adaptive KRP local sums as RR; STTA history/final reconstruction"},
        shared="Exact rank-2 TT operator, no preconditioner, index 1, ell 1, x0 zero, common initial round",
        schedule=cases, args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        timing="Solver setup, iterative kernels, reconstruction, true certification included; common problem construction and independent dense validation excluded",
        success="Original eta_1 <= target and constant-mode leakage <= 1e-12; independent dense validation required",
        randomness="Matched external sketch seeds; STTA seed+100000; RR seed+200000; isolated child process per trial",
        interpretation="Only successful time-to-target runs are speed comparisons; three seeds are descriptive, not a significance claim"))
    # Prevent a system idle-sleep interruption only while these requested trials run.
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for method, seed in cases:
            command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--single",
                       "--output", str(args.output.resolve()), "--n", str(args.n), "--d", str(args.d),
                       "--problem-seed", str(args.problem_seed), "--threads", str(args.threads),
                       "--maxit", str(args.maxit), "--max-seconds", str(args.max_seconds),
                       "--round-eps", str(args.round_eps), "--target", str(args.target),
                       "--projected-tol", str(args.projected_tol), "--check-every", str(args.check_every),
                       "--stta-rank", str(args.stta_rank), "--oversampling", str(args.oversampling),
                       "--rr-block", str(args.rr_block), "--rr-validation", str(args.rr_validation),
                       "--methods", method, "--seeds", str(seed)]
            subprocess.run(command, check=True)
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
