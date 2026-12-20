"""Supplementary equal-work comparison: 20 basis extensions, 21 LS solves."""
from __future__ import annotations

import hashlib
import json
import random
import shutil
from pathlib import Path
import run_comparison as bench
from unittest.mock import patch


def main():
    out = bench.OUT
    bench.torch.set_num_threads(1)
    bench.torch.set_num_interop_threads(1)
    settings = dict(bench.SETTINGS, maxit=21, tol=1e-30)
    protocol = dict(purpose="separate per-step overhead from time-to-convergence",
                    settings=settings, cases=bench.CASES, seed_pairs=bench.PAIRS,
                    prefix_seconds="history[20].elapsed_seconds: 21 LS solves plus20 basis extensions, no final reconstruction",
                    formal_protocol_sha256=hashlib.sha256((out / "protocol.json").read_bytes()).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out / "fixed_work_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    shutil.copy2(__file__, out / "executed_sources" / Path(__file__).name)
    with bench.threadpool_limits(limits=1):
        p = bench.solver.setup_problem(4, 3, 102)
        for mode in ("ell1", "selective"):
            sketch = bench.make_bounded_sketch("otts_r8", p["shape"], 384, 107)
            with patch.object(bench.solver, "_next_basis", bench.Orthogonalizer(bench.solver, mode)):
                bench.solver.solve(p, sketch, maxit=4, tol=1e-30, round_eps=1e-11,
                                   window=1, seed=20261018, image_contraction="fused")
        path = out / "fixed_work.jsonl"
        done = {json.loads(line)["key"] for line in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
        jobs = [(case, seeds) for case in bench.CASES for seeds in bench.PAIRS]
        random.Random(2026101809).shuffle(jobs)
        for case, seeds in jobs:
            modes = ["ell1", "selective"]
            random.Random(case["seed"] + seeds[1]).shuffle(modes)
            for mode in modes:
                key = f"{case['name']}_{seeds[0]}_{seeds[1]}_{mode}"
                if key not in done:
                    bench.run_one(out, case, seeds, mode, "fixed_work", settings)


if __name__ == "__main__":
    main()
