"""Equal-row kernel measurements, separate from solver end-to-end timing."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.neumann_papertruncation_20261024.shared import core, torch, np
from experiments.neumann_papertruncation_20261024.problem import build_problem
from experiments.adaptive_ttstack_20261027.nested_sketch import GaussianKR, NestedOrthogonalTTStack
from experiments.adaptive_ttstack_20261027.solver import fused_operator_chain
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError("Kernel records are never overwritten")
    rows = 400
    records = []
    with threadpool_limits(limits=1):
        problem = build_problem(12, d=6)
        for rank in (8, 32, 64):
            for seed in (0, 1, 2):
                gen = torch.Generator().manual_seed(10000+seed)
                x = core.gaussian_tt((12,)*6, (1,)+ (rank,)*5+(1,), gen)
                x = core.round_tt(x, 1e-14, rank)
                x = core.scale_right(x, 1/core.norm_tt(x))
                methods = [("KR", 1), ("OTTS_R4", 4), ("OTTS_R8", 8), ("OTTS_R16", 16)]
                methods = methods[seed:]+methods[:seed]
                for label, block_rank in methods:
                    at = time.perf_counter()
                    sketch = GaussianKR(x.shape, rows, seed) if block_rank == 1 else NestedOrthogonalTTStack(x.shape, rows, seed, block_rank)
                    setup = time.perf_counter()-at
                    for kernel in ("Sx", "SA2x"):
                        samples = []
                        for j in range(args.repeats+2):
                            at = time.perf_counter()
                            y = sketch.apply(x) if kernel == "Sx" else fused_operator_chain(sketch, problem["operator_cores"], x, 2)
                            duration = time.perf_counter()-at
                            if j >= 2:
                                samples.append(duration)
                        records.append(dict(input_rank=rank, actual_ranks=x.ranks, seed=seed,
                            method=label, rows=rows, R=block_rank, P=rows//block_rank,
                            kernel=kernel, seconds=samples, median_seconds=float(np.median(samples)),
                            setup_seconds=setup, result_norm=float(torch.linalg.vector_norm(y))))
    result = dict(protocol="Equal 400 rows; same input TT per rank/seed; CPU float64; one thread; two warmups; raw repeated timings; separate from solve timings",
                  n=12, d=6, global_objects_formed=False, records=records)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for rank in (8, 32, 64):
        print("rank", rank, {m: float(np.median([r["median_seconds"] for r in records if r["input_rank"] == rank and r["kernel"] == "SA2x" and r["method"] == m]))
             for m in ("KR", "OTTS_R4", "OTTS_R8", "OTTS_R16")}, flush=True)


if __name__ == "__main__":
    main()
