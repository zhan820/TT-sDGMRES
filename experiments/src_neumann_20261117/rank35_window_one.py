"""Compare two window-one orthogonalizations with the same precomputed Av."""
from __future__ import annotations

import json
import os
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/sketch_comparison_20261018"))
import problem_solver as common
import torch
from threadpoolctl import threadpool_limits

from src_round import SRCRounder

core = common.core
EPS = 1e-8
VECTOR_SEED = 35001
SRC_SEED = 35100
PAIRS = 5


def run_step(method, u, v, seed):
    # Implementation setup (including RNG seeding) is outside both timers.
    sampler = SRCRounder(core, seed) if method == "src" else None
    start = perf_counter()
    h = core.ttn_inner(v, u)
    after_h = perf_counter()
    if method == "src":
        w = sampler.sum_products([(None, u, 1.), (None, v, -h)], EPS)
        beta = float(torch.linalg.vector_norm(w.cores[0]))
    else:
        raw = core.ttn_axpy(u, v, -h, eps=None)
        w, beta = core.ttn_round_with_norm(raw, EPS)
    after_round = perf_counter()
    normalized = w.scaled(1. / beta)
    end = perf_counter()
    timings = dict(total_ms=1000 * (end - start), h_ms=1000 * (after_h - start),
                   compression_and_norm_ms=1000 * (after_round - after_h),
                   normalization_ms=1000 * (end - after_round))
    return normalized, dict(method=method, h=h, beta=beta, ranks=w.ranks, **timings)


def distance(a, b):
    return core.ttn_norm(core.ttn_axpy(a, b, -1., eps=None))


@torch.no_grad()
def benchmark():
    problem = common.setup_problem(12, 6, 102, "neumann")
    rank = (1, 12, 35, 35, 35, 12, 1)
    gen = torch.Generator().manual_seed(VECTOR_SEED)
    rv = core.TTN([torch.randn((a, 12, b), generator=gen, dtype=torch.float64)
                   for a, b in zip(rank[:-1], rank[1:])])
    rounded, norm = core.ttn_round_with_norm(rv, 1e-12)
    v = rounded.scaled(1. / norm)
    assert v.ranks == rank[1:-1]
    u = problem["action"](v)
    h = core.ttn_inner(v, u)
    w = core.ttn_axpy(u, v, -h, eps=None)
    beta = core.ttn_norm(w)
    reference = w.scaled(1. / beta)

    names = ("svd", "src")
    for method in names:
        run_step(method, u, v, SRC_SEED - 1)
    pairs = []
    for k in range(PAIRS):
        outputs, records = {}, {}
        order = names if k % 2 == 0 else names[::-1]
        for method in order:
            outputs[method], records[method] = run_step(method, u, v, SRC_SEED + k)
        for method in names:
            out = outputs[method]
            record = records[method]
            record["unit_output_distance_to_reference"] = distance(out, reference)
            record["relative_raw_error"] = distance(out.scaled(record["beta"]), w) / beta
            record["abs_orthogonality"] = abs(core.ttn_inner(v, out))
        pairs.append(dict(pair=k+1, order=order, src_seed=SRC_SEED+k, records=records,
                          unit_output_distance=distance(outputs["svd"], outputs["src"])))
    medians = {name: statistics.median(p["records"][name]["total_ms"] for p in pairs)
               for name in names}
    return dict(shape=v.shape, input_ranks=v.ranks, norm_v=core.ttn_norm(v),
                input_seed=VECTOR_SEED, operator=problem["metadata"]["operator"],
                operator_ranks=[g.shape[-1] for g in problem["operator_cores"][:-1]],
                u_unrounded_ranks=u.ranks, exact_sum_stored_ranks=w.ranks, h=h, beta=beta,
                eps=EPS, dtype=str(v.dtype), cpu=platform.processor(),
                torch_version=torch.__version__, python_version=platform.python_version(),
                torch_threads=torch.get_num_threads(), op_interop_threads=torch.get_num_interop_threads(),
                warmups_per_method=1, pairs=pairs, median_total_ms=medians,
                median_ratio_src_over_svd=medians["src"]/medians["svd"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        result = benchmark()
    output = ROOT / "output/experiments/src_neumann_20261117/rank35_window_one.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))
