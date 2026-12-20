"""Single-station SRC cache probe on a saved solution TT; no solver run.

The prefixes are independent 16-column KRP probes, generated before timing.
The same probe bank is reused for paired timing repetitions.  This isolates
the local contraction; prefix generation, QR/SVD, and solver work are absent.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/sketch_comparison_20261018"))
import problem_solver as common
import numpy as np
import torch
from threadpoolctl import threadpool_limits, threadpool_info

from src_round import SRCRounder, SRCFailure


def cache_local(rounder, terms, rights, j):
    """Cache H X S_right before accepting a local basis; no product TT core."""
    answer = []
    for (hs, gs, _), right in zip(terms, rights):
        if hs is None:
            z = torch.einsum("atr,rq->atq", gs[j], right[:, 0, :])
            value = z.unsqueeze(1)
            rounder._observe(z, value)
        else:
            z = torch.einsum("atr,rcq->atcq", gs[j], right)
            value = torch.einsum("bstc,atcq->absq", hs[j], z)
            rounder._observe(z, value)
        answer.append(value)
    return answer


def sample_cached(rounder, terms, prefixes, caches):
    """Use changing left probes with the fixed station-local cache."""
    total = None
    for (_, _, weight), c, local in zip(terms, prefixes, caches):
        value = torch.einsum("kba,absq->ksq", c, local)
        rounder._observe(value)
        if total is None:
            total = value * weight
        else:
            total.add_(value, alpha=weight)
    sample = total.permute(1, 2, 0).reshape(-1, total.shape[0])
    if not torch.isfinite(sample).all():
        raise SRCFailure("Nonfinite cached local sample.")
    rounder.stats["max_sample_entries"] = max(
        rounder.stats["max_sample_entries"], sample.numel())
    return sample


def discrepancy(a, b):
    delta = a - b
    return dict(relative_frobenius=float(torch.linalg.vector_norm(delta) /
                                        torch.linalg.vector_norm(a).clamp_min(1e-300)),
                max_absolute=float(delta.abs().max()))


def random_right_environment(rounder, terms, shape, station, output_rank, gen):
    """Contract original terms with common row-orthonormal suffix cores."""
    rights = [gs[0].new_ones((1, 1, 1)) for _, gs, _ in terms]
    rho = 1
    core_shapes, orthogonality_errors = [], []
    for j in range(len(shape) - 1, station, -1):
        left = min(output_rank, shape[j] * rho)
        q, _ = torch.linalg.qr(torch.randn((shape[j] * rho, left),
                                         dtype=torch.float64, generator=gen),
                               mode="reduced")
        eta = q.T.reshape(left, shape[j], rho)
        orthogonality_errors.append(float(torch.linalg.matrix_norm(
            q.T @ q - torch.eye(left, dtype=torch.float64))))
        rights = [rounder._right_step(hs, gs, right, eta, j)
                  for (hs, gs, _), right in zip(terms, rights)]
        core_shapes.append(dict(site_zero_based=j, shape=list(eta.shape)))
        rho = left
    return rights, core_shapes, orthogonality_errors


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    source = Path(args.solution).resolve()
    with np.load(source, allow_pickle=False) as saved:
        names = sorted(saved.files, key=lambda name: int(name.split("_")[-1]))
        x = common.core.TTN([torch.from_numpy(saved[name].copy()) for name in names])
    shape = tuple(int(g.shape[1]) for g in x.cores)
    if len(shape) != 6 or shape != (12,) * 6:
        raise ValueError("Expected the saved 12^6 Neumann solution TT.")
    if not 0 < args.station < len(shape) - 1:
        raise ValueError("Select an interior station.")
    # setup_problem creates only small TT/MPO data.  No action or solve is called.
    problem = common.setup_problem(12, 6, 102, "neumann")
    rounder = SRCRounder(common.core, args.seed)
    terms, _ = rounder._validate([(problem["operator_cores"], x, 1.),
                                   (None, x, -.3)])
    gen = torch.Generator().manual_seed(args.seed + 1)
    rights, suffix_shapes, ortho = random_right_environment(
        rounder, terms, shape, args.station, args.output_rank, gen)
    prefixes = []
    for _ in range(args.loops):
        factors = rounder._factors(shape[:args.station], args.width)
        prefixes.append(rounder._prefixes(terms, factors, args.width))
    caches = cache_local(rounder, terms, rights, args.station)
    checks = [discrepancy(rounder._sample(terms, c, rights, args.station),
                          sample_cached(rounder, terms, c, caches))
              for c in prefixes]
    max_rel = max(c["relative_frobenius"] for c in checks)
    if max_rel > 2e-12:
        raise AssertionError(f"Local samples disagree: {max_rel}")
    # Also check that the accepted-Q original-network update can reuse this Z.
    rows = shape[args.station] * rights[0].shape[2]
    new_rank = min(32, rows)
    q, _ = torch.linalg.qr(torch.randn((rows, new_rank), dtype=torch.float64,
                                     generator=gen), mode="reduced")
    eta = q.T.reshape(new_rank, shape[args.station], rights[0].shape[2])
    right_checks = []
    for (hs, gs, _), right, local in zip(terms, rights, caches):
        a = rounder._right_step(hs, gs, right, eta, args.station)
        b = torch.einsum("absq,psq->abp", local, eta)
        right_checks.append(discrepancy(a, b))
    if max(c["relative_frobenius"] for c in right_checks) > 2e-12:
        raise AssertionError("Cached accepted-Q right update disagrees.")

    def direct_batch():
        for c in prefixes:
            rounder._sample(terms, c, rights, args.station)

    def cached_batch():
        for c in prefixes:
            sample_cached(rounder, terms, c, caches)

    # Warm both local paths. Timings retain equivalent finite checks and stats.
    for c in prefixes[:4]:
        rounder._sample(terms, c, rights, args.station)
        sample_cached(rounder, terms, c, caches)
    timings = {"current_sample_seconds": [], "cached_sample_seconds": [],
               "cache_build_seconds": []}
    cache_loops = args.loops
    for repeat in range(args.repeats):
        functions = [("current_sample_seconds", direct_batch),
                     ("cached_sample_seconds", cached_batch)]
        if repeat % 2:
            functions.reverse()
        for name, fn in functions:
            start = time.perf_counter()
            fn()
            timings[name].append((time.perf_counter() - start) / args.loops)
        start = time.perf_counter()
        for _ in range(cache_loops):
            cache_local(rounder, terms, rights, args.station)
        timings["cache_build_seconds"].append(
            (time.perf_counter() - start) / cache_loops)
    medians = {name: statistics.median(values) for name, values in timings.items()}
    direct = medians["current_sample_seconds"]
    cached = medians["cached_sample_seconds"]
    build = medians["cache_build_seconds"]
    observations = []
    for attempts in (1, 2, 4, 7, 16):
        old_cost, new_cost = attempts * direct, build + attempts * cached
        observations.append(dict(local_sample_calls=attempts,
                                 current_seconds=old_cost,
                                 cached_including_one_build_seconds=new_cost,
                                 ratio_current_over_cached=old_cost / new_cost))
    record = dict(
        purpose="Single-station equivalence and contraction-only timing; no solver run",
        source_solution=str(source), source_solution_sha256=hashlib.sha256(
            source.read_bytes()).hexdigest(),
        input_role="saved final solution TT, NOT a Krylov basis vector of rank 144",
        input_core_shapes=[list(g.shape) for g in x.cores],
        input_internal_ranks=[int(g.shape[2]) for g in x.cores[:-1]],
        max_input_rank=max(int(g.shape[2]) for g in x.cores),
        terms=["1.0 * A * x (rank-2 Neumann MPO)", "-0.3 * x (identity)"],
        station_zero_based=args.station, station_one_based=args.station + 1,
        local_input_core_shape=list(x.cores[args.station].shape),
        local_mpo_core_shape=list(problem["operator_cores"][args.station].shape),
        right_environment_shapes=[list(s.shape) for s in rights],
        right_environment_policy="shared random row-orthonormal suffix, contracted with original networks",
        suffix_core_shapes=suffix_shapes,
        max_suffix_row_orthogonality_error=max(ortho),
        prefix_shapes=[list(c.shape) for c in prefixes[0]],
        local_cache_shapes=[list(c.shape) for c in caches],
        local_cache_storage_mib=sum(c.numel() * c.element_size() for c in caches) / 1024**2,
        dtype="torch.float64", device="CPU", threads=torch.get_num_threads(),
        threadpools=threadpool_info(), seed=args.seed,
        validation_width=args.width, independent_probe_blocks=args.loops,
        repeats=args.repeats, timing_order="alternating paired paths",
        timing_exclusions=["imports/setup", "left KRP generation/prefix contraction",
                           "suffix construction", "QR/SVD/adaptation", "complete solve"],
        current_path="SRCRounder._sample unchanged",
        cached_path="once Z_i=H_i X_i S_right; each fresh C_i contracts Z_i",
        equivalence=dict(max_relative_frobenius=max_rel,
                         max_absolute=max(c["max_absolute"] for c in checks),
                         accepted_Q_right_update=right_checks,
                         pass_tolerance=2e-12),
        seconds_per_local_call_or_cache_build=timings,
        median_seconds_per_local_call_or_cache_build=medians,
        cached_call_speedup_excluding_build=direct / cached,
        estimated_calls_to_amortize_cache=(build / (direct - cached)
                                          if direct > cached else None),
        local_reuse_cost_estimates=observations,
        limitations=["Solution TT ranks differ from the rank-144 Krylov basis",
                     "Two constructed terms, not the full five-term solver history",
                     "Random legal suffix, not the actual saved SRC compression state",
                     "No timing claim about prefix cost or end-to-end solver speedup"],
        modified_existing_source_files=False)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(output=str(output.resolve()), input_ranks=record["input_internal_ranks"],
                          equivalence=record["equivalence"], medians=medians,
                          speedup_excluding_cache_build=direct / cached,
                          cache_storage_mib=record["local_cache_storage_mib"]),
                     ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", default=str(ROOT / "output/experiments/src_neumann_20261117/paired_formal/baseline_r1/solution_cores.npz"))
    parser.add_argument("--out", default=str(ROOT / "output/experiments/src_neumann_20261117/profile_diagnosis/local_cache_probe.json"))
    parser.add_argument("--station", type=int, default=2)
    parser.add_argument("--output-rank", type=int, default=64)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--loops", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261117)
    opts = parser.parse_args()
    if min(opts.loops, opts.repeats, opts.width, opts.output_rank) < 1:
        parser.error("Widths, loops, ranks, and repetitions must be positive.")
    with threadpool_limits(limits=1):
        run(opts)
