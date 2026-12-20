"""One window-one Arnoldi extension with a numerically verified rank-35 MPO."""
import argparse
import json
import os
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/src_neumann_20261117"))
from problem import core, setup_problem, tt_to_dense
from src_round import SRCRounder
import numpy as np
import torch
from threadpoolctl import threadpool_limits

EPS = 1e-8
PROBLEM_SEED = 102
VECTOR_SEED = 35001
SRC_SEED = 35100
PAIRS = 7


def expectation(v, operator):
    """Contract <v,Av> directly with the supplied MPO, without forming Av."""
    env = v.cores[0].new_ones((1, 1, 1))
    for g, h in zip(v.cores, operator):
        partial = torch.einsum("apc,cjd->apjd", env, g)
        acted = torch.einsum("apjd,pijq->aiqd", partial, h)
        env = torch.einsum("aib,aiqd->bqd", g, acted)
    return float(env.item())


def prepare():
    p = setup_problem(10, 4, 34, PROBLEM_SEED)
    audit = p["metadata"]["rank_audit"]
    assert audit["numerical_operator_ranks"] == [35, 35, 35]
    ranks = (1, 4, 4, 4, 1)
    generator = torch.Generator().manual_seed(VECTOR_SEED)
    cores = [torch.randn(a, 10, b, generator=generator, dtype=torch.float64)
             for a, b in zip(ranks[:-1], ranks[1:])]
    # Orthogonality to the first local constant puts v in range(A).
    cores[0] -= cores[0].mean(dim=1, keepdim=True)
    v, norm = core.ttn_round_with_norm(core.TTN(cores), 1e-14)
    v = v.scaled(1 / norm)
    assert v.ranks == ranks[1:-1]
    u = p["action"](v)
    vd = tt_to_dense(v)
    ud = p["dense_action"](vd)
    h = float(vd @ ud)
    w = ud - h * vd
    beta = float(np.linalg.norm(w))
    validation = dict(
        dense_h=h, dense_beta=beta,
        abs_h_error_ready_u=abs(core.ttn_inner(v, u) - h),
        abs_h_error_mpo=abs(expectation(v, p["operator_cores"]) - h),
        rel_matvec_error=float(np.linalg.norm(ud - tt_to_dense(u)) / np.linalg.norm(ud)),
        norm_v=float(np.linalg.norm(vd)), abs_null_component=float(abs(tt_to_dense(p["constant"]) @ vd)),
    )
    assert max(validation[k] for k in ("abs_h_error_ready_u", "abs_h_error_mpo", "rel_matvec_error",
                                        "abs_null_component")) < 1e-12
    assert abs(validation["norm_v"] - 1) < 1e-12 and beta > 0
    return p, v, u, vd, w, beta, validation


def step(boundary, method, p, v, u, sampler):
    start = perf_counter()
    if boundary == "from_operator" and method == "svd":
        u = p["action"](v)
    after_matvec = perf_counter()
    if boundary == "from_operator" and method == "src":
        h = expectation(v, p["operator_cores"])
        first = (p["operator_cores"], v, 1.)
    else:
        h = core.ttn_inner(v, u)
        first = (None, u, 1.)
    after_h = perf_counter()
    if method == "svd":
        raw = core.ttn_add_scaled(u, v, -h)
        compressed, beta = core.ttn_round_with_norm(raw, EPS)
    else:
        compressed = sampler.sum_products([first, (None, v, -h)], EPS)
        beta = float(torch.linalg.vector_norm(compressed.cores[0]))
    after_compress = perf_counter()
    out = compressed.scaled(1 / beta)
    end = perf_counter()
    times = dict(total_ms=1000*(end-start), materialize_ms=1000*(after_matvec-start),
                 coefficient_ms=1000*(after_h-after_matvec),
                 compression_and_norm_ms=1000*(after_compress-after_h),
                 normalize_ms=1000*(end-after_compress))
    return out, dict(h=h, beta=beta, ranks=out.ranks, **times)


def benchmark(boundary, p, v, u, vd, w, beta):
    pairs = []
    for k in range(-1, PAIRS):
        sampler = SRCRounder(core, SRC_SEED+k)
        order = ("svd", "src") if k % 2 == 0 else ("src", "svd")
        outputs, records = {}, {}
        for method in order:
            # The operator-start arms cannot read the prebuilt Av.
            same_u = u if boundary == "ready_u" else None
            outputs[method], records[method] = step(boundary, method, p, v, same_u, sampler)
        if k < 0:
            continue
        dense = {name: tt_to_dense(out) for name, out in outputs.items()}
        for name, out in dense.items():
            item = records[name]
            item.update(relative_w_error=float(np.linalg.norm(item["beta"] * out - w) / beta),
                        unit_vector_error=float(np.linalg.norm(out - w / beta)),
                        abs_orthogonality=float(abs(vd @ out)),
                        abs_unit_norm_error=float(abs(np.linalg.norm(out) - 1)))
        pairs.append(dict(pair=k+1, order=order, src_seed=SRC_SEED+k, records=records,
                          src_validation_attempts=sampler.last_info["validation_attempts_by_site"],
                          distance_between_outputs=float(np.linalg.norm(dense["svd"]-dense["src"]))))
    summary = {}
    for name in ("svd", "src"):
        rows = [pair["records"][name] for pair in pairs]
        values = [r["total_ms"] for r in rows]
        summary[name] = dict(median_ms=median(values), min_ms=min(values), max_ms=max(values),
                             max_relative_w_error=max(r["relative_w_error"] for r in rows),
                             max_abs_orthogonality=max(r["abs_orthogonality"] for r in rows))
    ratio = summary["src"]["median_ms"] / summary["svd"]["median_ms"]
    return dict(pairs=pairs, summary=summary, ratio_median_src_over_svd=ratio)


@torch.no_grad()
def main(check_only):
    p, v, u, vd, w, beta, check = prepare()
    metadata = p["metadata"]
    if check_only:
        print(json.dumps(dict(ranks=metadata["rank_audit"]["numerical_operator_ranks"],
                              last_relative_sigma=metadata["rank_audit"]["relative_smallest_singular_values"],
                              validation=check)))
        return
    report = dict(
        family=metadata["family"], n=10, d=4, terms=34, index=1, operator=metadata["operator"],
        positive_spectrum_bounds=metadata["positive_operator_spectrum_bounds"],
        rank_audit=metadata["rank_audit"], problem_seed=PROBLEM_SEED, vector_seed=VECTOR_SEED,
        v_ranks=v.ranks, unrounded_u_stored_ranks=u.ranks,
        unrounded_sum_stored_ranks=[a+b for a,b in zip(u.ranks, v.ranks)],
        vector="unit Gaussian-core TT with first mode projected off the constant; in range(A)",
        validation=check, reference="independent 10^4-vector local Kronecker mode products",
        eps=EPS, torch_version=torch.__version__, python_version=platform.python_version(),
        cpu=platform.processor(), dtype=str(v.dtype), intraop_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(), warmups_per_arm=1,
        protocol="sequential alternating pairs, same v, exact coefficient; one normalized next vector; setup, RNG initialization and independent checks excluded",
        ready_u_definition="both receive same unrounded u and v; timed exact h=<v,u>, rounding u-hv, norm and scaling",
        from_operator_definition="both start with A,v and compute h inside timer; SVD materializes u, SRC contracts <v,Av> with MPO then compresses (A,v,1)+(I,v,-h) without constructing u",
        src_settings=dict(initial_block=8, increment=8, validation_samples=16, max_rank=160, safety_factor=.5),
    )
    for boundary in ("ready_u", "from_operator"):
        record = benchmark(boundary, p, v, u, vd, w, beta)
        report[boundary] = record
        print(boundary, json.dumps(record["summary"]), record["ratio_median_src_over_svd"], flush=True)
    dest = ROOT / "output/experiments/src_high_mpo_20261118/rank35_window_one.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        main(args.check_only)
