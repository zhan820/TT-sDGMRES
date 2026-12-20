"""Independent dense validation and sequential kernel microbenchmark."""
from __future__ import annotations
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path
from exact_power_sketch import ExactKroneckerPower, common, layered_apply, ROOT
for folder in ("pure_rr_convergence_20261019", "sketch_scaling_20261018"):
    sys.path.insert(0, str(ROOT / "experiments" / folder))
from problems import setup_problem
from bounded_sketches import make_bounded_sketch
from threadpoolctl import threadpool_limits
torch = common.torch

CASES = [("N8x4", 8, "neumann"), ("J2_10x4", 10, "jordan_neumann"),
         ("J3_8x4", 8, "jordan3_neumann")]


def random_vector(shape, seed=43, rank=8):
    generator = torch.Generator().manual_seed(seed)
    ranks = [1]+[rank]*(len(shape)-1)+[1]
    x = common.core.TTN([torch.randn(ranks[i], n, ranks[i+1], generator=generator,
                                    dtype=torch.float64) for i, n in enumerate(shape)])
    return x.scaled(1/common.core.ttn_norm(x))


def dense(x):
    value = x.cores[0][0]
    for h in x.cores[1:]:
        value = torch.tensordot(value, h, dims=([-1], [0]))
    return value[..., 0]


def dense_sketch(sketch):
    blocks = []
    for b in range(sketch.blocks):
        value = sketch.cores[0][b]
        for h in sketch.cores[1:]:
            value = torch.tensordot(value, h[b], dims=([-1], [0]))
        blocks.append(value[..., 0].reshape(value.shape[0], -1))
    return torch.cat(blocks, dim=0)*sketch.scale


def independent_local(shape, family):
    spatial_d = len(shape)-(family != "neumann")
    n = shape[-1]
    lap = torch.diag(torch.tensor([1.]+[2.]*(n-2)+[1.], dtype=torch.float64))
    lap -= torch.diag(torch.ones(n-1, dtype=torch.float64), 1)
    lap -= torch.diag(torch.ones(n-1, dtype=torch.float64), -1)
    local = [lap/(4*spatial_d)]*spatial_d
    if family != "neumann":
        local.insert(0, torch.diag(torch.full((shape[0]-1,), .2, dtype=torch.float64), 1))
    return local


def relative(a, b):
    return float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b))


def validate():
    records = []
    for _, _, family in CASES:
        p = setup_problem(4, 4, 103, family)
        x = random_vector(p["shape"])
        sketch = make_bounded_sketch("otts_r8", p["shape"], 64, 107)
        exponent = p["index"]+1
        prepared = ExactKroneckerPower(p["operator_cores"], exponent)
        value = dense(x)
        local = independent_local(p["shape"], family)
        for _ in range(exponent):
            value = sum(torch.tensordot(m, value, dims=([1], [i])).movedim(0, i)
                        for i, m in enumerate(local))
        expected = dense_sketch(sketch) @ value.reshape(-1)
        old = layered_apply(sketch, p["operator_cores"], x, exponent)
        new = prepared(sketch, p["operator_cores"], x, exponent)
        errors = dict(family=family, old_oracle=relative(old, expected),
                      new_oracle=relative(new, expected), new_old=relative(new, old))
        assert max(errors[k] for k in ("old_oracle", "new_oracle", "new_old")) < 5e-12, errors
        bad = [h.clone() for h in p["operator_cores"]]
        bad[0][0, 0, 0, 1] += .01
        try:
            ExactKroneckerPower(bad, exponent)
        except ValueError:
            pass
        else:
            raise AssertionError("Noncanonical operator was incorrectly accepted")
        clone = [h.clone() for h in p["operator_cores"]]
        stale = ExactKroneckerPower(clone, exponent)
        clone[0][0, 0, 0, 0] += .01
        try:
            stale(sketch, clone, x, exponent)
        except ValueError:
            pass
        else:
            raise AssertionError("Mutated prepared operator was incorrectly accepted")
        records.append(errors)
    return records


def benchmark(repeats):
    results = []
    for name, n, family in CASES:
        p = setup_problem(n, 4, 103, family)
        x = random_vector(p["shape"])
        started = time.perf_counter()
        sketch = make_bounded_sketch("otts_r8", p["shape"], 480, 107,
                                     max_workspace_bytes=256*1024**2)
        sketch_setup = time.perf_counter()-started
        exponent = p["index"]+1
        started = time.perf_counter()
        prepared = ExactKroneckerPower(p["operator_cores"], exponent)
        setup = time.perf_counter()-started
        values, memory, timings = {}, {}, {"layered": [], "exact_power": []}
        functions = {"layered": layered_apply, "exact_power": prepared}
        for method, function in functions.items():
            values[method] = function(sketch, p["operator_cores"], x, exponent)
            memory[method] = sketch.metadata["fused_last_max_temp_prediction_bytes"]
        error = relative(values["exact_power"], values["layered"])
        assert error < 5e-12, (name, error)
        rng = random.Random(901)
        for _ in range(repeats):
            order = list(functions); rng.shuffle(order)
            for method in order:
                started = time.perf_counter()
                functions[method](sketch, p["operator_cores"], x, exponent)
                timings[method].append(time.perf_counter()-started)
        medians = {k: statistics.median(v) for k, v in timings.items()}
        results.append(dict(case=name, shape=p["shape"], input_tt_ranks=x.ranks,
                            relative_difference=error,
                            sketch_setup_seconds=sketch_setup, power_setup_seconds=setup,
                            seconds=timings, median_seconds=medians,
                            kernel_speed_ratio=medians["layered"]/medians["exact_power"],
                            workspace_prediction_bytes=memory,
                            sketch_core_bytes=sum(h.numel()*8 for h in sketch.cores),
                            input_core_bytes=sum(h.numel()*8 for h in x.cores),
                            original_operator_bytes=sum(h.numel()*8 for h in p["operator_cores"]),
                            **prepared.metadata))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT/"output/experiments/preventive_stability_20261021/exact_power_microbenchmark.json")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        data = dict(validation=validate(), benchmark=[] if args.validate_only else benchmark(args.repeats),
                    configuration=dict(repeats=args.repeats, input_seed=43, input_rank=8,
                                       sketch_seed=107, sketch_rows=480, sketch="otts_r8",
                                       validation_rows=64, workspace_budget_bytes=256*1024**2),
                    timing="Single CPU thread; one warm-up each; paired shuffled order; preparation separate",
                    memory="Explicit tensor workspace estimate only; excludes BLAS packing and persistent input/sketch",
                    specialization="Canonical rank-two Kronecker sums only; no truncation; not a general MPO speed guarantee")
    sources = [Path(__file__), Path(__file__).with_name("exact_power_sketch.py"),
               ROOT/"experiments/ttstack_paper_sync_20261018/fused_sketch.py"]
    data["source_hashes"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False, indent=2))
