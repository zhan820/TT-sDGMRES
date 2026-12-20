"""Small dense/batching checks and a bounded n=128 single-column timing."""
from __future__ import annotations

import json
import statistics
import time
import warnings

try:
    from . import sparse_fused
    from .shared import core, torch, np
except ImportError:
    import sparse_fused
    from shared import core, torch, np
from experiments.sketch_scaling_20261018.bounded_sketches import make_bounded_sketch
from experiments.ttstack_paper_sync_20261018 import fused_sketch as generic


def local_neumann(n, scale):
    a = np.diag([1.]+[2.]*(n-2)+[1.])
    a -= np.diag(np.ones(n-1), 1)+np.diag(np.ones(n-1), -1)
    return scale*a


def mpo_from_locals(locals_):
    result = []
    for k, local in enumerate(locals_):
        n = len(local)
        h = torch.zeros((2, n, n, 2), dtype=torch.float64)
        h[0, :, :, 0] = h[1, :, :, 1] = torch.eye(n, dtype=torch.float64)
        h[0, :, :, 1] = torch.as_tensor(local, dtype=torch.float64)
        if k == 0:
            h = h[:1]
        if k == len(locals_)-1:
            h = h[:, :, :, 1:]
        result.append(h.contiguous())
    return tuple(result)


def random_tt(shape, ranks, seed):
    generator = torch.Generator().manual_seed(seed)
    cs = [torch.randn((ranks[k], n, ranks[k+1]), dtype=torch.float64, generator=generator)
          for k, n in enumerate(shape)]
    x = core.TTN(cs)
    return core.scale_left(x, 1/core.norm_tt(x))


def dense_tt(x):
    result = x.cores[0][0]
    for g in x.cores[1:]:
        result = torch.tensordot(result, g, dims=([-1], [0]))
    return result.reshape(-1).numpy()


def dense_kronsum(locals_):
    total = np.zeros((int(np.prod([len(x) for x in locals_])),)*2)
    for k in range(len(locals_)):
        product = np.ones((1, 1))
        for j, local in enumerate(locals_):
            product = np.kron(product, local if k == j else np.eye(len(local)))
        total += product
    return total


def explicit_sketch(sketch, shape):
    columns = []
    for index in np.ndindex(*shape):
        x = core.TTN([torch.tensor(np.eye(n)[i], dtype=torch.float64).reshape(1, n, 1)
                      for n, i in zip(shape, index)])
        columns.append(sketch.apply(x).numpy())
    return np.column_stack(columns)


def relative(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), np.finfo(float).tiny))


def main():
    shape = (3, 4, 5)
    locals_ = [local_neumann(n, .1) for n in shape]
    A = mpo_from_locals(locals_)
    x = random_tt(shape, (1, 2, 3, 1), 39)
    large = make_bounded_sketch("otts", shape, 24, 40, block_rank=3,
                                max_workspace_bytes=64*1024**2)
    small = make_bounded_sketch("otts", shape, 24, 40, block_rank=3,
                                max_workspace_bytes=4096)
    matrix, vector = dense_kronsum(locals_), dense_tt(x)
    sketch_matrix = explicit_sketch(large, shape)
    checks = {}
    # Only suppress PyTorch's generic beta-status notice, not numerical errors.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state.*")
        for exponent in (1, 2):
            state = torch.get_rng_state().clone()
            sparse = sparse_fused.apply_operator_chain(large, A, x, exponent).numpy()
            assert torch.equal(state, torch.get_rng_state()), "Contraction consumed random numbers"
            standard = generic.apply_operator_chain(large, A, x, exponent).numpy()
            oracle = sketch_matrix@np.linalg.matrix_power(matrix, exponent)@vector
            batched = sparse_fused.apply_operator_chain(small, A, x, exponent).numpy()
            errors = dict(generic=relative(sparse, standard), dense=relative(sparse, oracle),
                          batching=relative(batched, sparse))
            assert max(errors.values()) < 5e-13, errors
            assert small.metadata["fused_last_batched"]
            assert small.metadata["fused_last_csr_conversions"] == len(shape)
            assert not small.metadata["fused_cross_iteration_cache"]
            checks[f"exponent_{exponent}"] = errors

        # A changed input MPO must be used immediately: no hidden cached CSR.
        changed = tuple(a.clone() for a in A)
        changed[0][0, 1, 1, 1] += .3
        sparse_changed = sparse_fused.apply_operator_chain(large, changed, x, 2).numpy()
        generic_changed = generic.apply_operator_chain(large, changed, x, 2).numpy()
        changed_error = relative(sparse_changed, generic_changed)
        assert changed_error < 5e-13, changed_error
        checks["changed_operator_error"] = changed_error

        # Single-column benchmark only: no solver loop or large-grid experiment.
        n, d, rank = 128, 5, 30
        large_A = mpo_from_locals([local_neumann(n, 1/(4*d)) for _ in range(d)])
        test_vector = random_tt((n,)*d, (1, *([rank]*(d-1)), 1), 61)
        sketch = make_bounded_sketch("otts", (n,)*d, 400, 62, block_rank=8,
                                    max_workspace_bytes=64*1024**2)
        timings = {"generic": [], "sparse": []}
        for _ in range(3):
            began = time.perf_counter()
            dense_image = generic.apply_operator_chain(sketch, large_A, test_vector, 2)
            timings["generic"].append(time.perf_counter()-began)
            began = time.perf_counter()
            sparse_image = sparse_fused.apply_operator_chain(sketch, large_A, test_vector, 2)
            timings["sparse"].append(time.perf_counter()-began)
        timing_error = relative(sparse_image.numpy(), dense_image.numpy())
        assert timing_error < 5e-13, timing_error
        medians = {key: statistics.median(value) for key, value in timings.items()}
        benchmark = dict(n=n, d=d, vector_rank=rank, rows=400, block_rank=8,
            exponent=2, calls_per_kernel=3, samples_seconds=timings,
            median_seconds=medians, generic_over_sparse=medians["generic"]/medians["sparse"],
            relative_image_error=timing_error,
            sparse_timing_includes="all local dense-to-CSR conversions, planning and contractions",
            sparse_nnz=sketch.metadata["fused_last_csr_nnz"],
            scope="single-column microbenchmark, not a solver speedup claim")
    output = dict(passed=True, checks=checks, benchmark=benchmark)
    print(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    main()
