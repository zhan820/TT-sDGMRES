"""Small dense-oracle tests for temporary and persistent STTA operations."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if not BACKEND.is_dir():
    BACKEND = (Path(__file__).resolve().parents[1] / 'pytorch_version')
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime_setup
import numpy as np
import torch
import tt_core as core
from stta_ops import STTAStore
from source_stta import STTASketch


def main():
    torch.set_num_threads(2)
    shape, rank, oversampling, seed = (3, 4, 3), 3, 5, 31
    rng = np.random.default_rng(83)
    arrays = [rng.standard_normal(shape) for _ in range(3)]
    tensors = [core.ttn_from_dense(x, eps=0.0) for x in arrays]
    weights = [1.0, -0.7, 0.2]
    expected = sum(c * x for c, x in zip(weights, arrays))
    store = STTAStore(shape, rank, oversampling, seed, core, "cpu")
    probes_before = [t.clone() for t in store.y + store.z]
    probe_bytes = store.storage_bytes
    indices = [store.capture(x) for x in tensors]
    assert indices == [0, 1, 2]
    assert store.storage_bytes == probe_bytes + sum(s.storage_bytes for s in store.samples)
    recovered = store.recover(weights)
    relative_error = float(np.linalg.norm(recovered.dense().numpy() - expected)
                           / np.linalg.norm(expected))
    assert relative_error < 1e-11, relative_error

    # Same probes, captures, arithmetic and singular-value cutoff as the source.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    source = STTASketch(shape, (1, 3, 3, 1), oversampling,
                        generator, torch.device("cpu"), core)
    for tensor in tensors:
        source.capture(tensor)
    source_result = source.recover(weights)
    assert all(torch.equal(a, b) for a, b in zip(recovered.cores, source_result.cores))

    # Reusing two saved bases samples only the new leading tensor.
    bytes_before, count_before = store.storage_bytes, len(store.samples)
    with patch.object(store, "sample", wraps=store.sample) as sample_spy:
        local = store.local_sum(tensors, weights, [None, 1, 2])
        assert sample_spy.call_count == 1
    assert all(torch.equal(a, b) for a, b in zip(local.cores, recovered.cores))
    assert store.storage_bytes == bytes_before and len(store.samples) == count_before
    assert all(torch.equal(a, b) for a, b in zip(probes_before, store.y + store.z))

    # Standalone local reconstruction works before any persistent capture.
    empty_store = STTAStore(shape, rank, oversampling, seed, core, "cpu")
    temporary_only = empty_store.local_sum(tensors, weights)
    assert len(empty_store.samples) == 0
    assert all(torch.equal(a, b) for a, b in zip(temporary_only.cores, recovered.cores))
    zero = store.local_sum([tensors[0], tensors[0]], [1.0, -1.0], [0, 0])
    assert float(torch.linalg.norm(zero.dense()).item()) == 0.0

    # The wrapper intentionally preserves the source's uniform internal ranks.
    untrimmed = STTAStore((2, 2, 2), 5, 2, 4, core, "cpu")
    assert untrimmed.y_ranks == (1, 5, 5, 1)
    print(json.dumps(dict(status="passed", tests=6,
                          dense_relative_error=relative_error,
                          source_cores_bitwise_equal=True,
                          saved_sample_count=len(store.samples),
                          persistent_bytes=store.storage_bytes), indent=2))


if __name__ == "__main__":
    main()
