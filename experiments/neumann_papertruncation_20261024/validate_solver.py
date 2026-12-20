"""Small independent checks; no large Neumann experiment is launched."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from unittest.mock import patch

try:
    from . import solver
    from .shared import core, STTA, torch, np
except ImportError:
    import solver
    from shared import core, STTA, torch, np


def dense(x):
    work = x.cores[0][0]
    for c in x.cores[1:]:
        work = torch.tensordot(work, c, dims=([-1], [0]))
    return work.reshape(-1).numpy()


def rank_one(a, b):
    return core.TTN([torch.as_tensor(a, dtype=torch.float64).reshape(1, -1, 1),
                     torch.as_tensor(b, dtype=torch.float64).reshape(1, -1, 1)])


def problem():
    # Independent diagonal index-one matrix, with a nonzero nullspace RHS.
    l0 = torch.diag(torch.tensor([0., .13, .49, 1.], dtype=torch.float64))
    l1 = torch.diag(torch.tensor([0., .21, .64, 1.31], dtype=torch.float64))
    eye = torch.eye(4, dtype=torch.float64)
    first = torch.stack((eye, l0), dim=2).unsqueeze(0)
    last = torch.stack((l1, eye), dim=0).unsqueeze(-1)
    mpo = (first, last)
    b = rank_one([1., .7, -.9, 1.3], [.4, 1.1, -.5, .8])

    def action(x):
        result = []
        for a, c in zip(mpo, x.cores):
            # This direct einsum is independent of the fused sketch kernel.
            out = torch.einsum("aijb,cjd->acibd", a, c)
            result.append(out.reshape(a.shape[0]*c.shape[0], a.shape[1], a.shape[3]*c.shape[2]))
        return core.TTN(result)
    matrix = np.kron(l0.numpy(), np.eye(4))+np.kron(np.eye(4), l1.numpy())
    return dict(b=b, operator_cores=mpo, action=action, index=1), matrix, dense(b)


def sketch_matrix(shape, cfg):
    s = solver.make_bounded_sketch("otts", shape, cfg["rows"], cfg["seed"],
        block_rank=cfg["block_rank"], max_workspace_bytes=cfg["workspace_mib"]*1024**2)
    columns = []
    for i in range(shape[0]):
        for j in range(shape[1]):
            e0, e1 = np.eye(shape[0])[i], np.eye(shape[1])[j]
            columns.append(s.apply(rank_one(e0, e1)).numpy())
    return np.column_stack(columns)


def oracle(matrix, rhs, sketch, count, wrong_squared_basis=False):
    g = matrix@rhs
    v = g/np.linalg.norm(g)
    vectors = []
    basis_operator = matrix@matrix if wrong_squared_basis else matrix
    for k in range(count):
        vectors.append(v)
        if k+1 < count:
            u = basis_operator@v
            w = u-v*np.dot(v, u)
            v = w/np.linalg.norm(w)
    basis = np.column_stack(vectors)
    coefficients = np.linalg.lstsq(sketch@matrix@matrix@basis, sketch@g, rcond=None)[0]
    return basis@coefficients


def main():
    p, matrix, rhs = problem()
    cfg = dict(maxit=3, rows=16, block_rank=4, stop_tol=1e-30,
        round_eps=1e-14, basis_cap=30, seed=47, max_seconds=120, workspace_mib=64,
        sketch_workspace_bytes=256*1024)
    sketch = sketch_matrix(p["b"].shape, cfg)
    results = {}
    with tempfile.TemporaryDirectory(prefix="validate_neumann_source_") as directory:
        root = Path(directory)
        # One TT inner product / local round per direction, plus initial/final round.
        with patch.object(solver.core, "inner_tt", wraps=core.inner_tt) as inners, \
             patch.object(solver.core, "round_tt", wraps=core.round_tt) as rounds:
            x, history, summary = solver.solve(p, cfg, root/"full")
        assert x is not None, summary
        assert summary["iterations"] == 3 and summary["status"] == "iteration_limit", summary
        assert summary["iteration_kind"] == "Krylov step"
        assert summary["sketch_workspace_bytes"] == cfg["sketch_workspace_bytes"]
        assert "metadata_write_error" not in summary, summary
        assert inners.call_count == 3, inners.call_count
        assert rounds.call_count == 5, rounds.call_count
        expected = oracle(matrix, rhs, sketch, 3)
        error = np.linalg.norm(dense(x)-expected)/np.linalg.norm(expected)
        assert error < 2e-10, error
        wrong = oracle(matrix, rhs, sketch, 3, wrong_squared_basis=True)
        distinction = np.linalg.norm(expected-wrong)/np.linalg.norm(expected)
        assert distinction > 1e-3, distinction
        assert not list((root/"full").glob("sample_*.pt"))
        assert (root/"full"/"weighted_sample.pt").exists()
        assert (root/"full"/"weights.pt").exists()
        results["dense_oracle_relative_error"] = error
        results["difference_from_wrong_A_squared_basis"] = distinction
        results["orthogonalization_inner_calls"] = inners.call_count
        results["round_calls_initial_plus_three_local_plus_final"] = rounds.call_count

        # Independently verify mathematical A^2 image without forming it in solver.
        s = solver.make_bounded_sketch("otts", p["b"].shape, cfg["rows"], cfg["seed"],
            block_rank=cfg["block_rank"], max_workspace_bytes=64*1024**2)
        image = solver.fused_sketch.apply_operator_chain(s, p["operator_cores"], p["b"], 2).numpy()
        image_error = np.linalg.norm(image-sketch@matrix@matrix@rhs)/np.linalg.norm(image)
        assert image_error < 1e-13, image_error
        results["fused_A_squared_image_error"] = image_error

        # The same samples/coefficients must produce exactly the same weighted
        # tensors in RAM and on disk, before the nonlinear pseudoinverse step.
        generator = torch.Generator().manual_seed(9)
        stta = STTA((4, 4), 5, generator)
        samples = [stta.contract(rank_one([1., .2, i+.4, -.7], [1., i-.1, .8, .4])) for i in range(3)]
        weights = torch.tensor([.3, -1.2, .7], dtype=torch.float64)
        disk = solver.DiskSamples(root/"stream", (4, 4), stta.y_ranks, stta.z_ranks)
        for sample in samples:
            disk.capture(sample)
        total = disk.weighted(weights)
        for group in ("psi", "omega"):
            for k, got in enumerate(getattr(total, group)):
                expected_tensor = float(weights[0])*getattr(samples[0], group)[k]
                for weight, sample in zip(weights[1:], samples[1:]):
                    expected_tensor = expected_tensor+float(weight)*getattr(sample, group)[k]
                assert torch.equal(got, expected_tensor)
        ram_x = core.stta_recover(samples, weights, stta.y_ranks, stta.z_ranks, (4, 4))
        disk_x = core.stta_recover([total], [1.], stta.y_ranks, stta.z_ranks, (4, 4))
        assert np.array_equal(dense(ram_x), dense(disk_x))
        results["disk_and_RAM_STTA_bitwise_equal"] = True

        # An error in the next direction preserves all previous complete LS
        # history and reconstructs the preceding candidate from its samples.
        calls = [0]
        def stop_after_two(phase, estimated):
            assert estimated >= 0
            if phase == "fused_S_A_squared_v":
                calls[0] += 1
                if calls[0] == 3:
                    raise MemoryError("injected bounded-resource stop")
        x2, h2, summary2 = solver.solve(p, cfg, root/"interrupted", guard=stop_after_two)
        assert summary2["status"] == "resource_limit", summary2
        assert len(h2) == 2 and summary2["returned_iteration"] == 2, summary2
        assert x2 is not None, summary2
        expected2 = oracle(matrix, rhs, sketch, 2)
        interrupt_error = np.linalg.norm(dense(x2)-expected2)/np.linalg.norm(expected2)
        assert interrupt_error < 2e-10, interrupt_error
        results["interruption_retains_two_LS_steps"] = True
        results["interruption_candidate_error"] = interrupt_error

        # Ownership: existing content is never adopted or removed.
        foreign = root/"foreign"
        foreign.mkdir()
        sentinel = foreign/"user_file.txt"
        sentinel.write_text("keep", encoding="utf-8")
        try:
            solver.DiskSamples(foreign, (4, 4), stta.y_ranks, stta.z_ranks)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Cache unexpectedly adopted user-owned directory")
        assert sentinel.read_text(encoding="utf-8") == "keep"
        results["foreign_cache_content_preserved"] = True
    print(json.dumps(dict(passed=True, checks=results), indent=2))
    return results


if __name__ == "__main__":
    main()
