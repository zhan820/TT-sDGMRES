"""Small algebra checks for the empirical distortion diagnostic."""
from __future__ import annotations

import numpy as np
import importlib
import json

from experiments.overflow_queue_distortion_20261028.run import distortion_from_gram


def test_distortion_uses_exact_gram_and_reports_dropped_direction():
    gram = np.array([[2.0, 0.0], [0.0, 3.0]])
    image = np.diag(np.sqrt([2.0, 3.0]))
    assert distortion_from_gram(gram, image)["epsilon"] < 1e-13
    assert abs(distortion_from_gram(gram, 2 * image)["epsilon"] - 3) < 1e-13
    dependent = distortion_from_gram(np.array([[1.0, 1.0],
                                               [1.0, 1.0 + 1e-12]]),
                                     np.array([[1.0, 1.0], [0.0, 1e-6]]))
    assert dependent["effective_dimension"] == 1
    assert dependent["discarded_directions"] == 1


def test_sparse_fused_chain_matches_unrounded_two_mpo_actions():
    from experiments.neumann_papertruncation_20261024.shared import core, torch
    from experiments.overflow_queue_sketch_20261028.problem import build_problem
    from experiments.adaptive_ttstack_20261027.nested_sketch import (
        GaussianKR, NestedOrthogonalTTStack)
    from experiments.adaptive_ttstack_20261027.solver import fused_operator_chain

    torch.set_num_threads(1)
    problem = build_problem(n=3, d=3, seed=2026, reference_terms=1)
    g = problem["action"](problem["b"])
    v = core.round_tt(g, 1e-12, 4)
    v = core.scale_right(v, 1 / core.norm_tt(v))
    z = problem["action"](problem["action"](v))
    for sketch in (GaussianKR(v.shape, 16, 0),
                   NestedOrthogonalTTStack(v.shape, 16, 0, block_rank=4)):
        direct = sketch.apply(z)
        fused = fused_operator_chain(sketch, problem["operator_cores"], v, 2)
        assert torch.allclose(fused, direct, atol=1e-10, rtol=1e-10)


def test_guarded_basis_stop_keeps_completed_distortion(tmp_path, monkeypatch):
    module = importlib.import_module(
        "experiments.overflow_queue_distortion_20261028.run")
    original = module._checked_action
    calls = [0]

    def stop_second_basis_image(problem, x, cfg, phase):
        if phase == "exact_A2_basis":
            calls[0] += 1
            if calls[0] == 2:
                raise MemoryError("injected second-column guard")
        return original(problem, x, cfg, phase)

    monkeypatch.setattr(module, "_checked_action", stop_second_basis_image)
    config = dict(n=3, d=3, max_k=2, checkpoints=[1, 2],
                  row_sizes=[16], ranks=[4], seeds=[0], methods=["kr", "otts_R4"],
                  rank_cap=4, round_eps=1e-12, reference_terms=1,
                  problem_seed=2026, reserve_mib=64, workspace_mib=512,
                  sketch_workspace_mib=64, gram_cutoff=1e-10,
                  output=str(tmp_path / "forced_stop"))
    output = module.run(config)
    provenance = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["status"] == "guarded_resource_stop"
    assert provenance["completed_k"] == 1
    assert provenance["total_random_sketches"] == 2
    assert len((output / "distortion.csv").read_text(encoding="utf-8-sig").splitlines()) == 3
    assert not list(output.glob("shared_basis_*"))
    assert not list(output.glob("exact_images_*"))


def test_guarded_projection_stop_keeps_first_sketch(tmp_path, monkeypatch):
    module = importlib.import_module(
        "experiments.overflow_queue_distortion_20261028.run")
    original = module._guard
    sketch_setups = [0]

    def stop_second_sketch(phase, predicted, reserve_mib, workspace_mib):
        if phase == "sketch_setup":
            sketch_setups[0] += 1
            if sketch_setups[0] == 2:
                raise MemoryError("injected second-sketch guard")
        return original(phase, predicted, reserve_mib, workspace_mib)

    monkeypatch.setattr(module, "_guard", stop_second_sketch)
    config = dict(n=3, d=3, max_k=2, checkpoints=[1, 2],
                  row_sizes=[16], ranks=[4], seeds=[0], methods=["kr", "otts_R4"],
                  rank_cap=4, round_eps=1e-12, reference_terms=1,
                  problem_seed=2026, reserve_mib=64, workspace_mib=512,
                  sketch_workspace_mib=64, gram_cutoff=1e-10,
                  output=str(tmp_path / "projection_stop"))
    output = module.run(config)
    provenance = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    attempts = json.loads((output / "sketch_status.json").read_text(encoding="utf-8"))
    assert provenance["status"] == "guarded_resource_stop"
    assert provenance["completed_k"] == 2
    assert provenance["total_random_sketches"] == 1
    assert [x["status"] for x in attempts] == ["complete", "guarded_resource_stop"]
    assert len((output / "distortion.csv").read_text(encoding="utf-8-sig").splitlines()) == 3
