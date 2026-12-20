"""Small independent dense checks; production AMEn never expands tensors."""
import hashlib
import time
from pathlib import Path

import numpy as np
import pytest

from experiments.five_case_comparison_20261023.backend import core, torch
from experiments.five_case_comparison_20261023.cases import build_case
from experiments.neumann_external_comparison_20261024.common import make_neumann_spd
from experiments.neumann_external_comparison_20261024 import amen_adapter


def test_neumann_constraint_is_spd_and_matches_pseudoinverse():
    problem = build_case("neumann", dict(n=3, d=3))
    operator, rhs, meta = make_neumann_spd(problem)
    # Dense expansion is confined to this 27 by 27 test oracle.
    G = amen_adapter.torchtt.TT(list(operator)).full().reshape(27, 27)
    A = amen_adapter.torchtt.TT(list(problem["operator_cores"])).full().reshape(27, 27)
    b = problem["b"].dense().reshape(-1)
    f = rhs.dense().reshape(-1)
    q = problem["constant"].dense().reshape(-1)
    assert torch.linalg.eigvalsh(G).min() > 0.
    assert torch.allclose(G, A + torch.outer(q, q), atol=1e-14, rtol=1e-14)
    expected = torch.linalg.pinv(A, rtol=1e-12) @ b
    assert torch.linalg.vector_norm(torch.linalg.solve(G, f) - expected) < 1e-12
    assert abs(float(q @ expected)) < 1e-12
    assert not meta["reference_used"]


def test_amen_small_solution_and_sweep_candidates():
    problem = build_case("neumann", dict(n=3, d=3))
    reference = problem.pop("reference")  # The solver cannot access this oracle.
    rows = []
    candidates = []
    def observer(candidate, row):
        candidates.append(candidate.dense().clone())
        rows.append(dict(row))
    result = amen_adapter.solve(problem, dict(max_sweeps=12, max_tt_rank=1000), observer)
    summary = result["summary"]
    assert summary["status"] == "converged_local_residual"
    assert summary["native_local_residual"] < 1e-8
    assert summary["iterations"] == len(rows) - 1
    assert [r["sweep"] for r in rows] == list(range(len(rows)))
    assert all(b["algorithm_seconds"] >= a["algorithm_seconds"] for a, b in zip(rows, rows[1:]))
    final = result["solution"].dense()
    assert torch.linalg.vector_norm(final - reference.dense()) < 1e-7
    assert torch.linalg.vector_norm(final - candidates[-1]) < 1e-13
    assert summary["final_max_rank"] <= 1000
    assert "all-ones" in summary["initial_guess"]


def test_instrumented_solver_matches_unmodified_official_solver():
    problem = build_case("neumann", dict(n=3, d=3))
    operator, rhs, _ = make_neumann_spd(problem)
    A = amen_adapter.torchtt.TT(list(operator))
    b = amen_adapter.torchtt.TT(list(rhs.cores))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261023)
        original = amen_adapter.torchtt.solvers.amen_solve(
            A, b, nswp=12, eps=1e-8, rmax=1000, use_cpp=False)
    ours = amen_adapter.solve(problem, dict(max_sweeps=12, max_tt_rank=1000))
    assert torch.linalg.vector_norm(original.full() - ours["solution"].dense()) < 1e-12


def test_amen_hard_rank_cap_covers_residual_enrichment():
    problem = build_case("neumann", dict(n=3, d=3))
    result = amen_adapter.solve(problem, dict(max_sweeps=3, max_tt_rank=2))
    assert result["summary"]["failure"] is None
    assert result["summary"]["final_max_rank"] <= 2
    assert all(row["max_rank"] <= 2 for row in result["history"])


@pytest.mark.parametrize("config, status", [
    (dict(max_seconds=1e-12), "time_limit"),
    (dict(local_workspace_bytes=1024), "workspace_limit"),
])
def test_resource_stop_returns_last_completed_candidate(config, status):
    problem = build_case("neumann", dict(n=3, d=3))
    result = amen_adapter.solve(problem, config)
    assert result["summary"]["status"] == status
    assert result["summary"]["iterations"] == 0
    assert result["solution"] is not None
    assert torch.isfinite(result["solution"].dense()).all()


def test_official_source_and_instrumented_hashes():
    manifest = amen_adapter.source_metadata()
    base = Path(amen_adapter.__file__).parent / "vendor/amen"
    for name, digest in manifest["files_sha256"].items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == digest
    assert hashlib.sha256((base / "instrumented_solvers.py").read_bytes()).hexdigest() == manifest["instrumented_sha256"]
    assert manifest["license"] == "MIT"
