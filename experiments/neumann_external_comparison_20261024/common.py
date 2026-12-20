"""Exact core-only Neumann range constraint; never uses the reference solution."""
from __future__ import annotations

from experiments.five_case_comparison_20261023.backend import (
    core, torch, sum_tt, canonicalize, tt_norm,
)


def add_mpo(a, b):
    """Exact block TT sum of two square operators; no full matrix assembly."""
    if len(a) != len(b):
        raise ValueError("MPO orders disagree")
    if len(a) == 1:
        return (a[0] + b[0],)
    result = []
    for k, (u, v) in enumerate(zip(a, b)):
        if u.shape[1:3] != v.shape[1:3]:
            raise ValueError("MPO physical modes disagree")
        if k == 0:
            result.append(torch.cat((u, v), dim=3))
        elif k == len(a) - 1:
            result.append(torch.cat((u, v), dim=0))
        else:
            left, right = u.shape[0] + v.shape[0], u.shape[3] + v.shape[3]
            h = u.new_zeros((left, u.shape[1], u.shape[2], right))
            h[:u.shape[0], :, :, :u.shape[3]] = u
            h[u.shape[0]:, :, :, u.shape[3]:] = v
            result.append(h)
    return tuple(result)


def make_neumann_spd(problem):
    """Return (G, f, metadata), G=A+q q^T, f=b-q(q^T b).

    For the symmetric Neumann Laplacian and normalized constant q, G is
    positive definite and its unique solution is A^D b. This is a constraint
    reformulation, not an approximation to A or a reference-assisted solve.
    Its construction must run inside each external solver's timer.
    """
    if problem["index"] != 1 or not problem.get("metadata", {}).get("symmetric", False):
        raise ValueError("This range constraint is specific to the symmetric Neumann case")
    q = problem["constant"]
    if any(g.shape[0] != 1 or g.shape[2] != 1 for g in q.cores):
        raise ValueError("The Neumann constant vector must be rank one")
    q_norm = float(tt_norm(q))
    if abs(q_norm - 1.) > 1e-12:
        raise ValueError("Expected a normalized Neumann null vector")
    projector = tuple(torch.outer(g[0, :, 0], g[0, :, 0]).reshape(1, g.shape[1], g.shape[1], 1)
                      for g in q.cores)
    null_coefficient = float(core.ttn_inner(q, problem["b"]))
    rhs = canonicalize(sum_tt([problem["b"], q], [1., -null_coefficient]))
    operator = add_mpo(tuple(problem["operator_cores"]), projector)
    metadata = dict(reformulation="G=A+q*q^T; f=b-q*(q^T*b)",
                    purpose="unique zero-mean Drazin solution for symmetric index-one Neumann operator",
                    null_coefficient=null_coefficient,
                    reference_used=False, explicit_global_matrix=False,
                    operator_ranks=[int(h.shape[3]) for h in operator[:-1]])
    return operator, rhs, metadata
