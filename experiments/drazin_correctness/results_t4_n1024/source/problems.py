"""Known-Drazin-solution problems for the first correctness experiment.

The index is prescribed algebraically, not inferred by numerical rank tests.
For N=prod(dims), a=index and r=N-a, construct

    A = S diag(B, J_a(0)) S^{-1},
    x_reference = S [u; 0] / ||S [u; 0]||,
    b = A x_reference + alpha ||A x_reference|| z,
    z = S e_N / ||S e_N||.

B is a strictly diagonally dominant nonsymmetric tridiagonal matrix.  Hence it
is nonsingular.  J_a^a=0 and J_a^{a-1} != 0 establish ind(A)=a.  The perturbation
z is in ker(A^a), and for a>1 is generally not in ker(A).  Consequently A^D b
equals x_reference for every alpha.  The local factors of S have a prescribed
condition number, and their Kronecker product has condition number two.

Dense matrices here generate small reference problems and diagnostics only.
The TT algorithms must use the separately constructed MPO and TT cores.
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Sequence

import torch


def _orthogonal(n: int, generator: torch.Generator) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn(n, n, generator=generator, dtype=torch.float64))
    signs = torch.sign(torch.diagonal(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return q * signs.unsqueeze(0)


def apply_power(matrix: torch.Tensor, vector: torch.Tensor, exponent: int) -> torch.Tensor:
    """Apply a nonnegative integer power without forming the matrix power."""
    if exponent < 0:
        raise ValueError("exponent must be nonnegative")
    result = vector
    for _ in range(exponent):
        result = matrix @ result
    return result


@lru_cache(maxsize=32)
def _make_base(dims: tuple[int, ...], index: int, seed: int) -> dict:
    n_total = math.prod(dims)
    regular_size = n_total - index
    if not dims or any(n < 2 for n in dims):
        raise ValueError("dims must contain mode sizes at least two")
    if not 1 <= index < n_total:
        raise ValueError("index must satisfy 1 <= index < prod(dims)")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    similarity = torch.ones(1, 1, dtype=torch.float64)
    inverse = torch.ones(1, 1, dtype=torch.float64)
    # Nonorthogonal local factors keep the similarity well conditioned while
    # retaining a tensor-product representation.  Q_left and Q_right differ.
    for n in dims:
        q_left = _orthogonal(n, generator)
        q_right = _orthogonal(n, generator)
        scales = torch.exp(torch.linspace(
            -math.log(2.0) / (2 * len(dims)),
            math.log(2.0) / (2 * len(dims)), n, dtype=torch.float64,
        ))
        local = (q_left * scales.unsqueeze(0)) @ q_right.T
        local_inverse = (q_right * (1.0 / scales).unsqueeze(0)) @ q_left.T
        similarity = torch.kron(similarity, local)
        inverse = torch.kron(inverse, local_inverse)

    # Gershgorin disks lie in Re(z) >= 1 - 0.15 - 0.05 = 0.8.
    diagonal = torch.linspace(1.0, 4.0, regular_size, dtype=torch.float64)
    regular = torch.diag(diagonal)
    if regular_size > 1:
        regular += torch.diag(torch.full((regular_size - 1,), 0.15, dtype=torch.float64), 1)
        regular += torch.diag(torch.full((regular_size - 1,), -0.05, dtype=torch.float64), -1)
    jordan = torch.zeros(index, index, dtype=torch.float64)
    if index > 1:
        jordan += torch.diag(torch.ones(index - 1, dtype=torch.float64), 1)
    canonical = torch.block_diag(regular, jordan)
    matrix = similarity @ canonical @ inverse

    # A smooth, multi-frequency reference vector has many nonzero spectral
    # components and avoids a one-eigenvector, one-step correctness test.
    grid = torch.arange(1, regular_size + 1, dtype=torch.float64) / (regular_size + 1)
    coeff = (torch.sin(math.pi * grid)
             + 0.3 * torch.cos(7 * math.pi * grid)
             + 0.2 * torch.sin(13 * math.pi * grid))
    reference = similarity[:, :regular_size] @ coeff
    reference /= torch.linalg.vector_norm(reference)
    regular_rhs = matrix @ reference
    zero_unit = similarity[:, -1].clone()
    zero_unit /= torch.linalg.vector_norm(zero_unit)
    zero_projector = similarity[:, regular_size:] @ inverse[regular_size:, :]
    # Explicit reference Drazin inverse is used only by the oracle checks.
    inverse_regular = torch.linalg.solve(regular, torch.eye(regular_size, dtype=torch.float64))
    drazin_inverse = similarity[:, :regular_size] @ inverse_regular @ inverse[:regular_size, :]

    return {
        "A_dense": matrix,
        "x_reference": reference,
        "regular_rhs": regular_rhs,
        "zero_unit": zero_unit,
        "zero_projector": zero_projector,
        "drazin_inverse": drazin_inverse,
        "similarity": similarity,
        "similarity_inverse": inverse,
        "regular_block": regular,
        "jordan_block": jordan,
    }


def make_problem(
    dims: Sequence[int] = (4, 4, 4),
    index: int = 1,
    zero_amplitude: float = 0.0,
    seed: int = 1729,
    device: str | torch.device = "cpu",
) -> dict:
    """Return one reproducible FP64 problem and its known Drazin solution.

    A, x_reference and the unit generalized-null vector are unchanged when only
    zero_amplitude changes.  The added component has norm
    zero_amplitude * ||A x_reference||.  All returned tensors are independent
    copies; callers cannot modify the cached problem construction.
    """
    dims = tuple(int(n) for n in dims)
    index = int(index)
    zero_amplitude = float(zero_amplitude)
    if not math.isfinite(zero_amplitude) or zero_amplitude < 0:
        raise ValueError("zero_amplitude must be finite and nonnegative")
    base = _make_base(dims, index, int(seed))
    regular_norm = torch.linalg.vector_norm(base["regular_rhs"])
    zero_component = zero_amplitude * regular_norm * base["zero_unit"]
    result = {name: value.clone().to(device=device) for name, value in base.items()}
    result.update({
        "b_dense": (base["regular_rhs"] + zero_component).to(device=device),
        "zero_component": zero_component.to(device=device),
        "dims": dims,
        "index": index,
        "zero_amplitude": zero_amplitude,
        "seed": int(seed),
        "metadata": {
            "family": "bounded_similarity_regular_plus_nilpotent",
            "construction": "A=S diag(B,J_a(0)) S^{-1}; S is a Kronecker product",
            "dimension": math.prod(dims),
            "dims": list(dims),
            "index": index,
            "regular_block_size": math.prod(dims) - index,
            "zero_amplitude": zero_amplitude,
            "zero_amplitude_definition": "||b_null|| / ||A x_reference||",
            "zero_component_space": "ker(A^a)",
            "similarity_condition_number_exact": 2.0,
            "regular_spectrum_real_part_lower_bound": 0.8,
            "reference_norm": float(torch.linalg.vector_norm(base["x_reference"])),
            "regular_rhs_norm": float(regular_norm),
            "construction_seed": int(seed),
            "dtype": "float64",
            "index_certificate": "B nonsingular; J_a^a=0; J_a^(a-1) != 0",
        },
    })
    return result


def oracle_diagnostics(problem: dict) -> dict[str, float]:
    """Reference checks; no Krylov solver or floating-point rank decision."""
    matrix = problem["A_dense"]
    inverse = problem["drazin_inverse"]
    reference = problem["x_reference"]
    rhs = problem["b_dense"]
    index = problem["index"]
    z = problem["zero_unit"]
    projector = problem["zero_projector"]
    norm = torch.linalg.vector_norm
    frob = lambda value: torch.linalg.matrix_norm(value, ord="fro")
    transformed_rhs = apply_power(matrix, rhs, index)
    scale = norm(transformed_rhs).clamp_min(torch.finfo(torch.float64).tiny)
    return {
        "drazin_reference_relative_error": float(norm(inverse @ rhs - reference) / norm(reference)),
        "reference_transformed_relative_residual": float(norm(apply_power(matrix, rhs - matrix @ reference, index)) / scale),
        "reference_null_component_relative": float(norm(projector @ reference) / norm(reference)),
        "null_chain_terminal_norm": float(norm(apply_power(matrix, z, index))),
        "null_chain_penultimate_norm": float(norm(apply_power(matrix, z, index - 1))),
        "projector_idempotence_relative": float(frob(projector @ projector - projector) / frob(projector)),
        "drazin_commutator_relative": float(frob(matrix @ inverse - inverse @ matrix) / frob(matrix @ inverse)),
        "drazin_reflexivity_relative": float(frob(inverse @ matrix @ inverse - inverse) / frob(inverse)),
        "drazin_power_identity_relative": float(frob(apply_power(matrix, inverse, index + 1) - torch.linalg.matrix_power(matrix, index)) / frob(torch.linalg.matrix_power(matrix, index))),
        "zero_amplitude_observed": float(norm(problem["zero_component"]) / norm(problem["regular_rhs"])),
    }


if __name__ == "__main__":
    import json
    torch.set_num_threads(1)
    checks = []
    for dims in ((4, 4, 4), (4, 4, 4, 4)):
        for index in (1, 2, 3, 4):
            previous_matrix = None
            previous_reference = None
            for amplitude in (0.0, 0.1, 1.0, 10.0):
                problem = make_problem(dims, index, amplitude)
                diag = oracle_diagnostics(problem)
                for key in ("drazin_reference_relative_error", "reference_transformed_relative_residual",
                            "reference_null_component_relative", "projector_idempotence_relative",
                            "drazin_commutator_relative", "drazin_reflexivity_relative", "drazin_power_identity_relative"):
                    assert diag[key] < 2e-11, (dims, index, amplitude, key, diag[key])
                assert diag["null_chain_terminal_norm"] < 2e-11
                assert diag["null_chain_penultimate_norm"] > 0.1
                assert abs(diag["zero_amplitude_observed"] - amplitude) < 1e-12
                if previous_matrix is not None:
                    assert torch.equal(previous_matrix, problem["A_dense"])
                    assert torch.equal(previous_reference, problem["x_reference"])
                previous_matrix = problem["A_dense"]
                previous_reference = problem["x_reference"]
                checks.append({"N": math.prod(dims), "a": index, "alpha": amplitude, **diag})
    print(json.dumps({"status": "passed", "purpose": "small CPU construction/oracle check; not a formal GPU experiment",
                      "cases": len(checks), "max_reference_error": max(c["drazin_reference_relative_error"] for c in checks),
                      "max_reference_transformed_residual": max(c["reference_transformed_relative_residual"] for c in checks),
                      "max_null_chain_terminal_norm": max(c["null_chain_terminal_norm"] for c in checks)}, indent=2))
