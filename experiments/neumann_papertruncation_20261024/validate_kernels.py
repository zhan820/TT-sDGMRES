"""Local n=4/128 algebra checks; no global dense tensors or timing benchmark."""
from __future__ import annotations

import json

try:
    from .shared import core, torch, amen_source
    from .problem import build_problem, spd_system
    from .neumann_kernels import structured_action, structured_amen
except ImportError:
    from shared import core, torch, amen_source
    from problem import build_problem, spd_system
    from neumann_kernels import structured_action, structured_amen


def relative(a, b):
    return float(torch.linalg.vector_norm(a-b)/max(float(torch.linalg.vector_norm(b)), 1e-300))


def main():
    original = (amen_source.local_product, amen_source.phi_left_a, amen_source.phi_right_a)
    generator = torch.Generator().manual_seed(32097)

    def rand(shape):
        return torch.randn(shape, generator=generator, dtype=torch.float64)

    records = []
    for n in (4, 128):
        problem = build_problem(n, d=3)
        operator, _, _ = spd_system(problem)
        vector = core.TTN([rand((1, n, 3)), rand((3, n, 2)), rand((2, n, 1))])
        generic, structured = problem["action"](vector), structured_action(problem, vector)
        action_error = max(relative(a, b) for a, b in zip(structured.cores, generic.cores))
        errors = dict(local_product=0., phi_left_a=0., phi_right_a=0.)
        with structured_amen(problem, operator):
            for a in operator:
                # Unequal X/Y bond sizes and rank-four residual environments.
                for l, r, L, R in ((2, 3, 4, 5), (4, 2, 4, 3)):
                    left, right = rand((l, a.shape[0], r)), rand((L, a.shape[3], R))
                    x, y = rand((l, n, L)), rand((r, n, R))
                    errors["local_product"] = max(errors["local_product"], relative(
                        amen_source.local_product(left, a, right, y), original[0](left, a, right, y)))
                    errors["phi_left_a"] = max(errors["phi_left_a"], relative(
                        amen_source.phi_left_a(left, x, a, y), original[1](left, x, a, y)))
                    errors["phi_right_a"] = max(errors["phi_right_a"], relative(
                        amen_source.phi_right_a(right, x, a, y), original[2](right, x, a, y)))
                    # Cloned/unrecognized cores must use the generic fallback.
                    cloned = a.clone()
                    assert relative(amen_source.local_product(left, cloned, right, y),
                                    original[0](left, cloned, right, y)) == 0.
        assert (amen_source.local_product, amen_source.phi_left_a, amen_source.phi_right_a) == original
        assert action_error < 3e-13, action_error
        assert max(errors.values()) < 3e-13, errors
        records.append(dict(n=n, d=3, action_core_relative_error=action_error, **errors))

    try:
        with structured_amen(problem, operator):
            raise RuntimeError("intentional restoration test")
    except RuntimeError as error:
        assert str(error) == "intentional restoration test"
    assert (amen_source.local_product, amen_source.phi_left_a, amen_source.phi_right_a) == original
    report = dict(passed=True, local_algebra_checks=records,
                  restored_after_exception=True, unknown_core_fallback=True,
                  physical_structure="I; adjacent differences; physical mean",
                  global_dense_objects=False)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
