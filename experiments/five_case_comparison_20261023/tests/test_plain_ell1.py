"""Check the requested no-controls ablation against an independent dense oracle."""
import unittest
from unittest.mock import patch

from .. import solvers
from ..backend import core, torch, np, la, make_sketch
from .test_solvers import diagonal_problem, explicit_vector, settings


class PlainEll1Tests(unittest.TestCase):
    def test_both_rounders_match_dense_ell1_and_never_call_controls(self):
        problem, A, b = diagonal_problem()
        config = settings(max_iterations=4, cycle_length=1,
                          white_threshold=1., restart_threshold=1.,
                          rescue_after_restarts=0, reuse_operator_power=True,
                          tolerance=1e-30)
        sketch = make_sketch((len(b),), 24, 79 + 101, 2)
        S = np.column_stack([
            sketch.apply(core.TTN([torch.tensor(np.eye(len(b))[:, i])
                                   .reshape(1, len(b), 1)])).numpy()
            for i in range(len(b))])
        g = A @ b
        basis = [g / la.norm(g)]
        for _ in range(3):
            u = A @ basis[-1]
            w = u - basis[-1] * np.dot(basis[-1], u)
            basis.append(w / la.norm(w))
        V = np.column_stack(basis)
        oracle = V @ la.lstsq(S @ A @ A @ V, S @ g)[0]
        original_sketch = solvers.make_sketch
        for method, kind in (("ell1_standard", "deterministic"),
                             ("ell1_adaptive", "adaptive")):
            with self.subTest(method=method), \
                    patch.object(solvers, "IncrementalSketchQR", side_effect=AssertionError("monitor called")), \
                    patch.object(solvers, "mpo_power", side_effect=AssertionError("power cache built")), \
                    patch.object(solvers, "make_sketch", wraps=original_sketch) as draw:
                result = solvers.solve(problem, method, config)
            summary = result["summary"]
            self.assertIsNone(summary["error"])
            self.assertEqual(summary["iterations"], 4)
            self.assertEqual(summary["completed_restarts"], 0)
            self.assertEqual(summary["whitening_activations"], 0)
            self.assertEqual(summary["power_cache_core_bytes"], 0)
            self.assertEqual(summary["power_cache_probe_seconds"], 0)
            self.assertIsNone(summary["auxiliary_qr"])
            self.assertEqual(summary["events"], [])
            self.assertEqual(summary["rounding_kind"], kind)
            self.assertEqual(draw.call_count, 1)  # S only; no auxiliary Theta.
            self.assertTrue(all(row["orthogonalization"] == "ell_1"
                                and row["basis_condition"] is None
                                and row["cycle"] == 0 for row in result["history"]))
            np.testing.assert_allclose(explicit_vector(result["solution"]), oracle,
                                       rtol=1e-10, atol=2e-11)


if __name__ == "__main__":
    unittest.main()
