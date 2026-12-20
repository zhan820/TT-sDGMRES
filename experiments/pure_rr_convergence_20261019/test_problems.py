"""Small dense checks of the index-3 core-only problem constructor."""
import unittest

from problems import setup_problem, np, torch, core


def dense_mpo_action(cores, x):
    result = []
    for h, g in zip(cores, x.cores):
        result.append(torch.einsum("aijb,cjd->acibd", h, g).reshape(
            h.shape[0]*g.shape[0], h.shape[1], h.shape[3]*g.shape[2]))
    return core.TTN(result).dense().reshape(-1)


class ProblemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_existing_families_are_forwarded(self):
        for family, index, shape in (("neumann", 1, (3, 3, 3)),
                                     ("jordan_neumann", 2, (2, 3, 3))):
            problem = setup_problem(3, 3, 71, family)
            self.assertEqual(problem["shape"], shape)
            self.assertEqual(problem["index"], index)

    def test_jordan3_operator_and_mpo(self):
        p = setup_problem(3, 3, 73, "jordan3_neumann")
        self.assertEqual(p["shape"], (3, 3, 3))
        self.assertEqual(p["metadata"]["N"], 27)
        self.assertEqual(p["index"], 3)
        self.assertFalse(p["metadata"]["dense_global_objects"])
        lap = np.diag([1.0, 2.0, 1.0]) + np.diag([-1.0, -1.0], 1) + np.diag([-1.0, -1.0], -1)
        spatial = (np.kron(lap, np.eye(3)) + np.kron(np.eye(3), lap)) / 8.0
        jordan = np.diag([1.0, 1.0], 1)
        matrix = np.kron(np.eye(3), spatial) + 0.2*np.kron(jordan, np.eye(9))
        for x in (p["reference"], p["b"], p["constant"]):
            expected = matrix @ x.dense().numpy().reshape(-1)
            np.testing.assert_allclose(p["action"](x).dense().numpy().reshape(-1),
                                       expected, atol=2e-15, rtol=2e-13)
            np.testing.assert_allclose(dense_mpo_action(p["operator_cores"], x).numpy(),
                                       expected, atol=2e-15, rtol=2e-13)

    def test_index_and_drazin_reference(self):
        p = setup_problem(3, 3, 79, "jordan3_neumann")
        action = p["action"]
        q = p["constant"]
        a2q = action(action(q))
        a3q = action(a2q)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(a2q.dense())), 0.04, places=13)
        self.assertLess(float(torch.linalg.vector_norm(a3q.dense())), 2e-15)
        for qi in p["null_basis"]:
            self.assertLess(abs(core.ttn_inner(qi, p["reference"])), 2e-14)
        lhs, rhs = p["reference"], p["b"]
        for _ in range(4):
            lhs = action(lhs)
        for _ in range(3):
            rhs = action(rhs)
        torch.testing.assert_close(lhs.dense(), rhs.dense(), atol=3e-15, rtol=3e-13)
        self.assertAlmostEqual(core.ttn_norm(p["reference"]), 1.0, places=13)


if __name__ == "__main__":
    unittest.main()
