import copy
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.five_case_comparison_20261023 import run
from experiments.five_case_comparison_20261023.run import (
    PACKAGE, check_resume_settings, check_resume_sources,
)


class ResumeTests(unittest.TestCase):
    def test_completed_records_are_reused_without_solver_or_overwrite(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            args = ["--case", "neumann", "--smoke", "--max-iterations", "2", "--out", folder]
            with patch.object(run, "plot_case", return_value={}):
                run.main(args)
                paths = [Path(folder) / "neumann" / (method + ".json") for method in run.METHODS]
                before = {path: path.read_bytes() for path in paths}
                with patch.object(run, "solve", side_effect=AssertionError("Completed solver reran")):
                    run.main(args + ["--resume"])
            self.assertTrue(all(path.read_bytes() == value for path, value in before.items()))
            self.assertEqual(len(list(Path(folder).glob("environment_resume_*.json"))), 1)

    def test_only_diagnostic_settings_may_change(self):
        previous = {"problem_parameters": {"n": 12, "d": 6},
                    "solver_config": {"tolerance": 1e-8, "diagnostic_backend": "tt"}}
        check_resume_settings(previous, {"n": 12, "d": 6},
                              {"tolerance": 1e-8, "diagnostic_backend": "auto"})
        with self.assertRaises(ValueError):
            check_resume_settings(previous, {"n": 12, "d": 6}, {"tolerance": 1e-6})
        with self.assertRaises(ValueError):
            check_resume_settings(previous, {"n": 4, "d": 6}, {"tolerance": 1e-8})

    def test_solver_source_must_match_even_when_metrics_change(self):
        previous = {"torch": "same", "numpy": "same", "source_sha256": {
            str(PACKAGE / "solvers.py"): "solver-original",
            str(PACKAGE / "metrics.py"): "metrics-original"}}
        current = copy.deepcopy(previous)
        current["source_sha256"][str(PACKAGE / "metrics.py")] = "new-diagnostics"
        check_resume_sources(previous, current)
        current["source_sha256"][str(PACKAGE / "solvers.py")] = "different-solver"
        with self.assertRaises(ValueError):
            check_resume_sources(previous, current)


if __name__ == "__main__":
    unittest.main()
