"""Record genuine transformed residuals without changing the archived solver.

Preparation/validation does not import torch or run a solver.  Execution is an
explicit T4-only diagnostic rerun of the twelve N=1024, amplitude=1, seed=0
configurations.  Formal results, sources, tolerances and timing are untouched.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import types


HERE = Path(__file__).resolve().parent
METHODS = ("dgmres", "tt_dgmres", "tt_sdgmres")
EXPECTED_NUMERICAL_HASHES = {
    "tt_ops.py": "93201ded63ec91b22b2f5345c2d4ce45c44776f2902b08e3cbead0ad721a3061",
    "solvers.py": "3bb32d09dff6983273ef82458f92e341c444923aa1ff9307b5fd1c93642abdf8",
    "problems.py": "b7b9339c21b74b7c044f865885db6c9beb1571e42bd910ea9cc475956a5eacf5",
}
COMPARISON_RTOL = 5e-10
COMPARISON_ATOL = 5e-14
SOLUTION_RELATIVE_DIFFERENCE_LIMIT = 5e-12
BEGIN = "# TRACE_DIAGNOSTICS_BEGIN:"
END = "# TRACE_DIAGNOSTICS_END:"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def run_key(case):
    return sha256(json.dumps(case, sort_keys=True, separators=(",", ":")).encode())[:16]


def _insert_after(source, anchor, added, tag, indent):
    if source.count(anchor) != 1:
        raise ValueError(f"Expected exactly one archived-source anchor: {tag}")
    marked = f"{indent}{BEGIN}{tag}\n{added}{indent}{END}{tag}\n"
    return source.replace(anchor, anchor + marked, 1)


def instrument_source(original):
    """Insert diagnostic-only blocks, then prove deleting them restores the AST."""
    source = _insert_after(original, "    model_history = []\n",
                           "    true_residual_history = []\n", "allocate_trace", "    ")
    anchor = "                        'true_relative_residual': 1.0, 'seconds': elapsed()})\n"
    source = _insert_after(source, anchor,
        "        true_residual_history.append({'cycle': 0, 'arnoldi_step': 0,\n"
        "            'correction_dim': 0, 'total_arnoldi_steps': 0,\n"
        "            'true_relative_residual': 1.0, 'record_kind': 'initial'})\n",
        "initial_point", "        ")
    anchor = "            model_stop = float(model_norm) <= model_target\n"
    source = _insert_after(source, anchor,
        "            if not (model_stop or k == m or broken):\n"
        "                diagnostic_candidate = base\n"
        "                for vector, coefficient in zip(basis[:k], y):\n"
        "                    if is_tt:\n"
        "                        diagnostic_candidate = tt.round_tt(\n"
        "                            tt.add(diagnostic_candidate, vector, coefficient), eps_x)\n"
        "                    else:\n"
        "                        diagnostic_candidate = diagnostic_candidate + coefficient * vector\n"
        "                diagnostic_g, diagnostic_dense = transformed(diagnostic_candidate)\n"
        "                true_residual_history.append({'cycle': cycle+1, 'arnoldi_step': j,\n"
        "                    'correction_dim': k, 'total_arnoldi_steps': total_steps,\n"
        "                    'true_relative_residual': float(torch.linalg.vector_norm(diagnostic_g))/denominator,\n"
        "                    'record_kind': 'diagnostic'})\n"
        "                del diagnostic_candidate, diagnostic_g, diagnostic_dense\n",
        "nonchecking_steps", "            ")
    anchor = "                actual = float(torch.linalg.vector_norm(g_candidate))\n"
    source = _insert_after(source, anchor,
        "                true_residual_history.append({'cycle': cycle+1, 'arnoldi_step': j,\n"
        "                    'correction_dim': k, 'total_arnoldi_steps': total_steps,\n"
        "                    'true_relative_residual': actual/denominator,\n"
        "                    'record_kind': 'solver_check'})\n",
        "original_checking_steps", "                ")
    anchor = "    return {'solution_dense': x_dense, 'solution_tt': x if is_tt else None,\n"
    source = _insert_after(source, anchor,
        "            'true_residual_history': true_residual_history,\n",
        "return_trace", "            ")
    stripped, inside, blocks = [], False, 0
    for line in source.splitlines(keepends=True):
        if line.lstrip().startswith(BEGIN):
            if inside:
                raise AssertionError("Nested instrumentation marker")
            inside, blocks = True, blocks+1
        elif line.lstrip().startswith(END):
            if not inside:
                raise AssertionError("Unmatched instrumentation marker")
            inside = False
        elif not inside:
            stripped.append(line)
    restored = "".join(stripped)
    assert not inside and blocks == 5 and restored == original
    assert ast.dump(ast.parse(restored)) == ast.dump(ast.parse(original))
    compile(source, "<archived-solver-with-residual-observer>", "exec")
    return source


def prepare(results_dir):
    """Validate hashes, the fixed case selection and derived-source structure."""
    results_dir = Path(results_dir).resolve()
    source_dir = results_dir / "source"
    manifest = json.loads((results_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (results_dir / "results.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if manifest.get("profile") != "larger" or manifest.get("smoke") or len(rows) != 80:
        raise ValueError("The original 80-run N=1024 formal batch is required.")
    observed_hashes = {}
    for name, expected in manifest["sources"].items():
        observed_hashes[name] = sha256((source_dir / name).read_bytes())
        if observed_hashes[name] != expected:
            raise ValueError(f"Archived source hash mismatch: {name}")
    for name, expected in EXPECTED_NUMERICAL_HASHES.items():
        if observed_hashes.get(name) != expected:
            raise ValueError(f"Unexpected numerical implementation: {name}")
    original = (source_dir / "solvers.py").read_text(encoding="utf-8")
    derived = instrument_source(original)
    rows_by_key = {row["run_key"]: row for row in rows}
    if len(rows_by_key) != len(rows):
        raise ValueError("Duplicate formal run keys")
    selected = []
    references = {name: sha256((results_dir/name).read_bytes())
                  for name in ("manifest.json", "results.jsonl", "results.csv", "environment.json")}
    for index in (1, 2, 3, 4):
        for method in METHODS:
            case = {"dims": [4]*5, "index": index, "zero_amplitude": 1.0,
                    "problem_seed": 1729, "method": method, "seed": 0}
            key = run_key(case)
            if case not in manifest["cases"] or key not in rows_by_key:
                raise ValueError(f"Missing preregistered configuration: {case}")
            row = rows_by_key[key]
            if row["status"] != "completed":
                raise ValueError(f"Formal configuration did not complete: {key}")
            history_path = results_dir / "histories" / (key+".json")
            history = json.loads(history_path.read_text(encoding="utf-8"))
            config = manifest["solver_configs"][key]
            if history["case"] != case or history["config"] != config:
                raise ValueError(f"History/configuration mismatch: {key}")
            for relative in (f"histories/{key}.json", f"solutions/{key}.npy"):
                references[relative] = sha256((results_dir/relative).read_bytes())
            selected.append({"case": case, "run_key": key, "config": config,
                             "formal_row": row, "formal_history": history})
    metadata = {
        "purpose": "per-step true transformed residual diagnostic; not timing data",
        "selection": {"N": 1024, "dims": [4]*5, "indices": [1,2,3,4],
                      "zero_amplitude": 1.0, "methods": list(METHODS), "seed": 0},
        "planned_runs": 12, "requested_gpu": "NVIDIA T4",
        "formal_reference_gpu": "Tesla T4",
        "archived_source_hashes": observed_hashes,
        "instrumented_solver_sha256": sha256(derived.encode()),
        "diagnostic_script_sha256": sha256(Path(__file__).read_bytes()),
        "instrumentation_ast_restore_passed": True,
        "reference_file_hashes": references,
        "verification_tolerances": {"history_rtol": COMPARISON_RTOL,
            "history_atol": COMPARISON_ATOL,
            "solution_relative_difference": SOLUTION_RELATIVE_DIFFERENCE_LIMIT},
        "trace_definition": "norm(A^a(b-A*x_k))/norm(A^a*b), including sequential TT reconstruction rounding",
        "iteration_axis": "cumulative Arnoldi steps; initial and every solved least-squares step",
        "diagnostic_policy": "extra candidates never alter x, basis, model stopping, counters or sketch generators",
    }
    return results_dir, source_dir, selected, derived, metadata


def _load_archived_modules(source_dir, derived):
    package_name = "_drazin_archived_convergence"
    package = types.ModuleType(package_name)
    package.__path__ = [str(source_dir)]
    sys.modules[package_name] = package
    modules = {}
    for name in ("tt_ops", "problems"):
        full_name = package_name+"."+name
        spec = importlib.util.spec_from_file_location(full_name, source_dir/(name+".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = module
        spec.loader.exec_module(module)
        modules[name] = module
    solver = types.ModuleType(package_name+".solvers_observed")
    solver.__package__ = package_name
    solver.__file__ = "<archived-solver-with-residual-observer>"
    sys.modules[solver.__name__] = solver
    exec(compile(derived, solver.__file__, "exec"), solver.__dict__)
    return modules["tt_ops"], modules["problems"], solver


def _compare_history(original, observed, label):
    errors, maximum = [], 0.0
    if len(original) != len(observed):
        return [f"{label}: length {len(observed)} != {len(original)}"], maximum
    for i, (before, after) in enumerate(zip(original, observed)):
        if set(before) != set(after):
            errors.append(f"{label}[{i}]: fields differ")
        for key in before:
            if key == "seconds" or key not in after:
                continue
            left, right = before[key], after[key]
            if isinstance(left, bool) or isinstance(left, int) or not isinstance(left, float):
                if left != right:
                    errors.append(f"{label}[{i}].{key}: exact field differs")
            else:
                delta = abs(left-right)
                maximum = max(maximum, delta)
                if not math.isfinite(right) or not math.isclose(left, right,
                        rel_tol=COMPARISON_RTOL, abs_tol=COMPARISON_ATOL):
                    errors.append(f"{label}[{i}].{key}: {left!r} != {right!r}")
    return errors, maximum


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def run(results_dir=None):
    results_dir, source_dir, selected, derived, metadata = prepare(
        results_dir or HERE/"results_t4_n1024")
    import numpy as np
    import torch
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("T4 CUDA runtime required; no CPU fallback.")
    gpu = torch.cuda.get_device_name(0)
    if "T4" not in gpu.upper().split():
        raise RuntimeError(f"T4 required; actual GPU is {gpu!r}. No device switch.")
    torch.backends.cuda.matmul.allow_tf32 = False
    environment = {"gpu": gpu, "dtype": "float64", "torch": torch.__version__,
                   "cuda": torch.version.cuda, "python": sys.version, "cpu_threads": 2}
    output = results_dir/"convergence_traces.json"
    payload = {"metadata": metadata, "environment": environment, "complete": False, "records": []}
    if output.exists():
        saved = json.loads(output.read_text(encoding="utf-8"))
        if saved["metadata"] != metadata or saved["environment"] != environment:
            raise RuntimeError("Existing diagnostic run uses different sources/references/environment; not overwritten.")
        if any(not item["verification"]["passed"] for item in saved["records"]):
            raise RuntimeError("Existing diagnostic verification failed; inspect it before continuing.")
        payload = saved
    done = {item["run_key"] for item in payload["records"]}
    expected_keys = {item["run_key"] for item in selected}
    if not done <= expected_keys or len(done) != len(payload["records"]):
        raise RuntimeError("Unexpected or duplicate diagnostic records")
    tt, problems, solver = _load_archived_modules(source_dir, derived)
    cache = {}
    print(json.dumps({"event": "start", "planned_runs": 12, "already_recorded": len(done),
                      "gpu": gpu, "output": str(output)}), flush=True)
    for number, item in enumerate(selected, 1):
        key, case, config = item["run_key"], item["case"], item["config"]
        if key in done:
            continue
        problem = problems.make_problem(tuple(case["dims"]), case["index"], 1.0, 1729, device="cuda")
        A, b, xref = (problem[name].to(device="cuda", dtype=torch.float64)
                     for name in ("A_dense", "b_dense", "x_reference"))
        if case["index"] not in cache:
            mpo = tt.dense_to_mpo(A, tuple(case["dims"]), eps=1e-14)
            mpo_error = float(torch.linalg.vector_norm(tt.mpo_to_dense(mpo)-A)/torch.linalg.vector_norm(A))
            if mpo_error > 1e-12:
                raise RuntimeError(f"MPO conversion exceeds original threshold: {mpo_error}")
            cache[case["index"]] = mpo, mpo_error
        mpo, mpo_error = cache[case["index"]]
        btt = tt.dense_to_tt(b, tuple(case["dims"]), eps=1e-14)
        b_error = float(torch.linalg.vector_norm(tt.to_dense(btt)-b)/torch.linalg.vector_norm(b))
        if b_error > 1e-12:
            raise RuntimeError(f"TT input conversion exceeds original threshold: {b_error}")
        result = solver.solve(case["method"], A, mpo, b, btt, case["index"], config)
        torch.cuda.synchronize()
        formal, before = item["formal_row"], item["formal_history"]
        errors, maxima = [], {}
        for field in ("history", "model_history"):
            failures, maximum = _compare_history(before[field], result[field], field)
            errors.extend(failures)
            maxima[field] = maximum
        for field in ("iterations", "cycles"):
            if result[field] != formal[field]:
                errors.append(f"{field}: differs from formal batch")
        if result["converged"] != formal["solver_converged"] or result["status"] != "converged":
            errors.append("solver convergence/status differs from the formal completed/converged run")
        for field in ("round_calls", "matvec_calls", "projection_count", "max_tt_rank",
                      "peak_basis_bytes", "breakdown_events", "total_correction_directions"):
            if result["metrics"][field] != before["metrics"][field]:
                errors.append(f"solver counter changed: {field}")
        x = result["solution_dense"].reshape(-1)
        reference = torch.from_numpy(np.load(results_dir/"solutions"/(key+".npy"), allow_pickle=False)).to(x)
        solution_difference = float(torch.linalg.vector_norm(x-reference)/torch.linalg.vector_norm(reference))
        if solution_difference > SOLUTION_RELATIVE_DIFFERENCE_LIMIT:
            errors.append("saved final solution differs beyond diagnostic comparison tolerance")
        final_residual_difference = abs(result["true_relative_residual"]-formal["true_relative_residual"])
        if final_residual_difference > COMPARISON_ATOL:
            errors.append("final true residual differs beyond diagnostic comparison tolerance")
        relative_error = float(torch.linalg.vector_norm(x-xref)/torch.linalg.vector_norm(xref))
        if (relative_error <= 1e-6) != formal["solution_success"]:
            errors.append("solution-accuracy threshold decision changed")
        trace = result["true_residual_history"]
        fields = ("cycle", "arnoldi_step", "correction_dim", "total_arnoldi_steps")
        expected_coordinates = [(0,0,0,0)] + [tuple(point[f] for f in fields) for point in result["model_history"]]
        coordinates = [tuple(point[f] for f in fields) for point in trace]
        if coordinates != expected_coordinates:
            errors.append("trace does not contain exactly the initial point plus every solved least-squares step")
        if any(not math.isfinite(point["true_relative_residual"]) or point["true_relative_residual"] <= 0 for point in trace):
            errors.append("trace has a nonpositive/nonfinite residual")
        if trace[-1]["true_relative_residual"] != result["true_relative_residual"]:
            errors.append("last trace point differs from returned final residual")
        record = {"run_key": key, "method": case["method"], "index": case["index"],
                  "N": 1024, "dims": case["dims"], "zero_amplitude": 1.0, "seed": 0,
                  "iterations": result["iterations"], "cycles": result["cycles"],
                  "status": result["status"], "true_relative_residual": result["true_relative_residual"],
                  "relative_solution_error": relative_error, "trace": trace,
                  "verification": {"passed": not errors, "errors": errors,
                      "all_least_squares_steps_recorded": coordinates == expected_coordinates,
                      "solution_relative_difference": solution_difference,
                      "final_residual_absolute_difference": final_residual_difference,
                      "maximum_history_field_differences": maxima,
                      "input_mpo_error": mpo_error, "input_tt_error": b_error}}
        payload["records"].append(record)
        payload["complete"] = len(payload["records"]) == 12 and all(r["verification"]["passed"] for r in payload["records"])
        _write_json(output, payload)
        print(json.dumps({"event": "result", "progress": f"{number}/12", "run_key": key,
                          "method": case["method"], "index": case["index"],
                          "trace_points": len(trace), "verified": not errors,
                          "solution_relative_difference": solution_difference,
                          "final_residual_absolute_difference": final_residual_difference}), flush=True)
        if errors:
            raise RuntimeError(f"Diagnostic changed or failed to reproduce formal run {key}: {errors}")
    print(json.dumps({"event": "finished", "runs": len(payload["records"]),
                      "verified": payload["complete"], "output": str(output)}), flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE/"results_t4_n1024")
    parser.add_argument("--validate-only", action="store_true",
                        help="Check reference hashes and source/AST; import no torch and run no solver.")
    args = parser.parse_args()
    if args.validate_only:
        _, _, selected, _, metadata = prepare(args.results_dir)
        print(json.dumps({"validated": True, "selected_runs": len(selected),
                          "instrumented_solver_sha256": metadata["instrumented_solver_sha256"],
                          "ast_restore_passed": metadata["instrumentation_ast_restore_passed"]}, indent=2))
        return 0
    run(args.results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
