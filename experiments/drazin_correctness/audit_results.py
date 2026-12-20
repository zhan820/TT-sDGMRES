"""Independently audit downloaded T4 correctness results on the CPU.

Usage:
    python audit_results.py /path/to/results_t4
    python audit_results.py /path/to/results_t4_n1024

This script does not rerun any solver, alter any threshold, or edit the frozen
experiment source.  It rebuilds the known reference problem and measures each
saved solution independently.  Audit consistency and numerical success are
reported separately: a reproducible forward error above 1e-6 remains a failed
solution-accuracy check, even when the audit itself passes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import sys

import torch
import numpy as np

from problems import make_problem

HERE = Path(__file__).resolve().parent
SOURCE_NAMES = ("tt_ops.py", "solvers.py", "problems.py", "run_experiment.py")
METHODS = ("dgmres", "tt_dgmres", "tt_sdgmres")
METRICS = ("true_relative_residual", "relative_solution_error", "relative_null_pollution")
ABSOLUTE_METRIC_TOLERANCE = 1e-12
RESIDUAL_THRESHOLD = 1e-8
SOLUTION_THRESHOLD = 1e-6
REGISTERED_PROFILES = {
    "small": {"dims": ((4, 4, 4), (4, 4, 4, 4)),
              "expected_runs": 160, "expected_problems": 32,
              "source_names": SOURCE_NAMES},
    "larger": {"dims": ((4, 4, 4, 4, 4),),
               "expected_runs": 80, "expected_problems": 16,
               "source_names": SOURCE_NAMES + ("plot_results.py",)},
}


def _key(case):
    raw = json.dumps(case, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _expected_cases(profile="small"):
    if profile not in REGISTERED_PROFILES:
        raise ValueError(f"Unregistered experiment profile: {profile!r}")
    for dims, index, amplitude in itertools.product(
        REGISTERED_PROFILES[profile]["dims"], (1, 2, 3, 4), (0.0, 0.1, 1.0, 10.0)
    ):
        for method in METHODS:
            for seed in ((0, 1, 2) if method == "tt_sdgmres" else (0,)):
                yield {"dims": list(dims), "index": index,
                       "zero_amplitude": amplitude, "problem_seed": 1729,
                       "method": method, "seed": seed}


def _expected_smoke_cases():
    # The registered development smoke case is independent of the formal profile.
    for method in METHODS:
        yield {"dims": [4, 4, 4], "index": 1, "zero_amplitude": 1.0,
               "problem_seed": 1729, "method": method, "seed": 0}


def _metrics(problem, solution):
    # Deliberately independent of run_experiment.transformed_residual.
    matrix, rhs, reference = (problem[name] for name in
                              ("A_dense", "b_dense", "x_reference"))
    residual = rhs - torch.mv(matrix, solution)
    denominator = rhs.clone()
    for _ in range(problem["index"]):
        residual = torch.mv(matrix, residual)
        denominator = torch.mv(matrix, denominator)
    return {
        "true_relative_residual": float(torch.linalg.vector_norm(residual) /
                                         torch.linalg.vector_norm(denominator)),
        "relative_solution_error": float(torch.linalg.vector_norm(solution - reference) /
                                          torch.linalg.vector_norm(reference)),
        "relative_null_pollution": float(torch.linalg.vector_norm(
            torch.mv(problem["zero_projector"], solution)) / torch.linalg.vector_norm(reference)),
    }


def _csv_matches(value, cell):
    if value is None:
        return cell == ""
    if isinstance(value, bool):
        return cell.lower() == str(value).lower()
    if isinstance(value, (float, int)):
        try:
            numeric = float(cell)
        except (TypeError, ValueError):
            return False
        return (math.isnan(value) and math.isnan(numeric)) or numeric == float(value)
    return cell == str(value)


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def audit_directory(result_directory, source_directory=None, *, strict_formal=True, write_outputs=True):
    output = Path(result_directory).resolve()
    # New result archives contain their own source snapshot.  Older archives
    # stored it next to results_t4; retain that historical layout as a fallback.
    archived_source = output / "source"
    if not archived_source.is_dir():
        archived_source = output.parent / "source"
    source = Path(source_directory or (archived_source if archived_source.is_dir() else HERE)).resolve()
    errors, warnings = [], []
    checks = {}

    def check(name, condition, detail=None):
        checks[name] = {"passed": bool(condition), "detail": detail}
        if not condition:
            errors.append({"check": name, "detail": detail})

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8-sig"))
    environment = json.loads((output / "environment.json").read_text(encoding="utf-8-sig"))
    # The original 160-run manifest predates the profile field.  It is accepted
    # only against the independently registered small grid, never an inferred grid.
    profile = manifest.get("profile", "small")
    if profile not in REGISTERED_PROFILES:
        raise ValueError(f"Refusing unregistered experiment profile {profile!r}; expected small or larger.")
    if (manifest.get("fixture_only") or environment.get("fixture_only")
            or (output / "FIXTURE_ONLY.txt").exists()):
        raise ValueError("Refusing synthetic audit-test fixture: fixture_only data are not GPU experiment results.")
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if any(row.get("fixture_only") for row in rows):
        raise ValueError("Refusing results containing fixture_only records: synthetic data cannot be audited as GPU experiment results.")
    with (output / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))

    smoke_audit = not strict_formal and manifest.get("smoke") is True
    expected = list(_expected_smoke_cases()) if smoke_audit else list(_expected_cases(profile))
    expected_runs = 3 if smoke_audit else REGISTERED_PROFILES[profile]["expected_runs"]
    expected_problems = 1 if smoke_audit else REGISTERED_PROFILES[profile]["expected_problems"]
    check("registered_profile_grid_size", len(expected) == expected_runs,
          {"profile": profile, "expected_runs": expected_runs, "generated_registered_runs": len(expected)})
    expected_by_key = {_key(case): case for case in expected}
    manifest_by_key = {_key(case): case for case in manifest.get("cases", [])}
    keys = [row.get("run_key") for row in rows]
    csv_keys = [row.get("run_key") for row in csv_rows]
    check("formal_not_smoke", not manifest.get("smoke", True) if strict_formal else True,
          {"manifest_smoke": manifest.get("smoke"), "strict_formal": strict_formal})
    check("manifest_case_count", len(manifest.get("cases", [])) == len(expected),
          {"expected": len(expected), "observed": len(manifest.get("cases", []))})
    check("manifest_exact_case_grid", manifest_by_key == expected_by_key)
    check("jsonl_count", len(rows) == len(expected), {"expected": len(expected), "observed": len(rows)})
    check("jsonl_unique_keys", len(keys) == len(set(keys)),
          {"duplicates": [key for key, count in Counter(keys).items() if count > 1]})
    check("jsonl_exact_keys", set(keys) == set(expected_by_key),
          {"missing": sorted(set(expected_by_key) - set(keys)), "extra": sorted(set(keys) - set(expected_by_key))})
    check("csv_count_and_unique_keys", len(csv_rows) == len(expected) and len(csv_keys) == len(set(csv_keys)))
    check("csv_exact_keys", set(csv_keys) == set(expected_by_key))

    groups = defaultdict(list)
    for case in manifest.get("cases", []):
        groups[(tuple(case["dims"]), case["index"], case["zero_amplitude"], case["problem_seed"])].append((case["method"], case["seed"]))
    expected_methods = sorted([("dgmres", 0), ("tt_dgmres", 0), ("tt_sdgmres", 0)]
                              + ([] if smoke_audit else [("tt_sdgmres", 1), ("tt_sdgmres", 2)]))
    check("problem_configuration_count", len(groups) == expected_problems,
          {"profile": profile, "expected": expected_problems, "observed": len(groups)})
    check("per_problem_method_seed_grid", all(sorted(value) == expected_methods for value in groups.values()))
    check("requested_device_cuda", str(environment.get("requested_device", "")).startswith("cuda") if strict_formal else True,
          environment.get("requested_device"))
    check("recorded_actual_gpu_T4", "T4" in str(environment.get("gpu_name", "")).upper().split() if strict_formal else True,
          environment.get("gpu_name"))
    check("recorded_dtype_float64", environment.get("dtype") == "float64", environment.get("dtype"))
    check("solution_threshold_unchanged", manifest.get("solution_success_threshold") == SOLUTION_THRESHOLD,
          manifest.get("solution_success_threshold"))
    check("conversion_tolerance_unchanged", manifest.get("input_conversion_tolerance") == 1e-14)
    configs = manifest.get("solver_configs", {})
    config_mismatches = []
    for key, case in expected_by_key.items():
        wanted = {"m": 20, "window": 2, "eps_basis": 1e-12, "eps_solution": 1e-12,
                  "tol": RESIDUAL_THRESHOLD, "max_cycles": 10,
                  "sketch_rows": 32 if math.prod(case["dims"]) <= 64 else 64,
                  "sketch_rank": 4 if math.prod(case["dims"]) <= 64 else 8, "seed": case["seed"]}
        if configs.get(key) != wanted:
            config_mismatches.append({"run_key": key, "expected": wanted, "observed": configs.get(key)})
    check("solver_settings_unchanged", not config_mismatches, config_mismatches)

    expected_hashes = manifest.get("sources", {})
    expected_source_names = REGISTERED_PROFILES[profile]["source_names"]
    check("manifest_source_names", set(expected_hashes) == set(expected_source_names),
          {"profile": profile, "expected": list(expected_source_names), "observed": list(expected_hashes)})
    source_report = {}
    for name in expected_source_names:
        file = source / name
        actual_hash = hashlib.sha256(file.read_bytes()).hexdigest() if file.is_file() else None
        detail = {"manifest": expected_hashes.get(name), "local": actual_hash, "local_path": str(file)}
        check("source_hash_" + name, actual_hash is not None and actual_hash == expected_hashes.get(name), detail)
        archived_file = archived_source / name
        if archived_file.is_file():
            archived_hash = hashlib.sha256(archived_file.read_bytes()).hexdigest()
            detail["archive"] = archived_hash
            check("archived_source_hash_" + name, archived_hash == expected_hashes.get(name), archived_hash)
        source_report[name] = detail

    # The imported reference generator must also be the verified problems.py.
    imported_problem_file = Path(sys.modules[make_problem.__module__].__file__).resolve()
    imported_problem_hash = hashlib.sha256(imported_problem_file.read_bytes()).hexdigest()
    check("reference_generator_source_hash", imported_problem_hash == expected_hashes.get("problems.py"),
          {"path": str(imported_problem_file), "sha256": imported_problem_hash})
    csv_by_key = {row["run_key"]: row for row in csv_rows}
    records, csv_mismatches, metadata_mismatches, metric_failures = [], [], [], []
    torch.set_num_threads(1)
    for row in rows:
        key = row.get("run_key")
        case = expected_by_key.get(key)
        if case is None:
            continue
        csv_row = csv_by_key.get(key, {})
        for field, cell in csv_row.items():
            if not _csv_matches(row.get(field), cell):
                csv_mismatches.append({"run_key": key, "field": field, "jsonl": row.get(field), "csv": cell})
        wanted_meta = {**case, "dims": "x".join(map(str, case["dims"])), "N": math.prod(case["dims"])}
        for field, value in wanted_meta.items():
            if row.get(field) != value:
                metadata_mismatches.append({"run_key": key, "field": field, "expected": value, "observed": row.get(field)})
        record = {"run_key": key, "N": math.prod(case["dims"]), "index": case["index"],
                  "zero_amplitude": case["zero_amplitude"], "method": case["method"], "seed": case["seed"],
                  "recorded_status": row.get("status"), "saved_solution_exists": False}
        solution_file = output / "solutions" / (key + ".npy")
        if row.get("status") != "completed":
            record["exception"] = row.get("exception")
            records.append(record)
            continue
        if not solution_file.is_file():
            metric_failures.append({"run_key": key, "reason": "completed record has no saved solution"})
            records.append(record)
            continue
        array = np.load(solution_file, allow_pickle=False)
        record["saved_solution_exists"] = True
        record["saved_solution_dtype"] = str(array.dtype)
        if array.shape != (math.prod(case["dims"]),) or array.dtype.kind != "f" or array.dtype.itemsize != 8 or not np.isfinite(array).all():
            metric_failures.append({"run_key": key, "reason": "solution must be a finite float64 vector with correct shape",
                                    "shape": list(array.shape), "dtype": str(array.dtype)})
            records.append(record)
            continue
        problem = make_problem(tuple(case["dims"]), case["index"], case["zero_amplitude"], case["problem_seed"], device="cpu")
        values = _metrics(problem, torch.from_numpy(array.astype(np.float64, copy=True)))
        deltas = {}
        for field in METRICS:
            saved = row.get(field)
            valid = isinstance(saved, (int, float)) and math.isfinite(saved) and math.isfinite(values[field])
            difference = abs(values[field] - saved) if valid else None
            deltas[field] = difference
            if not valid or difference > ABSOLUTE_METRIC_TOLERANCE:
                metric_failures.append({"run_key": key, "field": field, "recomputed": values[field],
                                        "recorded": saved, "absolute_difference": difference})
        record.update(values)
        record["absolute_metric_differences"] = deltas
        record["residual_success_recomputed"] = values["true_relative_residual"] <= RESIDUAL_THRESHOLD
        record["solution_success_recomputed"] = values["relative_solution_error"] <= SOLUTION_THRESHOLD
        for success_field, metric, threshold in (("residual_success", "true_relative_residual", RESIDUAL_THRESHOLD),
                                                  ("solution_success", "relative_solution_error", SOLUTION_THRESHOLD)):
            saved_metric = row.get(metric)
            expected_flag = isinstance(saved_metric, (int, float)) and math.isfinite(saved_metric) and saved_metric <= threshold
            if row.get(success_field) != expected_flag:
                metric_failures.append({"run_key": key, "field": success_field, "reason": "flag disagrees with saved metric and preregistered threshold"})
            if expected_flag != record[success_field + "_recomputed"]:
                warnings.append({"run_key": key, "field": success_field,
                                 "reason": "CPU/GPU roundoff changes a threshold decision; both original and recomputed values are preserved"})
        records.append(record)

    check("csv_matches_jsonl", not csv_mismatches, csv_mismatches)
    check("row_metadata_matches_manifest", not metadata_mismatches, metadata_mismatches)
    check("saved_solutions_and_independent_metrics", not metric_failures, metric_failures)
    solution_keys = {file.stem for file in (output / "solutions").glob("*.npy")}
    completed_keys = {row["run_key"] for row in rows if row.get("status") == "completed"}
    check("solution_files_match_completed_records", solution_keys == completed_keys,
          {"missing": sorted(completed_keys - solution_keys), "extra": sorted(solution_keys - completed_keys)})

    aggregation = []
    for method in METHODS:
        for index in (1, 2, 3, 4):
            selected = [row for row in records if row["method"] == method and row["index"] == index]
            valid = [row for row in selected if all(field in row for field in METRICS)]
            if not selected:
                continue
            aggregation.append({
                "method": method, "index": index, "records": len(selected), "independently_recomputed": len(valid),
                "execution_errors": sum(row["recorded_status"] != "completed" for row in selected),
                "residual_successes": sum(row["residual_success_recomputed"] for row in valid),
                "solution_successes": sum(row["solution_success_recomputed"] for row in valid),
                **{f"max_{field}": max((row[field] for row in valid), default=None) for field in METRICS},
                **{f"median_{field}": statistics.median(row[field] for row in valid) if valid else None for field in METRICS},
            })
    numerical = [row for row in records if all(field in row for field in METRICS)]
    report = {
        "audit_passed": not errors,
        "audit_purpose": "independent CPU recomputation of saved T4 solutions; no solver runs",
        "strict_formal": strict_formal, "result_directory": str(output),
        "profile": profile, "legacy_manifest_without_profile": "profile" not in manifest,
        "registered_expected_runs": expected_runs, "registered_expected_problems": expected_problems,
        "verified_source_directory": str(source),
        "absolute_metric_tolerance": ABSOLUTE_METRIC_TOLERANCE,
        "residual_success_threshold": RESIDUAL_THRESHOLD,
        "solution_success_threshold": SOLUTION_THRESHOLD,
        "counts": {"manifest_runs": len(manifest.get("cases", [])), "jsonl_records": len(rows),
                   "csv_records": len(csv_rows), "problem_configurations": len(groups),
                   "independently_recomputed": len(numerical),
                   "residual_successes": sum(row["residual_success_recomputed"] for row in numerical),
                   "solution_successes": sum(row["solution_success_recomputed"] for row in numerical)},
        "environment_record": environment, "source_hashes": source_report,
        "source_manifest_policy": {
            "small": "The original 160-run archive registers four numerical/source files.",
            "larger": "The 80-run N=1024 archive additionally registers plot_results.py; all five archived SHA-256 hashes are checked. This source-list registration does not alter numerical data or thresholds.",
        },
        "checks": checks, "errors": errors, "warnings": warnings,
        "aggregate_by_method_and_index": aggregation,
        "solution_accuracy_failures": [row for row in numerical if not row["solution_success_recomputed"]],
        "residual_failures": [row for row in numerical if not row["residual_success_recomputed"]],
        "records": records,
    }
    if write_outputs:
        _write_json(output / "audit.json", report)
        with (output / "audit_by_method_index.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            if aggregation:
                writer = csv.DictWriter(stream, fieldnames=list(aggregation[0]))
                writer.writeheader()
                writer.writerows(aggregation)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="downloaded results_t4 (small) or results_t4_n1024 (larger) directory")
    parser.add_argument("--source-dir", type=Path, default=None,
                        help="source directory for SHA-256 checks; defaults to results/source, then sibling source, then local source")
    parser.add_argument("--allow-smoke", action="store_true", help="development only: disable formal grid/T4 requirements; synthetic fixtures are always rejected")
    args = parser.parse_args()
    report = audit_directory(args.results, args.source_dir, strict_formal=not args.allow_smoke)
    print(json.dumps({"audit_passed": report["audit_passed"], "counts": report["counts"],
                      "consistency_failures": len(report["errors"]), "warnings": len(report["warnings"]),
                      "audit_json": str(args.results.resolve() / "audit.json"),
                      "aggregation_csv": str(args.results.resolve() / "audit_by_method_index.csv")}, ensure_ascii=False, indent=2))
    return 0 if report["audit_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
