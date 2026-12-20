"""Build-time extraction of the unchanged Figure-4 baseline for one notebook.

This helper is used only while building the notebook.  The returned Python
source neither opens ``backend_cells.json`` nor calls the aggregate loader.
Its numerical function bodies are copied after the same official in-memory
adapters used by ``run.load_experiments`` have been applied.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import symtable
import sys
import types


CELL_FUNCTIONS = {
    "33430136": ("_cosine_basis", "make_problem_nd"),
    "figure4-core": ("figure4_apply_dense", "figure4_solve"),
}

RUNTIME_MODULES = [
    "runtime_setup", "tt_core", "torch_runtime", "tt_norm_cache",
    "tt_candidate", "tt_orthogonalization", "tt_structured", "tt_randomized",
]

IMPORTS = """from __future__ import annotations
import csv
import json
from pathlib import Path
import runtime_setup
import numpy as np
import torch
from scipy import linalg as _figure4_linalg
from tt_core import *
from torch_runtime import as_numpy, tt_perf_counter
from tt_norm_cache import TTNormCache
from tt_candidate import ttn_combine_budgeted
from tt_orthogonalization import ttn_mgs
"""


def _top_function(source, name):
    """Return one entire top-level function, without changing its AST."""
    tree = ast.parse(source)
    matches = [node for node in tree.body
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
               and node.name == name]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {name}, found {len(matches)}")
    node = matches[0]
    return ast.get_source_segment(source, node) + "\n"


def _load_build_adapter(backend):
    """Load adapters from the requested backend, restoring sys.path afterward."""
    previous = list(sys.path)
    saved = {name: sys.modules.get(name) for name in
             ("notebook_fast_adapter", "notebook_optimization_adapter")}
    try:
        sys.path.insert(0, str(backend))
        for name in saved:
            spec = importlib.util.spec_from_file_location(name, backend / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        yield_adapter = sys.modules["notebook_optimization_adapter"].optimize_source
        # Adapt now, while the exact matching fast adapter is registered.
        data = json.loads((backend / "backend_cells.json").read_text(encoding="utf8"))
        return {
            cell["id"]: yield_adapter("".join(cell["source"]), cell["id"])
            for cell in data["cells"] if cell.get("id") in CELL_FUNCTIONS
        }
    finally:
        sys.path[:] = previous
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _global_references(source):
    table = symtable.symtable(source, "<baseline-closure>", "exec")
    references = set()

    def visit(scope):
        for symbol in scope.get_symbols():
            if symbol.is_referenced() and symbol.is_global():
                references.add(symbol.get_name())
        for child in scope.get_children():
            visit(child)

    visit(table)
    return references


def extract_baseline(backend: Path) -> dict:
    """Return visible standalone baseline source and its embedded dependencies.

    ``modules`` lists source modules to embed, in safe execution order.
    The optional structured/randomized kernels are retained so the untouched
    solver's exposed options remain valid; they are not used by the benchmark
    defaults (standard orthogonalization and deterministic candidates).
    """
    backend = Path(backend).resolve()
    adapted = _load_build_adapter(backend)
    validator = _top_function(
        (backend / "notebook_fast_adapter.py").read_text(encoding="utf8"),
        "validate_fast_options")
    parts = [
        '# 本单元格定义原版重启 TT-DGMRES；只保留算例构造、求解和必要的参数检查。\n',
        IMPORTS, validator,
    ]
    definitions = []
    for cell_id, names in CELL_FUNCTIONS.items():
        for name in names:
            piece = _top_function(adapted[cell_id], name)
            parts.append(f"# 来源定义单元 {cell_id}：{name}，数值函数体保持原样。\n" + piece)
            definitions.append({"name": name, "cell_id": cell_id,
                                "sha256": hashlib.sha256(piece.encode("utf8")).hexdigest()})
    source = "\n\n".join(parts)
    compile(source, "<notebook_baseline>", "exec")
    # A static closure check catches newly introduced names during later edits.
    builtins = set(dir(__import__("builtins")))
    core_tree = ast.parse((backend / "tt_core.py").read_text(encoding="utf8"))
    core_exports = next(ast.literal_eval(node.value) for node in core_tree.body
                        if isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == "__all__"
                                for t in node.targets))
    provided = {"csv", "json", "Path", "runtime_setup", "np", "torch",
                "_figure4_linalg", "as_numpy", "tt_perf_counter", "TTNormCache",
                "ttn_combine_budgeted", "ttn_mgs", "validate_fast_options"}
    provided.update(core_exports)
    provided.update(entry["name"] for entry in definitions)
    unresolved = _global_references(source) - provided - builtins
    if unresolved:
        raise RuntimeError(f"Baseline extraction has unresolved globals: {sorted(unresolved)}")
    return {
        "source": source,
        "modules": list(RUNTIME_MODULES),
        "required_modules": RUNTIME_MODULES[:6],
        "optional_modules": ["tt_structured", "tt_randomized"],
        "module_name": "notebook_baseline",
        "definitions": definitions,
        "source_sha256": hashlib.sha256(source.encode("utf8")).hexdigest(),
        "source_cell_ids": list(CELL_FUNCTIONS),
        "removed": ["figure1-3 experiment drivers", "figure5-8", "disk experiment cache",
                    "legacy TT3 backend", "aggregate loader", "plot factories"],
        "retained_cache": "TTNormCache: cycle-local basis norm reuse, required for fast baseline",
    }


def validate_against_original(backend: Path) -> dict:
    """Small deterministic equality check; never starts the full 12**6 run."""
    backend = Path(backend).resolve()
    sys.path.insert(0, str(backend))
    import runtime_setup  # Must precede NumPy/SciPy/PyTorch imports on Windows.
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from run import load_experiments

    payload = extract_baseline(backend)
    module = types.ModuleType("notebook_baseline_validation")
    sys.modules[module.__name__] = module
    exec(compile(payload["source"], "<notebook_baseline>", "exec"), module.__dict__)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        original = load_experiments(threads=1)
        problems = [factory(n_mode=3, d=3, seed=20260906, max_mode=2,
                            cp_rank=2, null_ratio=.1)
                    for factory in (original.make_problem_nd, module.make_problem_nd)]
        problem_equal = all(torch.equal(a, b)
                            for key in ("b", "q0", "xstar")
                            for a, b in zip(problems[0][key].cores, problems[1][key].cores))
        kwargs = dict(method="tt_dgmres", delta=1e-5, epsilon=1e-7,
                      restart=4, max_corrections=8, stop_on_tolerance=True,
                      out=None, verbose=False, tt_combine_strategy="budgeted",
                      combine_budget_fraction=.1, orth_round_every=2, tt_fast_kernels=True)
        results = [solver(problem, **kwargs) for solver, problem in
                   zip((original.figure4_solve, module.figure4_solve), problems)]
    max_core_difference = max(float(torch.max(torch.abs(a - b)))
                              for a, b in zip(results[0]["final"].cores,
                                              results[1]["final"].cores))
    timing_fields = {"elapsed_seconds", "wall_seconds_including_diagnostics", "excluded_io_seconds"}
    diffs = []
    if len(results[0]["history"]) != len(results[1]["history"]):
        diffs.append("history length")
    for i, (left, right) in enumerate(zip(results[0]["history"], results[1]["history"])):
        for key in left.keys() | right.keys():
            if key not in timing_fields and left.get(key) != right.get(key):
                diffs.append(f"history[{i}].{key}")
    for key in results[0]["summary"].keys() | results[1]["summary"].keys():
        if key not in timing_fields and results[0]["summary"].get(key) != results[1]["summary"].get(key):
            diffs.append(f"summary.{key}")
    if not problem_equal or max_core_difference != 0.0 or diffs:
        raise AssertionError({"problem_equal": problem_equal,
                              "max_core_difference": max_core_difference, "differences": diffs})
    return {"passed": True, "shape": [3, 3, 3], "problem_cores_bitwise_equal": problem_equal,
            "final_core_max_abs_difference": max_core_difference,
            "history_rows": len(results[0]["history"]), "non_timing_fields_equal": True,
            "iterations": results[0]["summary"]["completed_corrections"],
            "eta": results[0]["summary"]["final_eta1"],
            "source_sha256": payload["source_sha256"]}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    info = extract_baseline(args.backend)
    summary = {key: value for key, value in info.items() if key != "source"}
    summary["source_lines"] = len(info["source"].splitlines())
    if args.validate:
        summary["validation"] = validate_against_original(args.backend)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
