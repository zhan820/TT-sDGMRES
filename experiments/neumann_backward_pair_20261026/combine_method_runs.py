"""Combine two sequential, independently measured method processes.

No numerical observation or timestamp is interpolated or recomputed. The
original process runs, source snapshots, input links and hashes are retained.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("dense",type=Path)
    ap.add_argument("random",type=Path)
    ap.add_argument("prepared_input",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    if args.out.exists():
        raise FileExistsError("Preserve prior comparisons")
    prepared=read(args.prepared_input/"problem_metadata.json")
    random_problem=read(args.random/"problem.json")
    assert prepared["input_sha256"]==random_problem["input_sha256"]
    # Independently serialized torch files need not be byte-identical. The
    # raw-core problem digest proves equal numerical inputs across runs;
    # retain and verify the exact serialization used for RHS preparation.
    prepared_source=Path(prepared["source_run"])
    assert prepared["source_tt_input_sha256"]==sha(prepared_source/"tt_inputs.pt")
    assert prepared["rhs_file_sha256"]==sha(args.prepared_input/"b.npy")
    args.out.mkdir(parents=True)
    manifest=read(args.random/"manifest.json")
    assert manifest["primary_metrics"]==["spectral_backward_error"]
    rows,summaries,sources,method_runs=[],[],{},{}
    for method,directory in (("dgmres",args.dense),("sdgmres",args.random)):
        completion=read(directory/"completed.json")
        assert completion["completed"] and completion["sources_unchanged"]
        method_manifest=read(directory/"manifest.json")
        assert method_manifest["n"]==manifest["n"] and method_manifest["d"]==manifest["d"]
        assert method_manifest["target"]==manifest["target"]
        summary=[x for x in read(directory/"summary.json") if x["method"]==method]
        assert len(summary)==1
        summary=dict(summary[0],source_run=str(directory.resolve()))
        assert not summary.get("reference_used_for_benchmark_stopping",False)
        if method=="dgmres":
            assert summary["dense_rhs_sha256"]==prepared["dense_rhs_array_sha256"]
            assert summary["dense_rhs_unchanged"]
            assert summary.get("torch_loaded") is False
        summaries.append(summary)
        subset=[x for x in read(directory/"trajectory.json") if x["method"]==method]
        for row in subset:
            row=dict(row,source_run=str(directory.resolve()))
            original=Path(row["solution_path"])
            destination=args.out/(method+"_checkpoints")/original.name
            destination.parent.mkdir(exist_ok=True)
            shutil.copy2(original,destination)
            assert sha(original)==sha(destination)
            row.update(original_solution_path=str(original),solution_path=str(destination.resolve()))
            rows.append(row)
        for relative,expected in method_manifest["source_sha256"].items():
            original=directory/"source_snapshot"/relative
            assert sha(original)==expected
            if relative in sources:
                assert sources[relative]==expected
            else:
                destination=args.out/"source_snapshot"/relative
                destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(original,destination)
                sources[relative]=expected
        method_runs[method]=dict(run=str(directory.resolve()),
            manifest_sha256=sha(directory/"manifest.json"),summary_sha256=sha(directory/"summary.json"),
            trajectory_sha256=sha(directory/"trajectory.json"),
            selected_method=method,recorded_checkpoints=len(subset),
            config=method_manifest["config"],
            representation_setup_seconds=summary.get("representation_setup_seconds",0.),
            checkpoint_timestamp_policy=method_manifest.get("checkpoint_timestamp",method_manifest.get("timing")))
    self_file=Path(__file__).resolve()
    self_relative="experiments/neumann_backward_pair_20261026/combine_method_runs.py"
    destination=args.out/"source_snapshot"/self_relative
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(self_file,destination)
    sources[self_relative]=sha(self_file)
    manifest.update(label="Neumann 12^6 backward-error comparison, separate method processes",
        methods=["dgmres","sdgmres"],
        source_sha256=sources,method_runs=method_runs,
        execution="separate sequential method processes; original continuous timestamps retained per method",
        timing="independent measured continuous wall per method including reconstruction, actual backward metrics, prior logging and checkpoint saving; input setup separately reported; ordinary final endpoint stamped after solve return, TT endpoint before its own final log/audit/cleanup; full return times in summary",
        baseline_process="NumPy/SciPy only, torch not imported; same full-vector DGMRES implementation",
        input_provenance=dict(problem_input_sha256=prepared["input_sha256"],
            prepared_directory=str(args.prepared_input.resolve()),
            dense_rhs_array_sha256=prepared["dense_rhs_array_sha256"],
            source_tt_input_sha256=prepared["source_tt_input_sha256"]),
        comparison_scope="one measured solve per method; same input and backward target; no statistical uncertainty inferred")
    write(args.out/"manifest.json",manifest)
    write(args.out/"summary.json",summaries)
    write(args.out/"trajectory.json",rows)
    shutil.copy2(args.random/"problem.json",args.out/"problem.json")
    write(args.out/"completed.json",dict(completed=True,records=2,sources_unchanged=True,
        both_methods_achieved=all(s["target_met"] for s in summaries),trajectory_points=len(rows),
        separate_process_sources_retained=True))
    print(json.dumps(dict(output=str(args.out.resolve()),records=2,points=len(rows),
        both_methods_achieved=all(s["target_met"] for s in summaries))))


if __name__=="__main__":
    main()
