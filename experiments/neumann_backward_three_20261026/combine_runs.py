"""Add a measured ordinary-TT method to the archived two-method comparison.

Only proven same-input, same-target continuous trajectories are admitted.
Original measured values and clocks are never interpolated or recomputed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("pair",type=Path)
    ap.add_argument("tt",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    if args.out.exists():
        raise FileExistsError("Keep earlier figures and numerical results")
    pair_manifest,tt_manifest=read(args.pair/"manifest.json"),read(args.tt/"manifest.json")
    pair_problem,tt_problem=read(args.pair/"problem.json"),read(args.tt/"problem.json")
    assert pair_problem["input_sha256"]==tt_problem["input_sha256"]
    assert pair_manifest["n"]==tt_manifest["n"] and pair_manifest["d"]==tt_manifest["d"]
    assert pair_manifest["target"]==tt_manifest["target"]
    assert pair_manifest["primary_metrics"]==tt_manifest["primary_metrics"]==["spectral_backward_error"]
    assert pair_manifest["config"]["rank_cap"]==tt_manifest["config"]["rank_cap"]
    assert pair_manifest["config"]["round_eps"]==tt_manifest["config"]["round_eps"]
    assert pair_manifest["config"]["checkpoints"]==tt_manifest["config"]["checkpoints"]
    args.out.mkdir(parents=True)
    sources={}
    for directory in (args.pair,args.tt):
        completion=read(directory/"completed.json")
        assert completion["completed"] and completion["sources_unchanged"]
        for relative,expected in read(directory/"manifest.json")["source_sha256"].items():
            source=directory/"source_snapshot"/relative
            assert sha(source)==expected
            if relative in sources:
                assert sources[relative]==expected,relative
            else:
                destination=args.out/"source_snapshot"/relative
                destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source,destination)
                sources[relative]=expected
    rows,summaries=[],[]
    method_runs=dict(pair_manifest["method_runs"])
    for method,directory in (("dgmres",args.pair),("tt_dgmres",args.tt),("sdgmres",args.pair)):
        matches=[s for s in read(directory/"summary.json") if s["method"]==method]
        assert len(matches)==1
        summary=dict(matches[0],source_comparison=str(directory.resolve()))
        assert not summary.get("reference_used_for_benchmark_stopping",False)
        summaries.append(summary)
        subset=[r for r in read(directory/"trajectory.json") if r["method"]==method]
        for row in subset:
            row=dict(row,source_comparison=str(directory.resolve()))
            source=Path(row["solution_path"])
            destination=args.out/(method+"_checkpoints")/source.name
            destination.parent.mkdir(exist_ok=True)
            shutil.copy2(source,destination)
            assert sha(source)==sha(destination)
            row.update(parent_solution_path=str(source),solution_path=str(destination.resolve()))
            rows.append(row)
        if method=="tt_dgmres":
            method_runs[method]=dict(run=str(directory.resolve()),selected_method=method,
                manifest_sha256=sha(directory/"manifest.json"),summary_sha256=sha(directory/"summary.json"),
                trajectory_sha256=sha(directory/"trajectory.json"),recorded_checkpoints=len(subset),
                config=tt_manifest["config"],representation_setup_seconds=summary.get("representation_setup_seconds",0.),
                checkpoint_timestamp_policy=tt_manifest["timing"])
    relative="experiments/neumann_backward_three_20261026/combine_runs.py"
    destination=args.out/"source_snapshot"/relative
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(Path(__file__),destination)
    sources[relative]=sha(Path(__file__))
    manifest=dict(pair_manifest)
    manifest.pop("metadata_correction",None)
    manifest.update(label="Neumann 12^6 three-method backward-error comparison",
        methods=["dgmres","tt_dgmres","sdgmres"],source_sha256=sources,method_runs=method_runs,
        input_problem_sha256=pair_problem["input_sha256"],
        parent_pair=dict(run=str(args.pair.resolve()),manifest_sha256=sha(args.pair/"manifest.json")),
        tt_baseline_representation="TT cores with full MGS and ordinary TT-round after each update",
        tt_baseline_orthogonalization="one pass full MGS; ordinary-vector baseline uses conditional DGKS second pass",
        tt_baseline_final_recovery="sequential weighted TT sums and ordinary TT-round; no STTA",
        comparison_scope="three recorded solves under the same backward target; existing ordinary/random pair retained, newly measured TT baseline added; single sample per method",
        speedup_interpretation="TT-sDGMRES changes sketching, orthogonalization window, small problem and final STTA recovery together; total-method timing is not isolated sketch timing")
    write(args.out/"manifest.json",manifest)
    write(args.out/"summary.json",summaries)
    write(args.out/"trajectory.json",rows)
    shutil.copy2(args.pair/"problem.json",args.out/"problem.json")
    write(args.out/"completed.json",dict(completed=True,records=3,sources_unchanged=True,
        all_methods_achieved=all(s["target_met"] for s in summaries),trajectory_points=len(rows),
        separate_process_sources_retained=True))
    print(json.dumps(dict(output=str(args.out.resolve()),records=3,points=len(rows),
        all_methods_achieved=all(s["target_met"] for s in summaries))))


if __name__=="__main__":
    main()
