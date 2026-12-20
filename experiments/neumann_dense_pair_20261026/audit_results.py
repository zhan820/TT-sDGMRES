"""Independent full-vector audit of the final TT result on the runnable scale.

This postprocessing is outside timed solver runs. It cannot modify any saved
solution or original measurement. No global matrix is formed.
"""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.neumann_papertruncation_20261024.shared import core, np, torch
from experiments.neumann_papertruncation_20261024.problem import build_problem
from experiments.neumann_dense_pair_20261026.dense_problem import tt_to_dense, build_dense_view, evaluate_dense
from threadpoolctl import threadpool_limits


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("run",type=Path)
    args=ap.parse_args()
    run=args.run.resolve()
    manifest=json.loads((run/"manifest.json").read_text(encoding="utf-8"))
    rows=json.loads((run/"trajectory.json").read_text(encoding="utf-8"))
    summaries=json.loads((run/"summary.json").read_text(encoding="utf-8"))
    out={"postprocessing_only":True,"included_in_solver_times":False,
         "global_matrix_formed":False,"methods":{}}
    with threadpool_limits(limits=1):
        p=build_problem(manifest["n"],manifest["d"])
        dense=build_dense_view(p)
        for summary in summaries:
            method=summary["method"]
            row=[r for r in rows if r["method"]==method][-1]
            path=Path(row["solution_path"])
            if method=="dgmres":
                x=np.load(path,allow_pickle=False)
            else:
                x=tt_to_dense(core.TTN(torch.load(path,map_location="cpu",weights_only=True)))
            actual=evaluate_dense(x,dense)
            differences={key:abs(actual[key]-row[key]) for key in
                ("spectral_backward_error","actual_relative_drazin_error","transformed_relative_residual")}
            assert all(value<2e-12 for value in differences.values()),differences
            native=[json.loads(line) for line in (run/(method+"_native.jsonl")).read_text(encoding="utf-8").splitlines()]
            conditions=[r["condition"] for r in native if r.get("condition") is not None]
            out["methods"][method]=dict(full_vector_audit=actual,
                absolute_differences_from_original= differences,
                maximum_small_problem_condition=max(conditions) if conditions else None,
                small_problem_condition_is_not_basis_condition=True,
                final_solution_file=str(path),passed=True)
            del x
    (run/"independent_final_audit.json").write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(out,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
