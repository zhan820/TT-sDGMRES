"""Post-run full-vector crosscheck of the new TT endpoint's backward error."""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.neumann_papertruncation_20261024.shared import core,torch,np
from experiments.neumann_dense_pair_20261026.dense_problem import tt_to_dense,NeumannAction
from experiments.neumann_backward_pair_20261026.metrics import evaluate_dense
from scipy.linalg.blas import dnrm2
from threadpoolctl import threadpool_limits


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("run",type=Path)
    args=ap.parse_args()
    run=args.run.resolve()
    manifest=json.loads((run/"manifest.json").read_text(encoding="utf-8"))
    problem=json.loads((run/"problem.json").read_text(encoding="utf-8"))
    rows=json.loads((run/"trajectory.json").read_text(encoding="utf-8"))
    row=[r for r in rows if r["method"]=="tt_dgmres"][-1]
    with threadpool_limits(limits=1):
        x=tt_to_dense(core.TTN(torch.load(row["solution_path"],map_location="cpu",weights_only=True)))
        b=np.load(Path(manifest["input_provenance"]["prepared_directory"])/"b.npy",allow_pickle=False)
        action=NeumannAction(problem["shape"],problem["parameters"]["diffusion"])
        data=dict(b=b,action=action,abnorm=float(dnrm2(action(b))),
            operator_norm=problem["operator_spectral_norm"])
        observed=evaluate_dense(x,data)
    delta=abs(observed["spectral_backward_error"]-row["spectral_backward_error"])
    assert delta<1e-12
    result=dict(passed=True,postprocessing_only=True,included_in_solver_times=False,
        reference_solution_read=False,relative_solution_error_computed=False,
        global_matrix_formed=False,global_vectors_formed_only_in_postprocessing=True,
        method="tt_dgmres",recorded_backward_error=row["spectral_backward_error"],
        independently_evaluated_full_vector_metrics=observed,absolute_difference=delta)
    (run/"independent_tt_backward_audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
