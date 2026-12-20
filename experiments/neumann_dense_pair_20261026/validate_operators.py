"""Small explicit-matrix crosscheck of layout, boundary rows and metrics."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.neumann_papertruncation_20261024.shared import core, np
from experiments.neumann_papertruncation_20261024.problem import build_problem, evaluate
from experiments.neumann_papertruncation_20261024.neumann_kernels import structured_action
from experiments.neumann_dense_pair_20261026.dense_problem import tt_to_dense, build_dense_view, evaluate_dense
from threadpoolctl import threadpool_limits


def main():
    with threadpool_limits(limits=1):
        n,d=4,3
        p=build_problem(n,d)
        p["action"]=lambda x:structured_action(p,x)
        dense=build_dense_view(p)
        local=np.diag([1.,2.,2.,1.])-np.diag(np.ones(n-1),1)-np.diag(np.ones(n-1),-1)
        matrix=np.zeros((n**d,n**d))
        for mu in range(d):
            term=np.ones((1,1))
            for j in range(d):
                term=np.kron(term,local if j==mu else np.eye(n))
            matrix+=term/(4*d)
        vector=np.random.default_rng(19).normal(size=n**d)
        discrepancy=np.linalg.norm(dense["action"](vector)-matrix@vector)/np.linalg.norm(matrix@vector)
        assert discrepancy<1e-14
        x=core.scale_left(p["reference"],1.+1e-8)
        tt_values=evaluate(x,p)
        full_values=evaluate_dense(tt_to_dense(x),dense)
        assert np.linalg.norm(tt_to_dense(p["action"](x))-dense["action"](tt_to_dense(x)))<1e-14
        for key in ("spectral_backward_error","actual_relative_drazin_error","transformed_relative_residual"):
            assert abs(tt_values[key]-full_values[key])<2e-14,(key,tt_values[key],full_values[key])
        assert abs(full_values["actual_relative_drazin_error"]-1e-8)<2e-14
        null_error=np.linalg.norm(dense["action"](np.ones(n**d)))
        assert null_error==0.
        assert abs(dense["bq"]-.1)<1e-14
        print(json.dumps(dict(passed=True,shape=[n]*d,small_explicit_matrix_only=True,
            operator_relative_difference=discrepancy,constant_nullspace_error=null_error,
            TT_metrics=tt_values,full_vector_metrics=full_values),indent=2))


if __name__=="__main__":
    main()
