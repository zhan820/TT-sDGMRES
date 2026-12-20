"""Independent small dense checks of the source-TT Hessenberg DGMRES.

Dense matrices/vectors below are validation-only. The production baseline
has no access to a reference solution, nullspace, or these oracle arrays.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neumann_papertruncation_20261024.shared import core, torch, np, add_tt
from experiments.neumann_three_method_comparison_20261026 import baseline


class NoReference(dict):
    def __getitem__(self, key):
        if key in ("reference", "q", "reference_solution"):
            raise AssertionError("Baseline attempted to read unavailable target/nullspace")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in ("reference", "q", "reference_solution"):
            raise AssertionError("Baseline attempted to read unavailable target/nullspace")
        return super().get(key, default)


def dense(x):
    result = x.cores[0][0]
    for g in x.cores[1:]:
        result = torch.tensordot(result, g, dims=([-1], [0]))
    return result.reshape(-1).numpy()


def rank_one(a, b):
    return core.TTN([torch.as_tensor(a, dtype=torch.float64).reshape(1,-1,1),
                     torch.as_tensor(b, dtype=torch.float64).reshape(1,-1,1)])


def make_problem(repeated=False, zero_rhs=False, fail_A_call=None):
    if repeated:
        left = np.diag([0.,1.])
        right = np.zeros((2,2))
        first = rank_one([0.,1.],[1.,0.])
        null = rank_one([1.,0.],[1.,0.])
        rhs = null if zero_rhs else add_tt(first,core.scale_left(null,.3))
    else:
        left = np.diag([0.,.13,.49,1.])
        right = np.diag([0.,.21,.64,1.31])
        rhs = rank_one([1.,.7,-.9,1.3],[.4,1.1,-.5,.8])
    n = len(left)
    l, r, eye = torch.from_numpy(left),torch.from_numpy(right),torch.eye(n,dtype=torch.float64)
    mpo = (torch.stack((eye,l),dim=2).unsqueeze(0),
           torch.stack((r,eye),dim=0).unsqueeze(-1))
    calls = [0]
    def action(x):
        calls[0] += 1
        if calls[0] == fail_A_call:
            raise MemoryError("independent injected A-action failure")
        cs = []
        for a,g in zip(mpo,x.cores):
            product = torch.einsum("aijb,cjd->acibd",a,g)
            cs.append(product.reshape(a.shape[0]*g.shape[0],a.shape[1],a.shape[3]*g.shape[2]))
        return core.TTN(cs)
    p = NoReference(b=rhs,shape=rhs.shape,index=1,operator_cores=mpo,action=action)
    matrix = np.kron(left,np.eye(n))+np.kron(np.eye(n),right)
    return p,matrix,dense(rhs),calls


def oracle(matrix, rhs, correction_dimension):
    g = matrix@rhs
    raw = []
    z = g.copy()
    for _ in range(correction_dimension):
        raw.append(z)
        z = matrix@z
    basis,_ = np.linalg.qr(np.column_stack(raw),mode="reduced")
    operator_images = matrix@(matrix@basis)
    coefficients = np.linalg.lstsq(operator_images,g,rcond=None)[0]
    x = basis@coefficients
    relative = np.linalg.norm(g-matrix@(matrix@x))/np.linalg.norm(g)
    return x,float(relative)


def check_product_identity(matrix, rhs, k):
    # Form full Arnoldi independently of the production baseline, then
    # check both dimensional orientation and equality with direct A^2V.
    N = len(rhs)
    basis = np.zeros((N,k+2))
    h = np.zeros((k+2,k+1))
    basis[:,0] = matrix@rhs/np.linalg.norm(matrix@rhs)
    for j in range(k+1):
        w = matrix@basis[:,j]
        for i in range(j+1):
            h[i,j] = np.dot(basis[:,i],w)
            w -= h[i,j]*basis[:,i]
        h[j+1,j] = np.linalg.norm(w)
        basis[:,j+1] = w/h[j+1,j]
    product = h[:k+2,:k+1]@h[:k+1,:k]
    assert product.shape == (k+2,k)
    direct = matrix@(matrix@basis[:,:k])
    reconstructed = basis[:,:k+2]@product
    return float(np.linalg.norm(direct-reconstructed)/np.linalg.norm(direct))


def settings(k=3):
    return dict(maxit=k,stop_tol=1e-30,round_eps=1e-14,basis_cap=30,
                max_seconds=60.,workspace_mib=64,
                breakdown_relative_tolerance=64*np.finfo(float).eps)


def run():
    checks = {}
    p,A,b,_ = make_problem()
    identity_error = check_product_identity(A,b,3)
    assert identity_error < 1e-12,identity_error
    checks["independent_Hbar_kplus1_times_Hbar_k_identity_error"] = identity_error
    errors,counts,model_errors = [],[],[]
    for k in (1,2,3,4):
        p,A,b,calls = make_problem()
        x,history,summary = baseline.solve(p,settings(k))
        assert x is not None,summary
        candidates = [row for row in history if row.get("candidate_available",True)]
        assert len(candidates) == k,summary
        assert len(history) == k+1,summary
        expected,expected_rho = oracle(A,b,k)
        error = float(np.linalg.norm(dense(x)-expected)/np.linalg.norm(expected))
        assert error < 3e-10,(k,error,summary)
        assert calls[0] == k+2,(k,calls[0],summary)
        assert summary["iterations"] == k+1,summary
        assert summary["correction_dimension"] == k,summary
        errors.append(error)
        counts.append(dict(correction_dimension=k,arnoldi_steps=summary["iterations"],A_calls=calls[0]))
        row = candidates[-1]
        model = row.get("ls_relative_residual",row.get("model_relative_residual",row.get("relative_residual")))
        if model is not None:
            model_errors.append(abs(float(model)-expected_rho))
            assert model_errors[-1] < 2e-11,(model,expected_rho)
    checks["dense_A_squared_Krylov_oracle_errors_k1_to_4"] = errors
    checks["actual_operator_call_counts"] = counts
    checks["model_residual_absolute_errors"] = model_errors

    p,A,b,calls = make_problem(repeated=True)
    x,history,summary = baseline.solve(p,settings(3))
    assert x is not None,summary
    expected = np.array([0.,0.,1.,0.])
    error = float(np.linalg.norm(dense(x)-expected))
    assert error < 2e-12,(error,summary)
    assert summary["iterations"] == 1,summary
    assert summary["correction_dimension"] == 1,summary
    assert calls[0] == 2,(calls,summary)
    checks["first_Arnoldi_happy_breakdown_error"] = error
    checks["first_Arnoldi_happy_breakdown_A_calls"] = calls[0]

    p,A,b,calls = make_problem(repeated=True,zero_rhs=True)
    x,history,summary = baseline.solve(p,settings(3))
    assert x is not None and core.norm_tt(x) == 0.,summary
    assert not history and calls[0] == 1,summary
    checks["zero_transformed_rhs_returns_zero_without_Arnoldi"] = True

    # Initial Ab + two Arnoldi calls complete the first correction. A fourth
    # action fails while trying to create the next correction; return k=1.
    p,A,b,calls = make_problem(fail_A_call=4)
    x,history,summary = baseline.solve(p,settings(3))
    candidates = [row for row in history if row.get("candidate_available",True)]
    assert x is not None and len(candidates) == 1,summary
    expected,_ = oracle(A,b,1)
    error = float(np.linalg.norm(dense(x)-expected)/np.linalg.norm(expected))
    assert error < 3e-10,(error,summary)
    assert summary["correction_dimension"] == 1,summary
    checks["injected_failure_retains_last_complete_correction_error"] = error
    checks["reference_and_known_nullspace_not_accessed"] = True
    result = dict(passed=True,checks=checks)
    print(json.dumps(result,indent=2))
    return result


if __name__ == "__main__":
    run()
