"""Tiny independent dense arithmetic audit; never used in the 12^6 solve."""
from imports import np, core, common, stable_norm
from problems import make_problem, audit

for case in ('neumann','nonsymmetric_mixed'):
    p=make_problem(case,4,2,102)
    columns=[]
    for i in range(16):
        j,k=np.unravel_index(i,(4,4))
        x=common._rank_one([np.eye(4)[:,j],np.eye(4)[:,k]])
        columns.append(p['action'](x).dense().numpy().reshape(-1))
    a=np.column_stack(columns)
    assert np.isclose(np.linalg.norm(a,'fro'),p['operator_frobenius'],rtol=1e-12)
    assert np.isclose(np.linalg.norm(a@a,'fro'),p['transformed_operator_frobenius'],rtol=1e-12)
    assert np.linalg.matrix_rank(a,tol=1e-11)==15
    assert np.linalg.matrix_rank(a@a,tol=1e-11)==15
    q=p['constant'].dense().numpy().reshape(-1)
    left=p['left'].dense().numpy().reshape(-1)
    assert np.linalg.norm(a@q)<1e-12 and np.linalg.norm(left@a)<1e-12
    assert abs(left@q-1)<1e-12
    eig=np.linalg.eigvals(a)
    if case=='nonsymmetric_mixed':
        assert np.min(eig.real)<0 and np.max(eig.real)>0
        assert np.linalg.norm(a-a.T)>1e-3
    m=audit(p,p['reference'])
    assert m['drazin_relative_error']<1e-12
    assert m['true_transformed_residual']<1e-12
    print(case,'PASS: dimension=16, norms/index/dual-nullspace/reference',flush=True)
