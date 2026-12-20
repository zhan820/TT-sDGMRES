from unittest.mock import patch
from experiments.five_case_comparison_20261023.backend import core,torch,np,make_sketch
from .tt_problem import build,action,channels,fused_image,Evaluator,CappedExponentialSum
from .solver import solve


def config(**kwargs):
    return dict(dict(n=4,d=3,seed=0,maxit=8,max_seconds=60,rank_cap=64,target=1e-8,
        rows=64,block_rank=4,round_eps=1e-12,update_eps=1e-12,preconditioner_eps=1e-12,
        exponential_q=8,workspace_mib=512,basis_mib=256,sketch_workspace_mib=16,
        cycle_length=4,restart_threshold=1e8,max_restarts=10,monitor_every=1,cache_probe_repeats=1),**kwargs)


def dense(x):
    z=x.cores[0][0]
    for g in x.cores[1:]: z=torch.tensordot(z,g,dims=([-1],[0]))
    return z[...,0].reshape(-1).numpy()


def matrix(n,d):
    D=np.diff(np.eye(n),axis=0); L=D.T@D/(4*d)
    A=np.zeros((n**d,n**d))
    for mu in range(d):
        term=np.ones((1,1))
        for j in range(d): term=np.kron(term,L if j==mu else np.eye(n))
        A+=term
    return A


def test_matrix_free_action_and_fused_sketch_against_dense():
    cfg=config(); p=build(4,3,config=cfg); A=matrix(4,3)
    x=p['b']; S=make_sketch(p['shape'],64,998,4,16*1024**2)
    for degree in (1,2):
        expected=np.linalg.matrix_power(A,degree)@dense(x)
        image=action(x,p['scale'],cfg,degree,True)
        np.testing.assert_allclose(dense(image),expected,atol=2e-15,rtol=1e-12)
        for cached in (False,True):
            actual=fused_image(S,x,p['scale'],channels(3,degree,cached),cfg).numpy()
            np.testing.assert_allclose(actual,S.apply(image).numpy(),atol=3e-15,rtol=1e-12)


def test_tt_residual_metric_against_dense_and_same_neumann_rhs():
    cfg=config(); p=build(4,3,config=cfg); A=matrix(4,3)
    from experiments.neumann_papertruncation_20261024.problem import build_problem
    old=build_problem(4,3)
    np.testing.assert_allclose(dense(p['b']),dense(old['b']),atol=3e-15,rtol=1e-12)
    x=p['b']; v=dense(x); b=dense(p['b'])
    expected=np.linalg.norm(A@(b-A@v))/(np.linalg.norm(A,2)**2*np.linalg.norm(v)+np.linalg.norm(A@b))
    np.testing.assert_allclose(Evaluator(p,cfg)(x)['backward_error'],expected,rtol=1e-12)


def test_preconditioner_against_independent_spectral_formula():
    cfg=config(rank_cap=1000); p=build(4,3,config=cfg); M=CappedExponentialSum(p,cfg)
    A=matrix(4,3); lam,Q=np.linalg.eigh(A)
    scalar=np.zeros_like(lam); keep=lam>1e-12
    scalar[keep]=np.sum(np.exp(-lam[keep,None]*M.nodes[None,:])*M.weights,axis=1)
    expected=Q@(scalar*(Q.T@dense(p['b'])))
    actual=dense(M(p['b']))
    np.testing.assert_allclose(actual,expected,atol=3e-12,rtol=2e-10)
    assert abs(actual.sum())<1e-10


def test_stored_preconditioned_updates_and_cache_equivalence():
    cfg=config(maxit=12); p=build(4,3,config=cfg)
    plain=solve(p,'plain',cfg)
    with patch('experiments.neumann_large_pc_20261029.solver.choose_operator_cache',return_value={'use_cache':True}):
        cached=solve(p,'reuse_only',cfg)
    assert plain['summary']['actual_accuracy_target_met']
    assert cached['summary']['actual_accuracy_target_met']
    np.testing.assert_allclose(dense(plain['solution']),dense(cached['solution']),rtol=2e-7,atol=2e-8)
    A=matrix(4,3); b=dense(p['b']); x=dense(plain['solution'])
    eta=np.linalg.norm(A@(b-A@x))/(np.linalg.norm(A,2)**2*np.linalg.norm(x)+np.linalg.norm(A@b))
    assert eta<=cfg['target']
    assert np.linalg.norm(x-np.linalg.pinv(A)@b)<2e-6
    assert all(r.get('orthogonalization','ell_1')=='ell_1' for r in plain['history'])


def test_restart_and_large_virtual_dimension_do_not_need_dense_arrays():
    cfg=config(maxit=5,target=1e-30,cycle_length=2)
    p=build(4,3,config=cfg); result=solve(p,'restart_reuse',cfg)
    assert result['summary']['completed_restarts']>=1
    assert result['summary']['failure'] is None
    assert result['summary']['whitening_activations']==0
    large=build(108,6,config=cfg)
    assert 'operator_cores' not in large
    assert max(g.numel() for g in large['b'].cores)<108*100
    metrics=Evaluator(large,cfg)(large['b'])
    assert np.isfinite(metrics['backward_error'])
    assert metrics['diagnostic_vectors_expanded'] is False
