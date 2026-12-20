from .run import preset
from .solver import solve,TTArithmetic,FullArithmetic,memory_feasibility,stored_basis_bytes
from experiments.neumann_large_pc_20261029.tt_problem import build
from experiments.five_case_comparison_20261023.backend import core,np,torch


def config(**overrides):
    c=preset(); c.update(n=4,d=3,seed=3,maxit=10,max_seconds=30,rows=64,workspace_mib=512,rank_cap=300,preconditioner='exponential_sum_right')
    c.update(overrides); return c


def dense(x):
    out=x.cores[0][0]
    for g in x.cores[1:]: out=torch.tensordot(out,g,dims=([-1],[0]))
    return out[...,0].numpy().reshape(-1)


def test_operator_and_preconditioner_match_full_vector_oracle():
    c=config(); p=build(4,3,config=c); a=TTArithmetic(p,c); b=FullArithmetic(p,c)
    np.testing.assert_allclose(dense(a.a(p['b'])),b.a(b.b),rtol=1e-12,atol=3e-15)
    np.testing.assert_allclose(dense(a.m(p['b'])),b.m(b.b),rtol=1e-9,atol=2e-11)


def test_hessenberg_and_sketch_solutions_match_drazin_oracle():
    c=config(); p=build(4,3,config=c); full=FullArithmetic(p,c)
    matrix=np.column_stack([full.a(v) for v in np.eye(full.b.size)])
    reference=np.linalg.pinv(matrix)@full.b
    results=[]
    for method in ('dgmres','tt_dgmres','tt_sdgmres'):
        result=solve(p,method,c); results.append(result)
        assert result['summary']['actual_accuracy_target_met'],result['summary']
        solution=result['solution'] if method=='dgmres' else dense(result['solution'])
        assert np.linalg.norm(solution-reference)<2e-6
        eta=full.evaluate(solution)['backward_error']
        np.testing.assert_allclose(eta,result['summary']['final_metrics']['backward_error'],rtol=2e-5,atol=1e-14)
        assert result['history'][0]['algorithm_seconds']==0
        assert not result['summary']['restarting']
        expected=1+result['summary']['iterations']*(2 if method=='tt_sdgmres' else 1)
        assert result['summary']['A_actions']==expected
    np.testing.assert_allclose(results[0]['solution'],dense(results[1]['solution']),atol=1e-8,rtol=1e-6)
    assert any(r.get('residual_model')=='Hessenberg_product' for r in results[1]['history'])
    assert all(r.get('orthogonalization','ell_1')=='ell_1' for r in results[2]['history'])


def test_low_rank_cap_and_infeasible_full_dimensions_are_reported():
    c=config(rank_cap=2,maxit=3,target=1e-16); p=build(4,3,config=c)
    r=solve(p,'tt_sdgmres',c)
    assert max(r['solution'].ranks)<=2
    assert all(row.get('rank',1)<=2 for row in r['history'])
    assert not r['summary']['actual_accuracy_target_met']
    for n in (108,256,512,1024):
        check=memory_feasibility(n,6,32*1024**3)
        assert not check['feasible'] and check['vector_bytes']==8*n**6


def test_unpreconditioned_methods_match_dense_drazin_oracle(monkeypatch):
    from . import solver
    from experiments.neumann_expsum_20261025 import preconditioner
    def forbidden(*args,**kwargs):
        raise AssertionError('No preconditioner may be constructed in none mode')
    monkeypatch.setattr(solver,'CappedExponentialSum',forbidden)
    monkeypatch.setattr(preconditioner,'source_sinc_quadrature',forbidden)
    c=config(n=4,d=2,preconditioner='none',maxit=24)
    p=build(c['n'],c['d'],config=c)
    full=FullArithmetic(p,c); tt=TTArithmetic(p,c)
    assert full.multiplier is None and full.m(full.b) is full.b
    assert tt.M is None and tt.m(tt.b) is tt.b
    # z_j=v_j shares storage when M=I; it is not a second TT basis.
    assert stored_basis_bytes(tt,[tt.b],[tt.m(tt.b)])==tt.bytes(tt.b)
    assert stored_basis_bytes(full,[full.b],[full.m(full.b)])==full.bytes(full.b)
    matrix=np.column_stack([full.a(v) for v in np.eye(full.b.size)])
    reference=np.linalg.pinv(matrix)@full.b
    results=[]
    for method in ('dgmres','tt_dgmres','tt_sdgmres'):
        result=solve(p,method,c); results.append(result)
        info=result['summary']; pc=info['statistics']['preconditioner']
        assert info['actual_accuracy_target_met'],info
        assert info['preconditioner']=='none' and pc['mode']=='none'
        assert pc['calls']==0 and not pc['enabled']
        solution=result['solution'] if method=='dgmres' else dense(result['solution'])
        np.testing.assert_allclose(solution,reference,rtol=2e-5,atol=2e-7)
        eta=full.evaluate(solution)['backward_error']
        np.testing.assert_allclose(eta,info['final_metrics']['backward_error'],rtol=2e-5,atol=1e-14)
        assert info['A_actions']==1+info['iterations']*(2 if method=='tt_sdgmres' else 1)
    assert any(r.get('residual_model')=='Hessenberg_product' for r in results[1]['history'])
    assert all(r.get('residual_model')=='direct_S_A_squared_V' for r in results[2]['history'][1:])
    np.testing.assert_allclose(results[0]['solution'],dense(results[1]['solution']),atol=1e-8,rtol=1e-6)


def test_stta_is_used_for_solution_and_only_latest_tt_basis_is_kept(tmp_path):
    c=config(n=4,d=2,preconditioner='none',maxit=24,solution_recovery='stta',
             stta_rank=8,stta_cache_mib=0,_stta_spill_dir=str(tmp_path))
    p=build(4,2,config=c)
    result=solve(p,'tt_sdgmres',c)
    info=result['summary']; stream=info['statistics']['solution_recovery']
    assert info['actual_accuracy_target_met'],info
    assert info['stta_enabled'] and info['incomplete_orthogonalization_window']==1
    assert stream['captures']==info['iterations']==stream['recoveries']
    assert stream['spilled_count']==stream['captures']>0
    assert stream['disk_bytes_read']>0
    assert all(row['retained_tt_basis_count']==1 for row in result['history'][1:])
    assert all(row['solution_recovery']=='STTA' for row in result['history'][1:])
    assert max(result['solution'].ranks)<=9  # Exact nullspace projection may add one rank.
    assert not list(tmp_path.glob('tt-stta-*'))


def test_explicit_legacy_recovery_remains_available():
    c=config(n=4,d=2,preconditioner='none',maxit=3,target=1e-14,solution_recovery='deterministic')
    result=solve(build(4,2,config=c),'tt_sdgmres',c)
    assert not result['summary']['stta_enabled']
    assert result['summary']['incomplete_orthogonalization_window']==1
    assert all(row['stta_captures']==0 for row in result['history'][1:])


def test_stta_recovery_removes_injected_nullspace_component(monkeypatch):
    c=config(n=4,d=2,preconditioner='none',solution_recovery='stta',stta_rank=8)
    p=build(4,2,config=c)
    engine=TTArithmetic(p,c,method='tt_sdgmres')
    try:
        # A*b lies in range(A); an injected constant mode must disappear without
        # changing its image under A, including for a non-unit q representation.
        clean=engine.a(p['b'])
        p['q']=p['q'].scaled(2.)
        contaminated=core.ttn_linear_combination([clean,p['q']],[1.,.25])
        monkeypatch.setattr(engine.stream,'recover',lambda weights,eps: contaminated)
        actual=engine.combine([], [1.])
        expected=dense(contaminated)
        q=dense(p['q'])
        expected=expected-q*(q@expected)/(q@q)
        np.testing.assert_allclose(dense(actual),expected,rtol=2e-12,atol=2e-14)
        np.testing.assert_allclose(dense(engine.a(actual)),dense(engine.a(contaminated)),
                                   rtol=2e-12,atol=2e-14)
        assert abs(engine.inner(p['q'],actual))<1e-12*engine.norm(actual)
        assert engine.solution_projection['calls']==1
        assert engine.solution_projection['reserved_rank_rounds']==0
        assert max(actual.ranks)<=c['rank_cap']
    finally:
        engine.stream.close()


def test_stta_nullspace_projection_reserves_rank_at_cap_two(monkeypatch):
    c=config(n=4,d=2,preconditioner='none',solution_recovery='stta',
             stta_rank=2,rank_cap=2)
    p=build(4,2,config=c)
    engine=TTArithmetic(p,c,method='tt_sdgmres')
    try:
        f=torch.arange(1.,5.,dtype=torch.float64)
        f=f/torch.linalg.vector_norm(f)
        nonzero_mean=core.TTN([f.reshape(1,4,1).clone() for _ in range(2)])
        recovered=core.ttn_linear_combination([nonzero_mean,p['q']],[1.,.2])
        assert max(recovered.ranks)==2
        monkeypatch.setattr(engine.stream,'recover',lambda weights,eps: recovered)
        actual=engine.combine([], [1.])
        assert max(actual.ranks)<=2
        assert engine.solution_projection['reserved_rank_rounds']==1
        assert engine.solution_projection['calls']==1
        assert abs(engine.inner(p['q'],actual))/engine.norm(actual)<1e-12
        assert np.isfinite(dense(actual)).all()
    finally:
        engine.stream.close()


def test_stta_cap_one_does_not_accept_small_residual_with_nullspace_leak(monkeypatch):
    from .streamed_solution import StreamingSolution
    c=config(n=4,d=2,preconditioner='none',solution_recovery='stta',
             stta_rank=1,rank_cap=1,maxit=1,target=1e-8)
    p=build(4,2,config=c)
    arithmetic=TTArithmetic(p,c)
    f=torch.arange(1.,5.,dtype=torch.float64)
    f=f/torch.linalg.vector_norm(f)
    # This rank-one tensor solves the transformed system exactly but has nonzero
    # mean. Its Drazin solution is Q*x, which generally needs TT rank two.
    contaminated=core.TTN([f.reshape(1,4,1).clone() for _ in range(2)])
    p['b']=core.ttn_linear_combination([arithmetic.a(contaminated),p['q']],[1.,.1])
    monkeypatch.setattr(StreamingSolution,'recover',lambda self,weights,eps: contaminated)
    result=solve(p,'tt_sdgmres',c)
    info=result['summary']
    assert info['final_metrics']['backward_error']<c['target'],info
    assert info['final_metrics']['relative_generalized_nullspace_component']>.1
    assert not info['actual_accuracy_target_met']
    assert info['status']!='actual_target_met'
    assert max(result['solution'].ranks)==1
    assert not result['history'][-1]['actual_target_met']
    assert info['statistics']['solution_nullspace_projection']['calls']==0
