import numpy as np
import pytest
from .test_solver import config,dense
from .fused_otts_round import FusedOTTSRounder,Term
from .solver import solve,FullArithmetic,TTArithmetic
from experiments.five_case_comparison_20261023.backend import core,torch,make_sketch
from experiments.neumann_large_pc_20261029.tt_problem import build,action,channels,fused_image


def small(**kwargs):
    c=config(n=4,d=3,preconditioner='none',maxit=32,rows=128,max_seconds=90)
    c.update(kwargs); return c


def test_implicit_matvec_and_weighted_sum_match_dense_without_assembly(monkeypatch):
    c=small(); p=build(4,3,config=c); full=FullArithmetic(p,c)
    x=p['b']; y=action(x,p['scale'],c)
    expected=full.a(full.b); combined=.7*dense(x)-1.4*dense(y)
    def forbidden(*a,**kw): raise AssertionError('Formal block sum assembly is forbidden')
    monkeypatch.setattr(core,'ttn_linear_combination',forbidden)
    f=FusedOTTSRounder(c,120)
    out=f.matvec(x,p['scale'],1e-10)
    np.testing.assert_allclose(dense(out),expected,atol=1e-11,rtol=1e-8)
    out=f.sum_round([x,y],[.7,-1.4],1e-10)
    np.testing.assert_allclose(dense(out),combined,atol=1e-11,rtol=1e-8)
    assert f.stats['product_core_assemblies']==0 and f.stats['formal_sum_assemblies']==0


def test_matvec_and_identity_suffix_samples_use_same_map():
    c=small(); p=build(4,3,config=c); f=FusedOTTSRounder(c,14)
    x=p['b']; ax=action(x,p['scale'],c)
    for start in (1,2):
        S=make_sketch(x.shape[start:],16,77,2)
        lhs=f._suffix(Term(x,1.,p['scale']),start,S,16)
        rhs=f._suffix(Term(ax),start,S,16)
        np.testing.assert_allclose(lhs.numpy(),rhs.numpy(),atol=2e-14,rtol=1e-12)


def test_direct_two_layer_outer_sketch_matches_materialized_oracle():
    c=small(); p=build(4,3,config=c); S=make_sketch(p['shape'],64,91,4)
    a2=action(action(p['b'],p['scale'],c),p['scale'],c)
    got=fused_image(S,p['b'],p['scale'],channels(3,2,False),c)
    np.testing.assert_allclose(got.numpy(),S.apply(a2).numpy(),atol=2e-14,rtol=1e-11)


def test_fused_solver_drazin_and_no_stta_no_iteration_action(monkeypatch):
    from .streamed_solution import StreamingSolution
    def forbidden(*a,**kw): raise AssertionError('STTA/assembled iteration action must not be called')
    monkeypatch.setattr(StreamingSolution,'__init__',forbidden)
    monkeypatch.setattr(TTArithmetic,'a',forbidden)
    c=small(d=2); p=build(4,2,config=c)
    r=solve(p,'tt_sdgmres_fused',c); s=r['summary']
    assert s['failure'] is None,s
    assert s['actual_accuracy_target_met'],s
    assert not s['restarting'] and not s['stta_enabled'] and s['incomplete_orthogonalization_window']==1
    full=FullArithmetic(p,c); A=np.column_stack([full.a(e) for e in np.eye(16)])
    np.testing.assert_allclose(dense(r['solution']),np.linalg.pinv(A)@full.b,atol=2e-7,rtol=2e-5)
    assert r['history'][0]['algorithm_seconds']==0
    np.testing.assert_allclose(s['final_metrics']['backward_error'],full.evaluate(dense(r['solution']))['backward_error'],atol=2e-14)


def test_cap_and_random_seed_reproducibility():
    c=small(rank_cap=2); p=build(4,3,config=c)
    f=FusedOTTSRounder(c,12); g=FusedOTTSRounder(c,12)
    a=f.matvec(p['b'],p['scale'],1e-12); b=g.matvec(p['b'],p['scale'],1e-12)
    np.testing.assert_array_equal(dense(a),dense(b))
    assert max(a.ranks)<=2 and f.last_info['forced_rank_cap']
    z=f.sum_round([a,a],[1.,-1.],1e-12)
    assert np.linalg.norm(dense(z))==0


def test_fused_d3_solver_convergence():
    c=small(); result=solve(build(4,3,config=c),'tt_sdgmres_fused',c)
    assert result['summary']['actual_accuracy_target_met'],result['summary']


def test_deferred_fused_recovery_keeps_true_checks_at_endpoints():
    c=small(actual_check_every=0,maxit=5,target=1e-20)
    p=build(4,3,config=c); result=solve(p,'tt_sdgmres_fused',c); s=result['summary']
    assert s['failure'] is None,s
    assert s['solution_recoveries']==1 and s['actual_error_evaluations']==2
    assert s['iterations']==s['returned_solution_iteration']==5
    assert s['final_iteration_verified']
    unchecked=result['history'][1:-1]
    assert unchecked and all(h['backward_error'] is None and h['rank'] is None for h in unchecked)
    assert all(not h['actual_error_evaluated'] and h['model_relative_residual']>0 for h in unchecked)
    full=FullArithmetic(p,c)
    np.testing.assert_allclose(s['final_metrics']['backward_error'],
        full.evaluate(dense(result['solution']))['backward_error'],atol=2e-14)


def test_deferred_fused_still_validates_drazin_convergence():
    c=small(d=2,actual_check_every=0)
    p=build(4,2,config=c); result=solve(p,'tt_sdgmres_fused',c); s=result['summary']
    assert s['actual_accuracy_target_met'] and s['final_iteration_verified'],s
    full=FullArithmetic(p,c); A=np.column_stack([full.a(e) for e in np.eye(16)])
    np.testing.assert_allclose(dense(result['solution']),np.linalg.pinv(A)@full.b,atol=2e-7,rtol=2e-5)
    assert s['solution_recoveries']<s['iterations']


def test_deferred_fused_rejects_false_projected_convergence():
    c=small(actual_check_every=0,maxit=5,target=1e-20,
            sketch_check_tolerance=1e6,actual_check_retry_steps=3)
    result=solve(build(4,3,config=c),'tt_sdgmres_fused',c)
    checked=[h['iteration'] for h in result['history'] if h['actual_error_evaluated']]
    assert checked==[0,1,4,5]
    assert not result['summary']['actual_accuracy_target_met']


def test_fused_initial_failure_does_not_claim_endpoint_verification(monkeypatch):
    from . import fused_solver
    def unavailable(*args,**kwargs): raise MemoryError('Simulated allocation failure')
    monkeypatch.setattr(fused_solver,'TTArithmetic',unavailable)
    c=small(actual_check_every=0)
    result=solve(build(4,3,config=c),'tt_sdgmres_fused',c)
    assert result['summary']['status']=='resource_limit'
    assert result['summary']['final_metrics'] is None
    assert not result['summary']['final_iteration_verified']
