"""Deferred diagnostics preserve actual final acceptance without hidden work."""
import pytest
import numpy as np

from .test_solver import config,dense
from .solver import solve,FullArithmetic,validate_actual_check_config
from experiments.neumann_large_pc_20261029.tt_problem import build,Evaluator


@pytest.mark.parametrize('method',['dgmres','tt_dgmres','tt_sdgmres','tt_sdgmres_kr_adaptive'])
def test_final_only_recovery_matches_actual_drazin_solution(method):
    c=config(n=4,d=2,preconditioner='none',maxit=24,actual_check_every=0,
             stta_rank=8,stta_oversampling=4)
    p=build(4,2,config=c)
    result=solve(p,method,c); info=result['summary']
    assert info['actual_accuracy_target_met'],info
    assert info['final_iteration_verified']
    assert 0<info['solution_recoveries']<info['iterations']
    assert info['actual_error_evaluations']==info['solution_recoveries']+1
    unchecked=[row for row in result['history'] if not row['actual_error_evaluated']]
    assert unchecked
    assert all(row['backward_error'] is None and row['rank'] is None for row in unchecked)
    assert result['history'][-1]['actual_error_evaluated']
    full=FullArithmetic(p,c)
    actual=result['solution'] if method=='dgmres' else dense(result['solution'])
    A=np.column_stack([full.a(e) for e in np.eye(16)])
    np.testing.assert_allclose(actual,np.linalg.pinv(A)@full.b,atol=2e-7,rtol=2e-5)
    np.testing.assert_allclose(info['final_metrics']['backward_error'],
                               full.evaluate(actual)['backward_error'],atol=2e-14)


@pytest.mark.parametrize('method',['tt_dgmres','tt_sdgmres','tt_sdgmres_kr_adaptive'])
def test_iteration_limit_recovers_latest_candidate_once(method):
    c=config(n=4,d=3,preconditioner='none',maxit=3,target=1e-30,
             actual_check_every=0,sketch_check_tolerance=1e-30)
    result=solve(build(4,3,config=c),method,c); info=result['summary']
    assert info['status']=='iteration_limit',info
    assert info['solution_recoveries']==1
    assert info['actual_error_evaluations']==2
    assert info['returned_correction_dimension']==3
    assert info['returned_solution_iteration']==info['iterations']
    assert info['final_iteration_verified']


def test_false_sketched_convergence_is_checked_sparsely_and_never_accepted(monkeypatch):
    original=Evaluator.__call__
    def nonconverged(self,x):
        values=original(self,x)
        values['backward_error']=1.
        return values
    monkeypatch.setattr(Evaluator,'__call__',nonconverged)
    c=config(n=4,d=3,preconditioner='none',maxit=7,actual_check_every=0,
             sketch_check_tolerance=2.,actual_check_retry_steps=3)
    result=solve(build(4,3,config=c),'tt_sdgmres',c); info=result['summary']
    checks=[row['iteration'] for row in result['history'] if row['actual_error_evaluated']]
    assert checks==[0,1,4,7]
    assert not info['actual_accuracy_target_met']
    assert info['status']=='iteration_limit'


def test_time_limit_after_unchecked_step_still_recovers_it():
    c=config(n=4,d=3,preconditioner='none',maxit=10,target=1e-30,
             actual_check_every=0,max_seconds=90)
    p=build(4,3,config=c)
    # The hook changes the copied configuration only indirectly, by a clock
    # advance supplied through a controlled solver timer below.
    from . import solver
    original=solver.time.perf_counter
    import unittest.mock
    offset=[0.]
    def clock(): return original()+offset[0]
    def hook(row):
        if row['iteration']==2 and not row['actual_error_evaluated']:
            offset[0]=100.
    with unittest.mock.patch.object(solver.time,'perf_counter',clock):
        result=solve(p,'tt_sdgmres',c,hook)
    info=result['summary']
    assert info['status']=='time_limit',info
    assert info['iterations']==info['returned_solution_iteration']==2
    assert info['solution_recoveries']==1
    assert info['final_iteration_verified']
    assert result['history'][-1]['event']=='final_validation'
    assert result['history'][-1]['actual_error_evaluated']


@pytest.mark.parametrize('key,value',[
    ('actual_check_every',-1),('actual_check_every',True),
    ('actual_check_retry_steps',0),('actual_check_retry_steps',2.5),
    ('sketch_check_tolerance',float('nan')),('sketch_check_tolerance',0.)])
def test_invalid_schedule_rejected(key,value):
    with pytest.raises(ValueError,match=key):
        validate_actual_check_config(dict(target=1e-8,**{key:value}))


@pytest.mark.parametrize('method',[
    'dgmres','tt_dgmres','tt_sdgmres','tt_sdgmres_kr_adaptive','tt_sdgmres_fused'])
def test_strict_arnoldi_budget_verifies_last_step_once(method):
    c=config(n=4,d=3,preconditioner='none',maxit=5,maxit_semantics='arnoldi_steps',
             target=1e-30,actual_check_every=0,sketch_check_tolerance=1e-30,
             stta_rank=16,stta_oversampling=8)
    p=build(4,3,config=c)
    result=solve(p,method,c); info=result['summary']
    assert info['status']=='iteration_limit',info
    assert info['iterations']==info['returned_solution_iteration']==5
    assert info['solution_recoveries']==1 and info['actual_error_evaluations']==2
    assert info['final_iteration_verified']
    assert max(row['iteration'] for row in result['history'])==5
    unchecked=[row for row in result['history'] if 0<row['iteration']<5]
    assert unchecked and all(row['backward_error'] is None for row in unchecked)
    assert all(not row['actual_error_evaluated'] for row in unchecked)
    assert result['history'][-1]['actual_error_evaluated']
    if method in ('dgmres','tt_dgmres'):
        assert info['returned_correction_dimension']==4
        assert info['maxit_semantics']=='arnoldi_steps'
    if method=='tt_sdgmres':
        assert info['stta_enabled']
        assert result['history'][-1]['stta_captures']==5
    full=FullArithmetic(p,c)
    value=result['solution'] if method=='dgmres' else dense(result['solution'])
    np.testing.assert_allclose(info['final_metrics']['backward_error'],
                               full.evaluate(value)['backward_error'],atol=2e-14)


def test_invalid_maxit_semantics_rejected():
    with pytest.raises(ValueError,match='maxit_semantics'):
        validate_actual_check_config(dict(target=1e-8,maxit_semantics='arbitrary'))
