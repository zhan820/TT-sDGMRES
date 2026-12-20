"""The fifth curve changes solution recovery while preserving fused Arnoldi."""
import numpy as np
import pytest
from .test_fused_otts import small
from .test_solver import dense
from .solver import solve, FullArithmetic, TTArithmetic
from .fused_otts_round import FusedOTTSRounder
from .streamed_solution import StreamingSolution
from experiments.neumann_large_pc_20261029.tt_problem import build


def test_fused_stta_uses_same_krylov_path_and_one_final_recovery(monkeypatch):
    c=small(maxit=5,target=1e-20,actual_check_every=0,maxit_semantics='arnoldi_steps')
    p=build(4,3,config=c)
    purple=solve(p,'tt_sdgmres_fused',c)
    original=FusedOTTSRounder.sum_round
    def short_sums_only(self,vectors,weights,eps):
        assert len(vectors)<=2,'The fifth method must not assemble its full solution by RTO'
        return original(self,vectors,weights,eps)
    monkeypatch.setattr(FusedOTTSRounder,'sum_round',short_sums_only)
    def forbidden(*args,**kwargs): raise AssertionError('Iteration must not assemble A*v')
    monkeypatch.setattr(TTArithmetic,'a',forbidden)
    fifth=solve(p,'tt_sdgmres_fused_stta',c);s=fifth['summary']
    assert s['failure'] is None,s
    assert s['iterations']==s['returned_solution_iteration']==5
    assert s['solution_recoveries']==1 and s['actual_error_evaluations']==2
    assert s['final_iteration_verified'] and s['stta_enabled']
    assert not s['restarting'] and s['incomplete_orthogonalization_window']==1
    np.testing.assert_array_equal([h['model_relative_residual'] for h in fifth['history']],
                                  [h['model_relative_residual'] for h in purple['history']])
    assert [h['basis_rank'] for h in fifth['history']]==[h['basis_rank'] for h in purple['history']]
    assert all(h['retained_tt_basis_count']==1 for h in fifth['history'][1:])
    assert [h['stta_captures'] for h in fifth['history'][1:]]==[1,2,3,4,5]
    stats=s['statistics']['solution_recovery']
    assert stats['captures']==5 and stats['recoveries']==1 and stats['closed']
    assert stats['resident_bytes_after_close']==0
    assert s['statistics']['update_rounding']=={}
    assert s['statistics']['rounding']['product_core_assemblies']==0
    assert s['statistics']['rounding']['formal_sum_assemblies']==0
    actual=FullArithmetic(p,c).evaluate(dense(fifth['solution']))['backward_error']
    np.testing.assert_allclose(s['final_metrics']['backward_error'],actual,atol=2e-14)


def test_fused_stta_converges_to_dense_drazin_oracle():
    c=small(d=2,actual_check_every=0)
    p=build(4,2,config=c);r=solve(p,'tt_sdgmres_fused_stta',c);s=r['summary']
    assert s['actual_accuracy_target_met'],s
    full=FullArithmetic(p,c);A=np.column_stack([full.a(e) for e in np.eye(16)])
    np.testing.assert_allclose(dense(r['solution']),np.linalg.pinv(A)@full.b,atol=2e-7,rtol=2e-5)
    assert s['final_metrics']['relative_generalized_nullspace_component']<=c['target']
    assert max(r['solution'].ranks)<=c['rank_cap']


def test_fused_stta_private_seed_reproducibility_and_cap():
    c=small(rank_cap=3,stta_rank=3,maxit=4,target=1e-20,actual_check_every=0)
    p=build(4,3,config=c)
    a=solve(p,'tt_sdgmres_fused_stta',c);b=solve(p,'tt_sdgmres_fused_stta',c)
    assert a['summary']['failure'] is None,a['summary']
    np.testing.assert_array_equal(dense(a['solution']),dense(b['solution']))
    assert max(a['solution'].ranks)<=3
    assert not a['summary']['actual_accuracy_target_met']


def test_fused_stta_closes_sample_storage_on_iteration_failure(monkeypatch):
    from . import fused_solver
    objects=[];original=StreamingSolution.__init__
    def tracked(self,*args,**kwargs):
        original(self,*args,**kwargs);objects.append(self)
    monkeypatch.setattr(StreamingSolution,'__init__',tracked)
    image=fused_solver.fused_image;calls=0
    def fail_after_capture(*args,**kwargs):
        nonlocal calls
        calls+=1
        if calls==2: raise RuntimeError('Simulated projected-column failure')
        return image(*args,**kwargs)
    monkeypatch.setattr(fused_solver,'fused_image',fail_after_capture)
    c=small(actual_check_every=0);r=solve(build(4,3,config=c),'tt_sdgmres_fused_stta',c)
    assert r['summary']['status']=='error'
    assert objects and objects[0]._closed and not objects[0].samples
    assert r['summary']['statistics']['solution_recovery']['closed']


def test_fused_stta_finalizes_latest_candidate_at_time_limit(monkeypatch):
    from . import fused_solver
    ticks=[0.]
    monkeypatch.setattr(fused_solver.time,'perf_counter',lambda:ticks[0])
    c=small(maxit=5,max_seconds=10,target=1e-20,actual_check_every=0)
    p=build(4,3,config=c)
    def stop_after_two(row):
        if row['iteration']==2 and row['event']=='iteration':ticks[0]=11.
    r=solve(p,'tt_sdgmres_fused_stta',c,hook=stop_after_two);s=r['summary']
    assert s['status']=='time_limit' and s['returned_solution_iteration']==2
    assert s['solution_recoveries']==1 and s['final_iteration_verified']
    assert r['history'][-1]['event']=='final_validation'
    assert s['statistics']['solution_recovery']['captures']==2
