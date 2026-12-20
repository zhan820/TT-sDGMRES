"""Small dense-oracle checks for the separate KR + adaptive-round curve."""
import pytest

from . import solver
from .test_solver import config,dense
from .adaptive_kr_round import PaperAdaptiveKRPRounder
from .streamed_solution import StreamingSolution
from experiments.neumann_large_pc_20261029.tt_problem import build,action,channels,fused_image
from experiments.five_case_comparison_20261023.backend import core,np,torch


def test_rank_one_fused_kr_adapter_preserves_gaussian_rows_and_operator_images():
    c=config(preconditioner='none',sketch_workspace_mib=1)
    p=build(4,3,config=c)
    sketch=solver.make_kr_sketch(p['shape'],73,1003,1024**2)
    assert sketch.blocks==73 and sketch.block_rank==1
    assert sketch.metadata['method']=='kr'
    assert not sketch.metadata['orthogonalized']
    assert all(a.data_ptr()==b.data_ptr() for a,b in zip(sketch.cores,sketch.factors))
    # Explicit Kronecker rows are a small test oracle only.
    matrix=torch.stack([torch.kron(torch.kron(sketch.factors[0][j],
        sketch.factors[1][j]),sketch.factors[2][j]) for j in range(sketch.rows)])*sketch.scale
    np.testing.assert_allclose(sketch.apply(p['b']).numpy(),matrix.numpy()@dense(p['b']),
                               rtol=2e-12,atol=2e-14)
    expected=p['b']
    for exponent in (1,2):
        expected=action(expected,p['scale'],c)
        image=fused_image(sketch,p['b'],p['scale'],channels(3,exponent),c)
        np.testing.assert_allclose(image.numpy(),sketch.apply(expected).numpy(),
                                   rtol=2e-12,atol=2e-14)


def test_new_curve_uses_kr_adaptive_fused_sum_and_matches_drazin_oracle(monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('The KR adaptive curve must not construct STTA')
    monkeypatch.setattr(StreamingSolution,'__init__',forbidden)
    # Shared run configuration can still select STTA for the original curve.
    c=config(n=4,d=2,preconditioner='none',maxit=24,rows=512,block_rank=4,
             solution_recovery='stta')
    p=build(4,2,config=c)
    full=solver.FullArithmetic(p,c)
    matrix=np.column_stack([full.a(v) for v in np.eye(full.b.size)])
    reference=np.linalg.pinv(matrix)@full.b
    result=solver.solve(p,'tt_sdgmres_kr_adaptive',c)
    info=result['summary']; stats=info['statistics']
    assert info['actual_accuracy_target_met'],info
    assert info['kr_adaptive_enabled'] and not info['stta_enabled']
    assert info['outer_sketch']['method']=='kr'
    assert info['outer_sketch']['rows']==512
    assert info['outer_sketch']['block_rank']==1
    assert stats['rounding']['method']=='paper_adaptive_KRP_RandOrth_with_final_SVD'
    assert stats['update_rounding']['method']==stats['rounding']['method']
    assert stats['update_rounding']['sum_calls']==info['iterations']
    assert stats['update_rounding']['max_summands']==info['iterations']
    assert not stats['solution_recovery']['formal_block_TT_sum']
    assert all(row['solution_recovery']=='paper_adaptive_KRP_fused_Sum_Round'
               and row['orthogonalization']=='ell_1' and row['stta_captures']==0
               for row in result['history'][1:])
    np.testing.assert_allclose(dense(result['solution']),reference,rtol=2e-5,atol=2e-7)
    oracle=full.evaluate(dense(result['solution']))
    np.testing.assert_allclose(oracle['backward_error'],info['final_metrics']['backward_error'],
                               rtol=2e-5,atol=2e-14)
    assert info['final_metrics']['relative_generalized_nullspace_component']<c['target']


def test_adaptive_solution_projection_reserves_rank_and_reports_it(monkeypatch):
    c=config(n=4,d=2,preconditioner='none',rank_cap=2)
    p=build(4,2,config=c)
    engine=solver.TTArithmetic(p,c,method='tt_sdgmres_kr_adaptive')
    f=torch.arange(1.,5.,dtype=torch.float64)
    f=f/torch.linalg.vector_norm(f)
    nonzero_mean=core.TTN([f.reshape(1,4,1).clone() for _ in range(2)])
    contaminated=core.ttn_linear_combination([nonzero_mean,p['q']],[1.,.2])
    monkeypatch.setattr(engine.update,'sum_round',lambda vectors,weights,eps: contaminated)
    actual=engine.combine([p['b']],[1.])
    assert isinstance(engine.rounder,PaperAdaptiveKRPRounder)
    assert isinstance(engine.update,PaperAdaptiveKRPRounder)
    assert engine.stream is None
    assert max(actual.ranks)<=2
    assert engine.solution_projection['reserved_rank_rounds']==1
    assert engine.solution_projection['calls']==1
    assert abs(engine.inner(p['q'],actual))/engine.norm(actual)<1e-12


def test_adaptive_cap_one_cannot_accept_a_nullspace_contaminated_solution(monkeypatch):
    c=config(n=4,d=2,preconditioner='none',rank_cap=1,maxit=1,target=1e-8)
    p=build(4,2,config=c)
    arithmetic=solver.TTArithmetic(p,c)
    f=torch.arange(1.,5.,dtype=torch.float64)
    f=f/torch.linalg.vector_norm(f)
    contaminated=core.TTN([f.reshape(1,4,1).clone() for _ in range(2)])
    p['b']=core.ttn_linear_combination([arithmetic.a(contaminated),p['q']],[1.,.1])
    original=solver.TTArithmetic.combine
    monkeypatch.setattr(solver.TTArithmetic,'combine',
        lambda self,z,y: contaminated if self.adaptive_kr else original(self,z,y))
    result=solver.solve(p,'tt_sdgmres_kr_adaptive',c)
    info=result['summary']
    assert info['failure'] is None,info
    assert info['final_metrics']['backward_error']<c['target']
    assert info['final_metrics']['relative_generalized_nullspace_component']>.1
    assert not info['actual_accuracy_target_met']
    assert not result['history'][-1]['actual_target_met']


@pytest.mark.parametrize('method,recovery',[('tt_dgmres','deterministic'),('tt_sdgmres','stta')])
def test_kr_controls_do_not_change_existing_numerical_paths(method,recovery):
    c=config(n=4,d=2,preconditioner='none',maxit=3,target=1e-14,
             solution_recovery=recovery,stta_rank=8)
    p=build(4,2,config=c)
    baseline=solver.solve(p,method,c)
    c.update(kr_initial_fraction=.75,kr_increment_fraction=.9,
             kr_validation_samples=31,kr_final_round_fraction=.8)
    unchanged=solver.solve(p,method,c)
    assert baseline['summary']['failure'] is None,baseline['summary']
    assert unchanged['summary']['failure'] is None,unchanged['summary']
    np.testing.assert_array_equal(dense(baseline['solution']),dense(unchanged['solution']))
    assert baseline['summary']['final_metrics']==unchanged['summary']['final_metrics']
