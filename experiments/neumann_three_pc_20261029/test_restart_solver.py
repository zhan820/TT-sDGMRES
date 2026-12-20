import numpy as np
import pytest
from .test_solver import config,dense
from .solver import solve,FullArithmetic
from .restart_solver import validate_restart_config,DEFAULTS,tune_next
from .restart_ttstack import gaussian_stack,seed_for,whitener_from_gram,prefix_score
from experiments.neumann_large_pc_20261029.tt_problem import build,fused_image,channels


def small(**kwargs):
    c=config(n=4,d=2,preconditioner='none',maxit=48,max_seconds=60,
        restart_length=8,restart_max_cycles=6,restart_adaptive='fixed',
        restart_initial_r=2,restart_initial_p=16,restart_pilot_budget_fraction=0.)
    c.update(kwargs); return c


def test_gaussian_fused_matches_explicit_small_matrix_and_is_not_otts():
    c=small(); p=build(4,2,config=c); full=FullArithmetic(p,c)
    S=gaussian_stack(p['shape'],2,8,123,c)
    assert S.metadata['distribution']=='Gaussian_TTStack'
    assert S.metadata['core_variance']==.5
    a=full.a(full.b)
    from experiments.five_case_comparison_20261023.backend import core,torch
    # Tiny dense tensor converted by explicit SVD solely for the oracle.
    U,s,V=np.linalg.svd(a.reshape(4,4),full_matrices=False)
    at=core.TTN([torch.from_numpy(U.reshape(1,4,4)),torch.from_numpy((s[:,None]*V).reshape(4,4,1))])
    expected=S.apply(at).numpy()
    got=fused_image(S,p['b'],p['scale'],channels(2,1),c).numpy()
    np.testing.assert_allclose(got,expected,atol=1e-14)


def test_restart_drazin_oracle_and_no_stta(monkeypatch):
    from .streamed_solution import StreamingSolution
    def forbidden(*a,**kw): raise AssertionError('Restart method may not construct STTA')
    monkeypatch.setattr(StreamingSolution,'__init__',forbidden)
    c=small(solution_recovery='stta'); p=build(4,2,config=c)
    result=solve(p,'tt_sdgmres_restart',c); s=result['summary']
    assert s['actual_accuracy_target_met'],s
    assert s['restarting'] and not s['stta_enabled'] and not s['whitening']
    assert s['statistics']['rounding']['method']=='deterministic_TT_SVD'
    full=FullArithmetic(p,c)
    A=np.column_stack([full.a(e) for e in np.eye(16)])
    np.testing.assert_allclose(dense(result['solution']),np.linalg.pinv(A)@full.b,atol=2e-7,rtol=2e-5)
    np.testing.assert_allclose(s['final_metrics']['backward_error'],full.evaluate(dense(result['solution']))['backward_error'],atol=2e-14)
    assert result['history'][0]['algorithm_seconds']==0
    assert all(h.get('stta_captures',0)==0 for h in result['history'])


def test_multiple_cycles_fixed_map_within_cycle_fresh_between_cycles():
    c=small(maxit=12,restart_length=2,restart_max_cycles=6,target=1e-14)
    r=solve(build(4,2,config=c),'tt_sdgmres_restart',c)
    s=r['summary']; assert s['failure'] is None,s
    assert len(s['cycles'])>=2
    seeds=[]
    for cy in s['cycles']:
        rows=[h for h in r['history'] if h['cycle']==cy['cycle']]
        assert len({h['sketch_seed'] for h in rows})==1
        assert len({(h['sketch_r'],h['sketch_p']) for h in rows})==1
        seeds.append(cy['sketch_seed'])
        if cy['accepted']: assert cy['end_transformed_residual']<cy['start_transformed_residual']
        else: assert cy['end_transformed_residual']==cy['start_transformed_residual']
    assert len(seeds)==len(set(seeds))
    assert all(h.get('orthogonalization','ell_1')=='ell_1' for h in r['history'])


def test_seed_namespaces_and_squared_norm_probe_score():
    assert seed_for(3,1,1,4)!=seed_for(3,2,1,4)
    assert seed_for(3,1,1,4)==seed_for(3,1,1,4)
    H=np.array([[1.,.9],[.9,1.]])
    C=whitener_from_gram(H)
    np.testing.assert_allclose(C.T@H@C,np.eye(2),atol=1e-14)
    L=np.linalg.cholesky(H).T
    block=L.reshape(1,2,2)
    assert prefix_score(block,1,C)['epsilon_squared_norm']<1e-13
    with pytest.raises(FloatingPointError): whitener_from_gram(np.diag([1.,-.1]))


def test_cap_and_budget_do_not_imply_convergence():
    c=small(rank_cap=2,maxit=3,restart_length=2,target=1e-14)
    r=solve(build(4,2,config=c),'tt_sdgmres_restart',c)
    assert max(r['solution'].ranks)<=2
    assert all(h.get('rank',1)<=2 for h in r['history'])
    assert not r['summary']['actual_accuracy_target_met']


def test_invalid_restart_config_and_preconditioner_rejected():
    with pytest.raises(ValueError): validate_restart_config(dict(DEFAULTS,preconditioner='exponential_sum_right'))
    with pytest.raises(ValueError): validate_restart_config(dict(DEFAULTS,restart_initial_p=1))
    with pytest.raises(ValueError): validate_restart_config(dict(DEFAULTS,restart_length=True))
    with pytest.raises(ValueError): validate_restart_config(dict(DEFAULTS,restart_pilot_budget_fraction=-1))


def test_rejected_cycles_return_unchanged_solution_and_truthful_endpoint(monkeypatch):
    original=np.linalg.lstsq
    def wrong_step(*args,**kwargs):
        y,res,rank,s=original(*args,**kwargs)
        return -y,res,rank,s
    monkeypatch.setattr(np.linalg,'lstsq',wrong_step)
    c=small(restart_length=2,maxit=8,restart_max_rejections=2)
    result=solve(build(4,2,config=c),'tt_sdgmres_restart',c)
    s=result['summary']
    assert s['status']=='restart_rejected',s
    assert len(s['cycles'])==2 and all(not cy['accepted'] for cy in s['cycles'])
    np.testing.assert_allclose(dense(result['solution']),0,atol=0)
    assert result['history'][-1]['event']=='cycle_end'
    assert result['history'][-1]['backward_error']==s['final_metrics']['backward_error']
    assert s['final_metrics']['backward_error']==pytest.approx(1.)


def test_adaptive_probe_controller_uses_independent_pilots_and_logs_cost(monkeypatch):
    from . import restart_solver as rs
    from .solver import TTArithmetic
    c=validate_restart_config(small(restart_adaptive='adaptive_rp',restart_pilot_budget_fraction=1.,
        restart_pilot_seconds_max=5.,restart_p_max=16,restart_rows_max=64,restart_probe_tolerance=.99))
    p=build(4,2,config=c); e=TTArithmetic(p,c)
    original=rs.gaussian_stack; sampled=[]
    def recorded(shape,R,P,seed,cfg):
        sampled.append((R,seed)); return original(shape,R,P,seed,cfg)
    monkeypatch.setattr(rs,'gaussian_stack',recorded)
    r,p_,report=rs.tune_next(e,c,2,16,3,[p['b'],e.a(p['b'])],
        dict(geometry_error=0.,consistency=0.),10.,dict(setup=1e-6,apply=1e-6))
    assert report['seconds']>0 and report['empirical_only']
    assert report['retained_probe_dimension']==2
    scored=[entry for entry in report['candidates'] if 'score' in entry]
    assert scored and all(len(entry['replicates'])==2 for entry in scored)
    assert sampled and all(seed!=seed_for(c['seed'],1,3,R) for R,seed in sampled)
    assert r*p_>=2*(c['restart_length']+1) and r*p_<=c['restart_rows_max']
    assert report['next_r']==r and report['next_p']==p_


def test_residual_geometry_increases_p_only_when_consistent():
    from .solver import TTArithmetic
    c=validate_restart_config(small(restart_adaptive='adaptive_p'))
    p=build(4,2,config=c); e=TTArithmetic(p,c)
    _,nextp,report=tune_next(e,c,2,16,1,[],dict(geometry_error=.6,consistency=.01),1.,{})
    assert nextp==32 and report['reason']=='residual_geometry_rule'
    _,nextp,report=tune_next(e,c,2,16,1,[],dict(geometry_error=.6,consistency=.8),1.,{})
    assert nextp==16 and report['reason']=='reconstruction_consistency_risk_no_sketch_tuning'
