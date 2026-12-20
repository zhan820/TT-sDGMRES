"""Small dense references are restricted to these algebraic verification tests."""
import json, tempfile
from pathlib import Path
from unittest.mock import patch
from engine import core,torch,make_problem,operator_audit,M7Action,stable_norm,solve
import numpy as np


def run_tests():
    results=[]
    p=make_problem(4,2,102)
    info=operator_audit(p)
    assert info['index']==1 and info['null_action_norm']<1e-14
    # Full 16-dimensional matrix only in this independent tiny test.
    L=np.diag([1.,2.,2.,1.])+np.diag([-1.]*3,1)+np.diag([-1.]*3,-1)
    A=(np.kron(L,np.eye(4))+np.kron(np.eye(4),L))/8
    xd=p['reference'].dense().numpy().reshape(-1)
    assert np.linalg.norm(p['action'](p['reference']).dense().numpy().reshape(-1)-A@xd)<1e-14
    results.append(dict(test='MPO_action_and_index',passed=True))
    # A tensor composed of one positive eigenmode and the null mode has a
    # two-dimensional invariant Krylov space; a sign action must remove null.
    grid=np.arange(4)+.5
    e=np.cos(np.pi*grid/4)*np.sqrt(.5)
    q=np.ones(4)/2
    positive=common_rank_one([e,q])
    contaminated=core.ttn_axpy(positive,p['constant'],.2,eps=None)
    m7=M7Action(p['action'],p['gap']/2,max_dim=4,eps=1e-11,rank_cap=32)
    y=m7(contaminated)
    error=stable_norm(core.ttn_axpy(y,positive,-1.,eps=None))
    assert error<1e-8,(error,m7.logs)
    results.append(dict(test='sign_action_removes_known_null_component',passed=True,error=error,
                        function_log=m7.logs))
    # No sign action is defined on the splitting line. Never accept sign(0).
    boundary=M7Action(lambda z:z.scaled(.5),.5,max_dim=1,eps=1e-11,rank_cap=32)
    with np.testing.assert_raises_regex(ArithmeticError,'separation line'):
        boundary(positive)
    assert boundary.calls==1 and boundary.logs[0]['status']=='failed'
    results.append(dict(test='ritz_on_separation_line_rejected',passed=True))
    # A rebase must preserve the exact new affine LS residual identity.
    rng=np.random.default_rng(8);V=rng.normal(size=(16,5));S=rng.normal(size=(25,16))
    b=p['b'].dense().numpy().reshape(-1);anchor=y.dense().numpy().reshape(-1)
    W=S@A@A@V;g=S@A@(b-A@anchor)
    coef=np.linalg.lstsq(W,g,rcond=None)[0]
    direct=S@A@(b-A@(anchor+V@coef))
    assert np.linalg.norm(direct-(g-W@coef))<1e-13
    results.append(dict(test='corrected_anchor_fresh_rhs_identity',passed=True))
    check_schedule()
    results.append(dict(test='one_final_projection_and_residual_recheck',passed=True))
    return results


def check_schedule():
    p=make_problem(5,3,102)
    cfg=dict(rows=48,seeds=[20261114],rank_cap=64,round_eps=1e-8,
             function_round_eps=1e-10,function_seconds=30.,function_dim=4,
             tol=1e-24,maxit=11,seconds=60.,basis_bytes=8*1024**2)
    with tempfile.TemporaryDirectory() as tmp:
        def run(name,arm='m7_final',**options):
            out=Path(tmp)/name
            result=solve(p,dict(cfg,**options),arm,1,out)
            assert result['failure'] is None,result
            history=[json.loads(r) for r in (out/'history.jsonl').read_text().splitlines()]
            if arm=='m7_final':
                assert result['m7_calls']==1 and history[-1]['event']=='post_m7'
                assert all(row['m7_calls']==0 for row in history[:-1])
                assert history[-1]['iteration']==history[-2]['iteration']
                assert np.isclose(history[-1]['verified_true_residual'],
                                  history[-1]['true_transformed_residual'])
            return result,history

        plain,trace=run('plain','plain')
        final,history=run('final')
        assert plain['m7_calls']==0 and final['last_completed_iteration']==11
        assert [v['iteration'] for v in history]==[0,10,11,11]
        np.testing.assert_allclose([v['true_transformed_residual'] for v in trace],
                                   [v['true_transformed_residual'] for v in history[:-1]])
        legacy,trace=run('legacy','m7_every10')
        assert [v['iteration'] for v in trace if v['event']=='post_m7']==[10]
        assert run('at_checkpoint',maxit=10)[0]['last_completed_iteration']==10
        for name,options in [('time_limit',dict(seconds=0.)),('basis_storage_limit',dict(basis_bytes=1))]:
            result,history=run(name,**options)
            assert result['status']==name and history[-1]['iteration']==1
        with patch('engine.SketchSelectOrthogonalizer.__call__',return_value=(None,0.)):
            result,history=run('breakdown')
            assert result['status']=='basis_breakdown' and history[-1]['iteration']==1
        result,history=run('accepted',tol=.9)
        assert result['status']=='converged_transformed_residual'
        assert result['final_residual_passed'] and history[-1]['iteration']<10
        failed=solve(p,dict(cfg,function_seconds=0.),'m7_final',1,Path(tmp)/'failed')
        assert failed['status']=='failed' and failed['m7_calls']==1
        assert failed['failure']['phase']=='final_m7_action'
        assert failed['last_event']!='post_m7' and failed['final_residual_passed'] is None
        # A deliberately poor action must invalidate pre-projection convergence.
        def wrong_action(self,x):
            return actual(self,x).scaled(0.)
        actual=M7Action.__call__
        with patch.object(M7Action,'__call__',wrong_action):
            result,history=run('rejected',tol=.9)
            assert result['outer_status']=='converged_transformed_residual'
            assert result['status']=='final_residual_failed'
            assert np.isclose(history[-1]['verified_true_residual'],1.)


def common_rank_one(factors):
    return core.TTN([torch.as_tensor(f,dtype=torch.float64).reshape(1,-1,1) for f in factors])


if __name__=='__main__':
    answer=run_tests()
    print(json.dumps(answer,indent=2))
