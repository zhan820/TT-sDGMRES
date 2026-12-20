"""Small dense references are restricted to these algebraic verification tests."""
import json, tempfile
from pathlib import Path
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
    # A rebase must preserve the exact new affine LS residual identity.
    rng=np.random.default_rng(8);V=rng.normal(size=(16,5));S=rng.normal(size=(25,16))
    b=p['b'].dense().numpy().reshape(-1);anchor=y.dense().numpy().reshape(-1)
    W=S@A@A@V;g=S@A@(b-A@anchor)
    coef=np.linalg.lstsq(W,g,rcond=None)[0]
    direct=S@A@(b-A@(anchor+V@coef))
    assert np.linalg.norm(direct-(g-W@coef))<1e-13
    results.append(dict(test='corrected_anchor_fresh_rhs_identity',passed=True))
    return results


def common_rank_one(factors):
    return core.TTN([torch.as_tensor(f,dtype=torch.float64).reshape(1,-1,1) for f in factors])


if __name__=='__main__':
    answer=run_tests()
    dest=Path(__file__).resolve().parents[2]/'output/experiments/tt_m7_comparison_20261114'
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'verification.json').write_text(json.dumps(answer,indent=2),encoding='utf-8')
    print(json.dumps(answer,indent=2))
