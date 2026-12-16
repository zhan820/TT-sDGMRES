"""Separable exponential sum for the two original nonsymmetric index-one problems."""
import math, time
import numpy as np
import torch
import scipy.linalg as la
from scipy.optimize import nnls
from engine import core, stable_norm, _stamp
from suite_models import power_mpo, apply_mpo, _product, _rates, _gauss

def model(name,n,d,device):
    if name=='markov':
        # Existing coupled failure chain. Preserve its local rate seed, gamma and cost.
        from chain_models import Problem
        ref=Problem('markov',n,d,seed=20261121)
        blocks=-np.stack(ref.locals)
        op=tuple(g.to(device) for g in ref.op)
        b=core.TTN([g.to(device) for g in ref.b.cores])
        op2=tuple(torch.einsum('aijb,cjke->acikbe',w,w).reshape(
            w.shape[0]**2,n,n,w.shape[3]**2) for w in op)
    elif name=='convection':
        blocks=np.stack([_rates(n,.1*n*n,.1*n*n+v*n) for v in np.linspace(.5,1.,d)])
        b=_product([torch.as_tensor(_gauss(n,.35),device=device)]*d)
        loc=torch.as_tensor(blocks,device=device)
        op,op2=power_mpo(loc,1),power_mpo(loc,2)
    else:
        raise KeyError(name)
    powers={1:op,2:op2}
    return dict(name=name,shape=(n,)*d,b=b,local=blocks,powers=powers,index=1,
                action=lambda v:apply_mpo(op,v),power=lambda v,p:apply_mpo(powers[p],v))

def spectral(block):
    p=np.r_[1.,np.cumprod(np.diag(block,1)/np.diag(block,-1))]
    p/=p.sum()
    h=np.sqrt(p)
    e,U=la.eigh(block*h[:,None]/h[None,:])
    assert abs(e[0])<1e-10 and e[1]>0
    e[0]=0.
    return e,U/h[:,None],U.T*h,p

def fit_exp(local):
    # Fit x^2 f(x) to 1 on the positive spectrum of the independent sum.
    dec=[spectral(g) for g in local]
    lo=min(s[0][1] for s in dec)
    hi=sum(s[0][-1] for s in dec)
    nodes=np.geomspace(.32/hi,9.5/lo,17)
    grid=np.geomspace(lo,hi,1025)
    D=(grid[:,None]*nodes)**2*np.exp(-grid[:,None]*nodes)
    w=nnls(D,np.ones(len(grid)))[0]*nodes**2
    nodes,w=nodes[w>0],w[w>0]
    grid=np.geomspace(lo,hi,8193)
    err=float(np.max(np.abs((grid**2)*(np.exp(-grid[:,None]*nodes)@w)-1)))
    assert 0<=err<.1
    fs=[]
    for e,R,L,p in dec:
        a=(R[None,:,:]*np.exp(-nodes[:,None,None]*e))@L
        assert np.amax(abs(a.sum(axis=-1)-1))<1e-10
        fs.append(a)
    return np.stack(fs),w,dict(nodes=nodes.tolist(),weights=w.tolist(),interval=[float(lo),float(hi)],
                               max_grid_error=err)

def prepare(p,cfg,factory):
    t=_stamp()
    maps,weights,meta=fit_exp(p['local'])
    maps=torch.as_tensor(maps,device=p['b'].device)
    rr=factory(cfg['seed']+271828,cfg['rank_cap'])
    rr.history=cfg['history']
    rr.stats.update(forced_splits=0,forced_calls=0,at_limit_calls=0)
    meta.update(pc_setup_s=_stamp()-t,pc_apply_s=0.,pc_applications=0,pc_ranks=[])
    def clean(x):
        x=core.ttn_round(x,1.e-11)
        if max(x.ranks)>cfg['rank_cap']:
            raise RuntimeError('preconditioner exceeded rank budget')
        return x
    def apply(x):
        t=_stamp()
        # Remove redundant ranks before batching the heat kernels.
        x=clean(x)
        c=[torch.einsum('kij,ajb->kaib',m,g).contiguous() for m,g in zip(maps,x.cores)]
        parts=[core.TTN([g[j] for g in c]) for j in range(len(weights))]
        y=rr.sum_round(parts,weights.tolist(),1.e-10)
        y=clean(p['action'](clean(y)))
        meta['pc_apply_s']+=_stamp()-t
        meta['pc_applications']+=1
        meta['pc_ranks'].append(list(y.ranks))
        return y
    meta['pc_round_stats']=rr.stats
    return apply,meta

def inspect_solution(p,x,small):
    sub=lambda a,b:core.ttn_axpy(a,b,-1.,eps=None)
    b=p['b']; g=p['action'](b)
    val=stable_norm(sub(g,p['power'](x,2)))/stable_norm(g)
    res=dict(audit_rel=val,null_rel=None,centered_rel=None)
    n,d=p['shape'][0],len(p['shape'])
    if p['name']=='convection':
        pi=_product([torch.as_tensor(spectral(M)[3],device=x.device) for M in p['local']])
        one=_product([torch.ones(n,device=x.device)]*d)
        center=core.ttn_axpy(b,one,-float(core.ttn_inner(pi,b)),eps=None)
        res.update(centered_rel=stable_norm(sub(center,p['action'](x)))/stable_norm(center),
                   null_rel=abs(float(core.ttn_inner(pi,x)))*math.sqrt(n**d)/stable_norm(x))
    if small:
        from suite_models import _dense
        N=n**d
        assert N<=1024 and x.device.type=='cpu'
        I=np.eye(n)
        def prod(lst):
            import functools
            return functools.reduce(np.kron,lst)
        A=sum(prod([I]*i+[h]+[I]*(d-i-1)) for i,h in enumerate(p['local']))
        if p['name']=='markov':
            F,C=I.copy()*0,I.copy()*0
            F[-2,-2]=C[-2,-1]=1
            for i in range(d-1):
                A+=.1*prod([I]*i+[np.kron(F,F)-np.kron(C,C)]+[I]*(d-2-i))
        pi=la.solve(A.T+np.ones_like(A)/N,np.ones(N)/N)
        J=np.ones((N,1))*pi[None,:]
        rhs=_dense(b).numpy()
        sol=la.solve(A+J,rhs-J@rhs)
        vec=_dense(x).numpy()
        np.testing.assert_allclose(A@rhs,_dense(g).numpy(),atol=1e-11)
        np.testing.assert_allclose((A@A)@vec,_dense(p['power'](x,2)).numpy(),atol=1e-10)
        res.update(dense_rel=la.norm(A@(rhs-A@vec))/la.norm(A@rhs),
                   centered_rel=la.norm(rhs-J@rhs-A@vec)/la.norm(rhs-J@rhs),
                   null_rel=la.norm(J@vec)/la.norm(vec),solution_rel=la.norm(vec-sol)/la.norm(sol))
    return res
