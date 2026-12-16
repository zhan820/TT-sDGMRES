"""Fixed product spaces for the four singular tensor benchmarks."""
import math
import torch
from engine import core, stable_norm
from product_space import _map, lift, _centers
from suite_models import apply_mpo, power_mpo


def _basis(h, b, width, extended):
    # Build tiny bases on CPU. Both copies are part of online setup.
    n = h.shape[0]
    q = h.new_full((n,1), 1/math.sqrt(n))
    symmetric=(b.ndim==1 and torch.allclose(b,b.flip(0),rtol=1.e-14,atol=1.e-14)
               and torch.equal(h,h.flip((0,1))))
    # Only singular local generators need shifting. H*1=0 in these cases.
    regular = h+q@q.T if float((h@q).norm()) <= 1.e-13*float(h.norm()) else h
    def append(y):
        nonlocal q
        if symmetric:
            y=(y+y.flip(0))*.5
        threshold = 3.e-13*float(y.norm())
        for _ in range(2):
            y = y-q@(q.T@y)
        if float(y.norm()) <= threshold:
            return None
        v = y/y.norm()
        q = torch.cat([q,v],1)
        return v
    if b.ndim==2:
        vectors,s,_=torch.linalg.svd(b,full_matrices=False)
        initial=[append(v[:,None]) for v in vectors[:,:int((s>s[0]*1.e-12).sum())].T]
    else:
        initial=[append(b.reshape(n,1))]
    initial=[x for x in initial if x is not None] or [q[:,:1]]
    f,g=initial.copy(),initial.copy()
    turn=0
    while q.shape[1]<min(width,n):
        inv=extended and turn%2==0
        pool=g if inv else f
        turn+=1
        if not pool:
            if not extended or not (g or f):
                break
            continue
        v=pool.pop(0)
        v=append(torch.linalg.solve(regular,v) if inv else h@v)
        if v is not None:
            pool.append(v)
    return q


def build_projection(p,arm):
    assert arm[0] in ('p','x')
    width=int(arm[1:])
    h,starts=p['local'],p['start']
    gate=p.get('gate')
    U=[]
    starts=[v.cpu() for v in _centers(p['b'])] if gate is not None else starts.cpu()
    for j,(l,b) in enumerate(zip(h.cpu(),starts)):
        u=torch.eye(l.shape[0],dtype=l.dtype) if gate is not None and j==0 else _basis(l,b,width,arm[0]=='x')
        U.append(u.to(h.device))
    orth=max(float(torch.linalg.matrix_norm(u.T@u-torch.eye(u.size(1),device=u.device,dtype=u.dtype))) for u in U)
    dims=tuple(u.size(1) for u in U)
    b0=_map([u.T for u in U],p['b'])
    error=stable_norm(core.ttn_axpy(p['b'],lift(U,b0),-1.,eps=None))/stable_norm(p['b'])
    if not max(error,orth)<1.e-10:
        raise ArithmeticError(('projection',error,orth,dims))
    local=[u.T@l@u for u,l in zip(U,h)]
    powers={a:power_mpo(local,a,gate) for a in {1,p['index'],p['index']+1}}
    def power(v,a):
        return v if not a else apply_mpo(powers[a],v)
    info=dict(width=width,reduced_dims=dims,reduced_N=math.prod(dims),
              orth_error=orth,rhs_error=error,projection_bytes=8*sum(u.numel() for u in U))
    reduced=dict(shape=dims,b=b0,operator_cores=powers[1],action=lambda v:power(v,1),
                 power=power,index=p['index'],metadata=dict(p['metadata'],shape=dims,N=math.prod(dims)),
                 local=local,gate=gate,powers=powers)
    return U,reduced,info
