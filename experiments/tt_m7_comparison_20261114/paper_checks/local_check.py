"""Slabwise independent verification of A(b-Ax) on the local CPU."""
import math
import torch

def slab(x,i):
    w=x.cores[0][0,i,:]
    for core in x.cores[1:]:
        w=torch.tensordot(w,core,dims=([-1],[0]))
    return w.reshape(-1)

def stencil(L,i,get):
    n=L.shape[-1]
    x=get(i)
    y=x*L[0,i,i]
    if i>0: y.add_(get(i-1),alpha=float(L[0,i,i-1]))
    if i+1<n: y.add_(get(i+1),alpha=float(L[0,i,i+1]))
    for axis in range(1,len(L)):
        left=n**(axis-1)
        v=x.view(left,n,-1)
        z=y.view(left,n,-1)
        z.addcmul_(v,L[axis].diagonal().reshape(1,n,1))
        z[:,:-1].addcmul_(v[:,1:],L[axis].diagonal(1).reshape(1,n-1,1))
        z[:,1:].addcmul_(v[:,:-1],L[axis].diagonal(-1).reshape(1,n-1,1))
    return y

def slices_check(p,x):
    from functools import lru_cache
    L=p['local']
    @lru_cache(4)
    def X(i): return slab(x,i)
    @lru_cache(4)
    def B(i): return slab(p['b'],i)
    @lru_cache(4)
    def R(i): return B(i)-stencil(L,i,X)
    a=b=0.
    for i in range(len(L[0])):
        r=stencil(L,i,R)
        a+=float(r@r)
        s=stencil(L,i,B)
        b+=float(s@s)
    X.cache_clear()
    R.cache_clear()
    B.cache_clear()
    return math.sqrt(a/b)

def check_local(p):
    L=p['local']
    Ab=p['action'](p['b'])
    err=total=0.
    for i in (0,len(L[0])//2,len(L[0])-1):
        ref=stencil(L,i,lambda j:slab(p['b'],j))
        diff=slab(Ab,i)-ref
        err+=float(diff@diff)
        total+=float(ref@ref)
    assert err < 1e-20*total
    return dict(slab_relative=math.sqrt(err/total))
