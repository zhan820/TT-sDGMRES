"""Tiny CPU algebra check for overflow preconditioning. No full-size solver.
Run python -B check_overflow_preconditioning.py from this folder. Only 4**7
states and 20 directions. Full-vector arithmetic isolates the preconditioner
from TT truncation. Three paired Gaussian rowwise KR maps and, as a diagnostic,
exact least squares in each available search space. No speed claims.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import csv
import numpy as np
from scipy import sparse, linalg, optimize

n,d,kmax=4,7,20
shape=(n,)*d
N=n**d
lam=np.linspace(1.2,.7,d)
seed_list=(20261114,20261115,20261116)


def problem():
    ids=np.arange(N)
    states=np.array(np.unravel_index(ids,shape))
    b=(states[-1]==n-1).astype(float)
    a=sparse.csr_matrix((N,N))
    overflow=np.zeros(N)
    sites=[]
    for j in range(d):
        overflow+=lam[j]
        moves=np.where(states[j]<n-1,overflow,0.)
        deaths=(states[j]>0).astype(float)
        shift=n**(d-1-j)
        i=np.where(moves>0)[0]
        q=np.where(deaths>0)[0]
        a+=sparse.csr_matrix((np.r_[moves+deaths,-moves[i],-deaths[q]],
            (np.r_[ids,i,q],np.r_[ids,i+shift,q-shift])),(N,N))
        overflow-=moves
        h=-np.diag(np.full(n-1,lam[j]),1)-np.diag(np.ones(n-1),-1)
        sites.append(h-np.diag(h.sum(axis=1)))
    assert np.max(abs(a@np.ones(N)))<1.e-13
    return a,b,sites


def sketch(seed):
    rng=np.random.default_rng(seed+31)
    s=np.ones((480,1))/np.sqrt(480)
    for _ in shape:
        s=(s[:,:,None]*rng.normal(size=(480,1,n))).reshape(480,-1)
    return s


def exp_sum(sites,m):
    # Fit the relative approximation to 1/t**2 over all nonzero eigenvalues
    # of the independent-queue Kronecker sum. Only small local matrices.
    eig=[np.sort(linalg.eigvals(h).real) for h in sites]
    low,high=min(y[1] for y in eig),sum(y[-1] for y in eig)
    x=np.geomspace(low,high,128)
    times=np.geomspace(1/high,4/low,m)
    def defect(p):
        return x**2*(np.exp(-x[:,None]*np.exp(p[:m]))@np.exp(p[m:]))-1
    fit=optimize.least_squares(defect,np.log(np.r_[times,times**2]),bounds=(-20.,20.))
    assert fit.success
    ts,alpha=np.exp(fit.x[:m]),np.exp(fit.x[m:])
    terms=[(v,[linalg.expm(-t*h) for h in sites]) for t,v in zip(ts,alpha)]
    def apply(v):
        result=np.zeros_like(v)
        for w,ops in terms:
            t=v.reshape(shape)
            for h in ops:
                t=np.tensordot(t,h,axes=([0],[1]))
            result+=w*t.ravel()
        return result
    assert np.linalg.norm(apply(np.ones(N))-alpha.sum())<1.e-9
    return apply


def directions(A,b,kind,apply):
    # For the exponential case u=Cv, z=A u, w=A z. Starting vector B b
    # with B=A**2 C, so the initial vector belongs to range(A).
    v=A@(A@apply(b)) if kind.startswith('exp') else A@b
    v/=np.linalg.norm(v)
    cols=[]
    for _ in range(kmax):
        if kind.startswith('exp'):
            z=A@apply(v)
        elif kind.startswith('poly'):
            z=v-apply*(A@v)/sum(lam+1.)
        else:
            z=v
        w=A@z
        cols.append(z)
        t=w-np.dot(v,w)*v
        assert np.linalg.norm(t)>1.e-13
        v=t/np.linalg.norm(t)
    return np.column_stack(cols)


def run():
    A,b,sites=problem()
    g=A@b
    norm=np.linalg.norm
    # Exploratory sweep. These parameters were inspected on this same small grid.
    trials=(.2,.25,.28,.30,.32,.35,.4,.5)
    models={'plain':None,**{f'poly{c:g}':c for c in trials},
            **{f'exp{m}':exp_sum(sites,m) for m in (2,4,6)}}
    bases={name:directions(A,b,name,func) for name,func in models.items()}
    cols={name:A@(A@z) for name,z in bases.items()}
    rows=[]
    for seed in seed_list:
        S=sketch(seed)
        for name,Z in bases.items():
            T=cols[name]
            W=S@T
            f=S@g
            for k in (5,10,15,20):
                y=linalg.lstsq(W[:,:k],f)[0]
                val=norm(A@(b-A@(Z[:,:k]@y)))/norm(g)
                assert np.isclose(val,norm(g-T[:,:k]@y)/norm(g),rtol=1e-6,atol=1e-10)
                gold=linalg.lstsq(T[:,:k],g)[0]
                rows.append(dict(seed=seed,method=name,k=k,true=val,
                    best=norm(g-T[:,:k]@gold)/norm(g),sketch=norm(f-W[:,:k]@y)/norm(f)))
        del S
    for name in models:
        for k in (5,10,15,20):
            block=[r for r in rows if r['k']==k and r['method']==name]
            print(name,k,'KR median %.5g  range [%.5g, %.5g]  exact LS %.5g'%(
                *np.percentile([r['true'] for r in block],[50,0,100]),block[0]['best']))
    folder=Path(__file__).resolve().parents[2]/'output/experiments/tt_m7_comparison_20261114/overflow_preconditioner_check'
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'tiny.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    run()
