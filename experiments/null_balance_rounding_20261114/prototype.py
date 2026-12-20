"""Bounded null-component recompression: a feasibility prototype, not DGMRES.

All evolving tensors, rounding, monitoring and core corrections use TT cores.
An EXACT KNOWN dual null vector is supplied to the controller. This is an
explicit structural prior; no claim is made for unknown nullspaces. The test
operator A=T diag(arange(N)-center) T^{-1} has one semisimple zero, index=1,
both positive and negative eigenvalues, and nonorthogonal product similarity.
The diagonal is actually diag(arange(N)-center), in C-order tensor indexing.
Its null vectors are rank-one TT tensors. The full operator is never formed.
Dense tensors are used only in a separate tiny arithmetic verification.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
import csv, json, time
from pathlib import Path
import numpy as np


def copy(x): return [g.copy() for g in x]
def scale(x,a):
    z=copy(x); z[0]*=a; return z
def add(x,y):
    if len(x)==1: return [x[0]+y[0]]
    z=[np.concatenate((x[0],y[0]),axis=2)]
    for a,b in zip(x[1:-1],y[1:-1]):
        g=np.zeros((a.shape[0]+b.shape[0],a.shape[1],a.shape[2]+b.shape[2]))
        g[:a.shape[0],:,:a.shape[2]]=a
        g[a.shape[0]:,:,a.shape[2]:]=b
        z.append(g)
    return z+[np.concatenate((x[-1],y[-1]),axis=0)]
def inner(x,y):
    e=np.ones((1,1))
    for a,b in zip(x,y): e=np.einsum('ab,aic,bid->cd',e,a,b,optimize=True)
    return float(e[0,0])
def mixed(x,p):
    z=copy(x)
    for j in range(p):
        a,n,b=z[j].shape
        q,r=np.linalg.qr(z[j].reshape(a*n,b),mode='reduced')
        z[j]=q.reshape(a,n,q.shape[1])
        z[j+1]=np.einsum('ab,bic->aic',r,z[j+1])
    for j in range(len(z)-1,p,-1):
        a,n,b=z[j].shape
        q,r=np.linalg.qr(z[j].reshape(a,n*b).T,mode='reduced')
        z[j]=q.T.reshape(q.shape[1],n,b)
        z[j-1]=np.einsum('aib,bc->aic',z[j-1],r.T)
    return z
def norm(x): return float(np.linalg.norm(mixed(x,len(x)-1)[-1]))
def ranks(x): return [g.shape[2] for g in x[:-1]]
def storage(x): return sum(g.size for g in x)
def rnd(x,tol,cap):
    z=mixed(x,0); nx=float(np.linalg.norm(z[0])); budget=tol*nx/np.sqrt(max(1,len(x)-1))
    for j in range(len(z)-1):
        a,n,b=z[j].shape
        u,s,v=np.linalg.svd(z[j].reshape(a*n,b),full_matrices=False)
        tails=np.concatenate((np.cumsum((s[::-1]**2))[::-1],[0.]))
        keep=next((r for r in range(1,len(s)+1) if tails[r]<=budget**2),len(s))
        keep=min(keep,cap)
        z[j]=u[:,:keep].reshape(a,n,keep)
        z[j+1]=np.einsum('ab,bic->aic',s[:keep,None]*v[:keep],z[j+1])
    return z
def random_tt(rng,n,d,r):
    rr=[1]+[r]*(d-1)+[1]
    x=[rng.normal(size=(rr[j],n,rr[j+1]))/np.sqrt(n*rr[j+1]) for j in range(d)]
    return scale(x,1/norm(x))
def rankone(vs): return [v.reshape(1,-1,1).copy() for v in vs]
def sensor_core(l,x,p):
    left=np.ones((1,1)); right=np.ones((1,1))
    for j in range(p): left=np.einsum('ab,aic,bid->cd',left,l[j],x[j],optimize=True)
    for j in range(len(x)-1,p,-1): right=np.einsum('aic,bid,cd->ab',l[j],x[j],right,optimize=True)
    return np.einsum('ab,aic,cd->bid',left,l[p],right,optimize=True)
def core_band(y,l,eta,rho):
    c=inner(l,y)
    if abs(c)<=eta: return y,dict(corrected=False,site=-1,correction_norm=0.)
    target=np.copysign(rho*eta,c)
    best=None
    for p in range(len(y)):
        z=mixed(y,p); w=sensor_core(l,z,p); ww=float(np.sum(w*w))
        if ww<=1e-28: continue
        cost=abs(target-c)/np.sqrt(ww)
        if best is None or cost<best[0]: best=(cost,p,z,w,ww)
    if best is None: raise RuntimeError('unobservable core frame')
    cost,p,z,w,ww=best
    z[p]+=(target-c)*w/ww
    return z,dict(corrected=True,site=p,correction_norm=cost)
def bounded_round(z,l,tol,eta,cap,rho=.8):
    nz=norm(z); best=None
    # Retried smaller rounding error reserves space for a same-rank core edit.
    for attempt,factor in enumerate((1.,.5,.25,.125,.0625,.015625),1):
        y=rnd(z,tol*factor,cap)
        y,info=core_band(y,l,eta,rho)
        err=norm(add(y,scale(z,-1.)))
        c=inner(l,y)
        info.update(attempts=attempt,error=err,input_norm=nz,coefficient=c,
                    accepted=bool(err<=tol*nz*(1+1e-8)+1e-13 and abs(c)<=eta+1e-12))
        best=(y,info)
        if info['accepted']: return best
    # No quiet relaxation of the precision, rank or pollution constraints.
    return best
def product_action(x,mats): return [np.einsum('ij,ajb->aib',m,g) for m,g in zip(mats,x)]
def operator_action(x,mats,invs,center,n):
    z=product_action(x,invs); d=len(x); terms=[]
    for j in range(d):
        w=copy(z); w[j]=np.einsum('i,aib->aib',np.arange(n)*n**(d-1-j),w[j]); terms.append(w)
    out=scale(z,-center)
    for term in terms: out=add(out,term)
    return product_action(out,mats)
def dense(x):
    z=x[0]
    for g in x[1:]: z=np.tensordot(z,g,axes=(-1,0))
    return z.reshape(-1)


def checks():
    rng=np.random.default_rng(417); x=random_tt(rng,3,3,3); l=random_tt(rng,3,3,2)
    a=dense(x); assert abs(norm(x)-np.linalg.norm(a))<1e-12
    assert np.linalg.norm(dense(add(x,scale(x,-.7)))-.3*a)<1e-12
    for p in range(3):
        z=mixed(x,p); w=sensor_core(l,z,p)
        assert abs(np.sum(w*z[p])-inner(l,z))<1e-12
        assert np.linalg.norm(dense(z)-a)<1e-12
    y,info=core_band(x,l,eta=.001,rho=.8)
    assert abs(inner(l,y))<=.001+1e-12
    assert ranks(y)==ranks(mixed(x,info['site']))
    assert abs(norm(add(y,scale(x,-1.)))-info['correction_norm'])<1e-12
    q=rankone([np.ones(3)/np.sqrt(3)]*3)
    _,failure=bounded_round(q,q,1e-10,1e-5,3)
    assert not failure['accepted']  # A nearly unit correction cannot fit 1e-10.
    return {'tiny_dense_verification':'passed','dense_dimension':27,
            'deliberately_infeasible_budget':'correctly_rejected'}


def main():
    out=Path(__file__).resolve().parents[2]/'output/experiments/null_balance_rounding_20261114'
    out.mkdir(parents=True,exist_ok=True)
    n,d,steps,tol,eta,cap=4,5,120,1e-3,1e-5,16
    rows=[]; summaries=[]; audit=checks()
    for seed in (13,27,41):
        rng=np.random.default_rng(seed)
        mats=[np.eye(n)+.25*np.triu(rng.normal(size=(n,n)),1) for _ in range(d)]
        invs=[np.linalg.inv(t) for t in mats]; center=n**d//3
        idx=np.unravel_index(center,(n,)*d)
        q=rankone([t[:,j] for t,j in zip(mats,idx)])
        qn=norm(q); q=scale(q,1/qn)
        l=scale(rankone([ti.T[:,j] for ti,j in zip(invs,idx)]),qn)
        def clean(x): return add(x,scale(q,-inner(l,x)))
        x0=clean(random_tt(rng,n,d,3)); x0=scale(x0,1/norm(x0))
        direction=clean(random_tt(rng,n,d,2)); direction=scale(direction,1/norm(direction))
        increments=[]
        for k in range(steps):
            noise=clean(random_tt(rng,n,d,2))
            increments.append(add(scale(direction,.025),scale(noise,.001)))
        aq=norm(operator_action(q,mats,invs,center,n))
        tprobe=random_tt(rng,n,d,2)
        left_defect=abs(inner(l,operator_action(tprobe,mats,invs,center,n)))
        for arm in ('plain','bounded'):
            x=copy(x0); total=0.; status='completed'; corrected=0; peak=0
            for k,delta in enumerate(increments,1):
                z=add(x,delta); cin=inner(l,z); tic=time.perf_counter()
                if arm=='plain':
                    y=rnd(z,tol,cap); err=norm(add(y,scale(z,-1.)))
                    info=dict(accepted=err<=tol*norm(z)*(1+1e-8)+1e-13,
                              attempts=1,corrected=False,site=-1,correction_norm=0.,error=err,input_norm=norm(z))
                else: y,info=bounded_round(z,l,tol,eta,cap)
                elapsed=time.perf_counter()-tic; total+=elapsed
                c=inner(l,y); corrected+=int(info['corrected']); peak=max(peak,max(ranks(y)))
                rows.append(dict(seed=seed,arm=arm,step=k,input_c=cin,output_c=c,
                                 null_increment=c-cin,abs_null=abs(c),round_error=info['error'],
                                 error_budget=tol*info['input_norm'],accepted=info['accepted'],
                                 corrected=info['corrected'],attempts=info['attempts'],site=info['site'],
                                 correction_norm=info['correction_norm'],max_rank=max(ranks(y)),
                                 input_storage=storage(z),output_storage=storage(y),seconds=elapsed,total_seconds=total))
                x=y
                if not info['accepted']: status='constraints_infeasible_with_current_attempts'; break
            selected=[r for r in rows if r['seed']==seed and r['arm']==arm]
            summaries.append(dict(seed=seed,arm=arm,status=status,steps=len(selected),
                                  final_null=abs(inner(l,x)),max_null=max(r['abs_null'] for r in selected),
                                  correction_calls=corrected,max_rank=peak,seconds=total,
                                  biorthogonality_error=abs(inner(l,q)-1),null_action_defect=aq,
                                  left_null_probe_defect=left_defect,projector_norm=norm(l)))
    for name,data in [('raw.csv',rows),('summary.csv',summaries)]:
        with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    audit.update(n=n,d=d,N=n**d,steps=steps,round_tolerance=tol,null_band=eta,max_rank=cap,
                 exact_monitor_supplied=True,operator_index=1,
                 spectrum=[-center,n**d-1-center],zero_multiplicity=1,
                 is_dgmres_experiment=False,large_dense_allocations=False,
                 timing_scope='rounding + monitor + correction + TT accuracy checks; data generation excluded')
    (out/'protocol.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps({'protocol':audit,'summary':summaries},indent=2))


if __name__=='__main__': main()
