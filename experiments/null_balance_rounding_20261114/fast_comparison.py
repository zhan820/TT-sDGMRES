"""Time a single-center pollution-band round; retain full-method fallback.

Same exact known rank-one left monitor and synthetic index-one problem as
prototype.py. Online timing excludes common offline audit/data generation.
No rigorous floating-point error certificate is claimed: discarded SVD tails
provide an exact-arithmetic truncation bound, checked offline numerically.
"""
import prototype as tt
import numpy as np
import csv,json,time
from pathlib import Path


def round_with_bound(x,tol,cap):
    z=tt.mixed(x,0); nx=float(np.linalg.norm(z[0]))
    budget=tol*nx/np.sqrt(max(1,len(x)-1)); discarded=0.
    for j in range(len(z)-1):
        a,n,b=z[j].shape
        u,s,v=np.linalg.svd(z[j].reshape(a*n,b),full_matrices=False)
        tails=np.concatenate((np.cumsum(s[::-1]**2)[::-1],[0.]))
        keep=next((r for r in range(1,len(s)+1) if tails[r]<=budget**2),len(s))
        keep=min(keep,cap); discarded+=float(tails[keep])
        z[j]=u[:,:keep].reshape(a,n,keep)
        z[j+1]=np.einsum('ab,bic->aic',s[:keep,None]*v[:keep],z[j+1])
    return z,nx,np.sqrt(discarded)


def last_core_sensor(l,y):
    if all(g.shape[0]==g.shape[2]==1 for g in l):
        # Rank-one specialization: no contraction-path optimization overhead.
        e=np.ones(1)
        for v,g in zip(l[:-1],y[:-1]):
            e=e @ np.einsum('i,aib->ab',v.reshape(-1),g)
        return (e[:,None]*l[-1].reshape(1,-1))[:,:,None]
    return tt.sensor_core(l,y,len(y)-1)


def fast_round(x,l,tol,eta,cap,reserve=.75,fallback=True):
    y,nx,e0=round_with_bound(x,reserve*tol,cap)
    w=last_core_sensor(l,y); c=float(np.sum(w*y[-1])); correction=0.; changed=False
    if abs(c)>eta:
        ww=float(np.sum(w*w))
        if ww>1e-28:
            target=np.copysign(.8*eta,c)
            delta=(target-c)*w/ww
            correction=float(np.linalg.norm(delta)); y[-1]+=delta; changed=True
        else: correction=float('inf')
    bound=e0+correction; coeff=float(np.sum(w*y[-1]))
    accepted=bound<=tol*nx*(1+1e-10)+1e-13 and abs(coeff)<=eta+1e-12
    info=dict(accepted=bool(accepted),fallback=False,corrected=changed,
              bound=bound,input_norm=nx,correction_norm=correction)
    if not accepted and fallback:
        y,old=tt.bounded_round(x,l,tol,eta,cap)
        info.update(accepted=old['accepted'],fallback=True,corrected=old['corrected'],
                    bound=old['error'],input_norm=old['input_norm'])
    return y,info


def case(seed):
    n,d,steps=4,5,120; rng=np.random.default_rng(seed)
    mats=[np.eye(n)+.25*np.triu(rng.normal(size=(n,n)),1) for _ in range(d)]
    invs=[np.linalg.inv(t) for t in mats]; center=n**d//3
    idx=np.unravel_index(center,(n,)*d)
    q=tt.rankone([t[:,j] for t,j in zip(mats,idx)]); qn=tt.norm(q); q=tt.scale(q,1/qn)
    l=tt.scale(tt.rankone([ti.T[:,j] for ti,j in zip(invs,idx)]),qn)
    def clean(x): return tt.add(x,tt.scale(q,-tt.inner(l,x)))
    x0=clean(tt.random_tt(rng,n,d,3)); x0=tt.scale(x0,1/tt.norm(x0))
    direction=clean(tt.random_tt(rng,n,d,2)); direction=tt.scale(direction,1/tt.norm(direction))
    ds=[tt.add(tt.scale(direction,.025),tt.scale(clean(tt.random_tt(rng,n,d,2)),.001)) for _ in range(steps)]
    return x0,l,ds


def checks():
    rng=np.random.default_rng(312)
    for seed in range(5):
        x=tt.random_tt(rng,3,4,5)
        y,nx,bound=round_with_bound(x,.1,5)
        actual=tt.norm(tt.add(y,tt.scale(x,-1)))
        assert actual<=bound+1e-12
        l=tt.rankone([rng.normal(size=3) for _ in range(4)])
        w=last_core_sensor(l,y)
        assert abs(np.sum(w*y[-1])-tt.inner(l,y))<1e-12
    q=tt.rankone([np.ones(3)/np.sqrt(3)]*3)
    _,info=fast_round(q,q,1e-10,1e-5,3,fallback=False)
    assert not info['accepted']


def main():
    checks(); out=Path(__file__).resolve().parents[2]/'output/experiments/null_balance_rounding_20261114/fast_comparison'
    out.mkdir(parents=True,exist_ok=True); rows=[]; summaries=[]
    arms=['plain','original','fast']; tol,eta,cap=1e-3,1e-5,16
    # Small unrecorded warm-up uses all execution paths.
    x,l,ds=case(13); z=tt.add(x,ds[0])
    round_with_bound(z,tol,cap); tt.bounded_round(z,l,tol,eta,cap); fast_round(z,l,tol,eta,cap)
    for seed in (13,27,41):
        x0,l,ds=case(seed)
        for repeat in range(3):
            order=arms[repeat:]+arms[:repeat]
            for arm in order:
                x=tt.copy(x0); total=0.; peak=0; pollution=0.; fails=0; fallbacks=0; adjusted=0
                for k,dv in enumerate(ds,1):
                    tic=time.perf_counter(); z=tt.add(x,dv)
                    if arm=='plain':
                        y,nx,bound=round_with_bound(z,tol,cap)
                        info=dict(accepted=bound<=tol*nx+1e-12,fallback=False,corrected=False,bound=bound,input_norm=nx)
                    elif arm=='original':
                        y,old=tt.bounded_round(z,l,tol,eta,cap)
                        info=dict(accepted=old['accepted'],fallback=False,corrected=old['corrected'],bound=old['error'],input_norm=old['input_norm'])
                    else: y,info=fast_round(z,l,tol,eta,cap)
                    elapsed=time.perf_counter()-tic; total+=elapsed
                    # Independent TT audit; identical for all arms, not timed.
                    actual=tt.norm(tt.add(y,tt.scale(z,-1))); c=tt.inner(l,y)
                    accuracy=actual<=tol*info['input_norm']*(1+1e-8)+1e-12
                    pollution_ok=arm=='plain' or abs(c)<=eta+1e-12
                    good=bool(info['accepted'] and accuracy and pollution_ok)
                    peak=max(peak,max(tt.ranks(y))); pollution=max(pollution,abs(c))
                    fallbacks+=int(info['fallback']); adjusted+=int(info['corrected'])
                    rows.append(dict(seed=seed,repeat=repeat+1,arm=arm,step=k,seconds=elapsed,
                                     coefficient=c,actual_round_error=actual,error_budget=tol*info['input_norm'],
                                     reported_bound=info['bound'],accepted=good,max_rank=max(tt.ranks(y)),
                                     fallback=info['fallback'],corrected=info['corrected']))
                    x=y
                    if not good: fails+=1; break
                summaries.append(dict(seed=seed,repeat=repeat+1,arm=arm,steps=k,failures=fails,
                                      seconds=total,max_null=pollution,final_null=abs(c),max_rank=peak,
                                      fallback_calls=fallbacks,correction_calls=adjusted))
    for name,data in [('raw.csv',rows),('runs.csv',summaries)]:
        with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
            wr=csv.DictWriter(f,fieldnames=list(data[0]));wr.writeheader();wr.writerows(data)
    aggregate=[]
    for seed in (13,27,41):
        med={a:float(np.median([s['seconds'] for s in summaries if s['seed']==seed and s['arm']==a])) for a in arms}
        aggregate.append(dict(seed=seed,**{a+'_seconds':med[a] for a in arms},
                              original_over_plain=med['original']/med['plain'],fast_over_plain=med['fast']/med['plain'],
                              original_over_fast=med['original']/med['fast']))
    report=dict(repeats_per_configuration=3,seed_count=3,all_runs_completed=all(s['steps']==120 and s['failures']==0 for s in summaries),
                all_steps=len(rows),fast_fallbacks=sum(s['fallback_calls'] for s in summaries if s['arm']=='fast'),
                fast_max_null=max(s['max_null'] for s in summaries if s['arm']=='fast'),
                max_ranks={a:max(s['max_rank'] for s in summaries if s['arm']==a) for a in arms},
                exact_known_monitor=True,index=1,is_dgmres=False,
                rounding_tolerance=tol,null_band=eta,reserved_round_tolerance=.75*tol,
                timing_scope='TT addition and algorithm including monitor/correction/fallback; shared independent audit excluded',
                monitor_construction_timed=False,aggregate=aggregate)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
