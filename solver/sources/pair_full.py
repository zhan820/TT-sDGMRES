"""Matched uncompressed sDGMRES with the same projected LS and column selector as two16."""
import numpy as np
import scipy.linalg as la
import torch
from engine import common, _stamp, make_bounded_sketch, SketchSelectOrthogonalizer
from suite_models import make_matvec, _dense, _digest
from full_stack import make_full_stack
from plain_storage import Vector, SelectorMap


class Blocks:
    """Allocate at most twelve more vectors at a time, as in suite_dense."""
    def __init__(self,b,limit,cap):
        self.b,self.limit,self.cap=b,limit,cap
        self.entries,self.items=[],[]
        self.allocated=0

    def append(self,v):
        n=len(self.items)
        if self.allocated==n:
            gpu=n<self.cap
            size=min(12,self.limit-n,self.cap-n if gpu else self.limit-n)
            if not gpu:
                import psutil
                if psutil.virtual_memory().available < size*self.b.numel()*8+4*2**30:
                    return False
            block=torch.empty((size,self.b.numel()),device=self.b.device if gpu else 'cpu',dtype=self.b.dtype)
            self.entries.append((n,block))
            self.allocated+=size
        i,B=self.entries[-1]
        B[n-i].copy_(v.data)
        v.data=B[n-i]
        self.items.append(v)
        return True

    def sum_round(self,vectors,weights,eps):
        assert eps==0 and weights[0]==1. and 2<=len(weights)<=5
        w=vectors[0].data
        for v,alpha in zip(vectors[1:],weights[1:]):
            w.add_(v.data.to(w.device),alpha=float(alpha))
        return Vector(w)

    def reconstruct(self,y):
        assert 0<len(y)<=len(self.items)
        w=torch.as_tensor(y,dtype=self.b.dtype,device=self.b.device)
        x=torch.zeros_like(self.b)
        for i,B in self.entries:
            if i>=len(y): break
            V=B[:len(y)-i].to(x.device)
            x.addmv_(V.T,w[i:i+len(V)])
            del V
        return x


def full(p,cfg):
    assert p['index']==1 and cfg['restart'] is None
    b=_dense(p['b']).contiguous()
    norm=torch.linalg.vector_norm
    unit=b.numel()*b.element_size()
    limit,period,tol=cfg['maxit'],cfg['period'],cfg['tol']
    cap=limit
    if b.is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cap=max(0,int((torch.cuda.mem_get_info()[0]-6*2**30)//unit))
    assert cap>=1
    start=_stamp()
    apply=make_matvec(p['A_operator'],b)
    timer=common._Timer()
    store=Blocks(b,limit,cap)
    maps=[]
    for offset in [31,59]:
        m=make_bounded_sketch('otts_r8',p['shape'],480,cfg['seed']+offset,max_workspace_bytes=64*1024**2)
        m.cores=tuple(t.to(b.device) for t in m.cores)
        m.metadata['device']=str(b.device)
        maps.append(m)
    S,theta=[make_full_stack(m,b.device) for m in maps]
    orth=SketchSelectOrthogonalizer(common,SelectorMap(theta),budget=4,p=16,sample_seed=cfg['sample_seed'])
    g=apply(b)
    gn=float(norm(g))
    tm=_stamp()
    sg=common._as_numpy(S(g))
    sgn=float(la.norm(sg))
    map_s=_stamp()-tm
    v=orth.initialize(Vector(g),timer)
    if not store.append(v):
        raise MemoryError('Cannot store even the first direction')
    del g
    setup_s=_stamp()-start
    replay=[]
    columns=[]
    trace=[dict(step=0,seconds=0.,residual=1.,sketch_residual=1.,kind='initial',basis_bytes=0)]
    status='iteration_limit'
    ls_s=check_s=rebuild_s=0.
    x=None

    def check(kind):
        nonlocal check_s,rebuild_s,x
        tm=_stamp()
        x=store.reconstruct(y)
        rebuild_s+=_stamp()-tm
        tm=_stamp()
        rel=float(norm(apply(b-apply(x))))/gn
        check_s+=_stamp()-tm
        trace.append(dict(step=k,seconds=_stamp()-start,residual=rel,sketch_residual=sk,
                          kind=kind,basis_bytes=k*unit,ls_rank=int(rank)))
        return rel

    for k in range(1,limit+1):
        tm=_stamp()
        av=apply(store.items[-1].data.to(b.device))
        columns.append(common._as_numpy(S(apply(av))))
        map_s+=_stamp()-tm
        tm=_stamp()
        W=np.column_stack(columns)
        y,_,rank,_=la.lstsq(W,sg,cond=None,check_finite=False,lapack_driver='gelsd')
        sk=float(la.norm(W@y-sg)/sgn)
        ls_s+=_stamp()-tm
        if k%period==0 or sk<=tol or k==limit or _stamp()-start>=cfg['seconds']:
            if max(sk,check('solver_check'))<=tol:
                status='converged'
                break
        else:
            replay.append((k,_stamp()-start,sk,y.copy()))
        if _stamp()-start>=cfg['seconds']:
            status='time_limit'
            break
        if k==limit:
            break
        v,_=orth(Vector(av),store.items,store,0.,'pure_rr',timer)
        del av
        if v is None:
            status='basis_breakdown'
            break
        if _stamp()-start>=cfg['seconds']:
            status='time_limit'
            break
        if not store.append(v):
            status='memory_limit'
            break
    if trace[-1]['step']<k and max(sk,check('terminal_candidate'))<=tol:
        status='converged'
    online=_stamp()-start
    trace[-1]['seconds']=online
    peak=torch.cuda.max_memory_allocated() if b.is_cuda else 0
    # Compare both TTStack actions on Ab after timing, against TT contractions.
    diff=[]
    gtt=p['action'](p['b'])
    for m,M in zip(maps,[S,theta]):
        ref=common._as_numpy(m.apply(gtt))
        diff.append(float(la.norm(common._as_numpy(M(apply(b)))-ref)/la.norm(ref)))
    stats=dict(selected_indices=[s['selected_indices'] for s in orth.steps],
               candidate_indices=orth.cache.draws,setup_seconds=setup_s,main_map_s=map_s,
               aux_map_s=timer.times['selection_sketch'],selector_s=timer.times['selection_small'],
               main_ls_s=ls_s,reconstruction_s=rebuild_s,check_s=check_s,n_checks=len(trace)-1)
    audit_clock=_stamp()
    known={t['step'] for t in trace}
    extra_trace=[]
    for it,ts,estimate,coeffs in replay:
        if it in known: continue
        z=store.reconstruct(coeffs)
        val=float(norm(apply(b-apply(z))))/gn
        extra_trace.append(dict(step=it,seconds=ts,residual=val,sketch_residual=estimate,kind='offline'))
        del z
    audit_s=_stamp()-audit_clock
    return dict(status=status,steps=k,online=online,extra_trace=extra_trace,audit_s=audit_s,wall=online,extra=0.,trace=trace,
                peak_basis_bytes=k*unit,allocated_basis_bytes=store.allocated*unit,
                host_basis_bytes=max(0,k-cap)*unit,peak_rank=None,basis_ranks=[],
                peak_allocated_bytes=peak,main_rows=480,aux_rows=480,candidate_size=16,
                map_hashes=[_digest(m.cores) for m in maps],map_checks=diff,stats=stats,
                residual=trace[-1]['residual'],sketch_residual=sk,n_checks=len(trace)-1,
                check_s=check_s,main_map_s=map_s,aux_map_s=timer.times['selection_sketch'],
                selector_s=timer.times['selection_small'],main_ls_s=ls_s,_solution=x)
