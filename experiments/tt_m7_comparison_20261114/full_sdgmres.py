"""Unrestarted FP64 full-vector sDGMRES for the plain index-one Neumann study.

Use the archived sketch-and-select implementation with ordinary FP64 vectors.
No TT truncation, TT iterate, basis compression or restart. The old vectors
which do not fit on the L4 are held losslessly in host RAM.
"""
import math

import numpy as np
import scipy.linalg as la
import torch

from engine import common, _stamp, make_bounded_sketch, SketchSelectOrthogonalizer
from compare_baselines import NeumannOperator, tt
from fast_stencil import make_matvec
from fast_dgmres import warm_stencil
from full_stack import make_full_stack


class Vector:
    """Only new, uncommitted directions are scaled by the selection algorithm."""
    def __init__(self, data):
        self.data = data

    def scaled(self, alpha):
        return Vector(self.data.mul_(alpha))


class SelectorMap:
    def __init__(self, theta):
        self.theta = theta

    def apply(self, v):
        return self.theta(v.data)


class BasisStore:
    """Recent basis vectors in GPU ring, earlier ones in contiguous CPU slabs."""
    def __init__(self, b, capacity, limit):
        self.capacity = min(capacity, limit)
        self.limit = limit
        self.buf = b.new_empty((self.capacity, b.numel()))
        self.stage = None
        self.items, self.slabs = [], []
        self.off = self.loaded = 0
        self.transfer_time = 0.
        self.host_mode = 'unused'

    def append(self, v):
        n = len(self.items)
        pos = n % self.capacity
        if n >= self.capacity:
            t = _stamp()
            if self.off % 7 == 0:
                size = (min(7, self.limit-n), self.buf.shape[1])
                use_pin = self.buf.is_cuda and self.off < 63
                try:
                    slab = torch.empty(size, dtype=self.buf.dtype, pin_memory=use_pin, device='cpu')
                except RuntimeError:
                    slab = torch.empty(size, dtype=self.buf.dtype, device='cpu')
                self.slabs.append(slab)
                self.host_mode = 'pinned' if all(h.is_pinned() for h in self.slabs) else 'includes_pageable'
            target = self.slabs[-1][self.off % 7]
            target.copy_(self.buf[pos])
            self.items[self.off].data = target
            self.off += 1
            self.transfer_time += _stamp()-t
        self.buf[pos].copy_(v.data)
        v.data = self.buf[pos]
        self.items.append(v)

    def stage_cpu(self, host):
        t = _stamp()
        if self.stage is None:
            self.stage = self.buf.new_empty((4, self.buf.shape[1]))
        count = host.shape[0]
        block = self.stage[:count]
        block.copy_(host)
        self.loaded += count
        self.transfer_time += _stamp()-t
        return block

    def sum_round(self, vectors, weights, eps):
        # Exact FP64 linear combination, an adapter to the archived selector.
        # The input Av has no remaining uses and is a private temporary.
        assert eps == 0. and weights[0] == 1. and 2 <= len(vectors) <= 5
        w = vectors[0].data
        for alpha, v in zip(weights[1:], vectors[1:]):
            old = v.data
            if old.device != w.device:
                old = self.stage_cpu(old.view(1,-1))[0]
            w.add_(old, alpha=float(alpha))
        return Vector(w)

    def reconstruct(self, y):
        assert len(y) == len(self.items)
        weights = torch.as_tensor(y, device=self.buf.device, dtype=self.buf.dtype)
        x = self.buf.new_zeros(self.buf.shape[1])
        for i in range(0,self.off,7):
            for j in range(0,min(7,self.off-i),4):
                end = min(7,self.off-i,j+4)
                group = self.stage_cpu(self.slabs[i//7][j:end])
                x.addmv_(group.T, weights[i+j:i+end])
        for i in range(self.off,len(y),self.capacity):
            pos = i % self.capacity
            cnt = min(self.capacity-pos,len(y)-i)
            x.addmv_(self.buf[pos:pos+cnt].T,weights[i:i+cnt])
            if i+cnt < len(y):
                x.addmv_(self.buf[:len(y)-i-cnt].T,weights[i+cnt:])
        return x


@torch.inference_mode()
def run_full(p,cfg,tiny=False):
    shape = tuple(p['shape'])
    assert p['index']==1 and p['metadata']['family']=='neumann'
    assert tiny or shape==(12,)*7
    b = tt.to_dense(p['b'].cores).contiguous()
    assert b.dtype==torch.float64
    A = NeumannOperator(shape,[1.]*len(shape),b)
    warm = warm_stencil(A,b)
    if b.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    start = _stamp()
    apply = make_matvec(A,b)
    seed = cfg['seeds'][0]
    maps = []
    for delta in (31,59):
        m = make_bounded_sketch('otts_r8',shape,cfg['rows'],seed+delta,
                                max_workspace_bytes=64*1024**2)
        m.cores = tuple(c.to(b.device) for c in m.cores)
        maps.append(m)
    S, theta = [make_full_stack(sk,b.device) for sk in maps]
    timer = common._Timer()
    orth = SketchSelectOrthogonalizer(common,SelectorMap(theta),budget=4)
    g = apply(b)
    gn = float(torch.linalg.vector_norm(g))
    sg = common._as_numpy(S(g))
    sgn = float(la.norm(sg))
    if min(gn,sgn)<=0:
        raise ArithmeticError('Zero right-hand side')
    limit = cfg['maxit']
    store = BasisStore(b, 6 if tiny else 58,limit)
    store.append(orth.initialize(Vector(g),timer))
    del g
    setup = _stamp()-start
    tr = [dict(step=0,seconds=0.,residual=1.,sketch_residual=1.,kind='initial')]
    cols = []
    status = 'iteration_limit'
    times = dict(images=0.,projection_ls=0.,select=0.,reconstruct_check=0.)
    checks = 0
    rel = sk = math.inf
    x = None
    for k in range(1,limit+1):
        t = _stamp()
        av = apply(store.items[-1].data)
        cols.append(common._as_numpy(S(apply(av))))
        times['images'] += _stamp()-t
        t = _stamp()
        W = np.column_stack(cols)
        y = la.lstsq(W,sg,cond=None,check_finite=False,lapack_driver='gelsd')[0]
        sk = float(la.norm(W@y-sg)/sgn)
        times['projection_ls'] += _stamp()-t
        if k%10==0 or sk<=cfg['tol'] or k==limit or _stamp()-start>cfg['seconds']:
            t = _stamp()
            x = store.reconstruct(y)
            rel = float(torch.linalg.vector_norm(apply(b-apply(x))))/gn
            if not math.isfinite(rel):
                raise ArithmeticError('Invalid physical residual')
            checks += 1
            elapsed = _stamp()-start
            times['reconstruct_check'] += _stamp()-t
            tr.append(dict(step=k, seconds=elapsed, residual=rel, sketch_residual=sk, kind='check'))
            print('SD_CHECK',k,round(elapsed,4),rel,sk,'host_rows',store.off,flush=True)
            if max(rel,sk)<=cfg['tol']:
                status = 'converged'
                break
            if elapsed>cfg['seconds']:
                status = 'time_limit'
                break
        if k==limit:
            break
        t = _stamp()
        v, wn = orth(Vector(av),store.items,store,0.,'pure_rr',timer)
        if v is None:
            status='basis_breakdown'
            if tr[-1]['step'] != k:
                x=store.reconstruct(y)
                rel=float(torch.linalg.vector_norm(apply(b-apply(x))))/gn
                tr.append(dict(step=k,seconds=_stamp()-start,residual=rel,sketch_residual=sk,kind='terminal'))
            break
        store.append(v)
        del av, v
        times['select'] += _stamp()-t
    online = _stamp()-start
    tr[-1].update(kind='solver_check',seconds=online)
    peak = torch.cuda.max_memory_allocated() if b.is_cuda else 0
    assert tr[-1]['step']==len(store.items) and x is not None
    host_capacity = sum(h.numel()*h.element_size() for h in store.slabs)
    store.items.clear()
    orth.basis.clear()
    store.slabs.clear()
    del store.stage, store.buf
    # Neither verification feeds the iteration. Verify the *same* two TTStack
    # maps independently on Ab, using the original TT contraction routines.
    t = _stamp()
    map_errors = []
    ab = p['action'](p['b'])
    for skmap,arr in zip(maps,(sg,orth.cache.columns[0]*orth.metadata['initial_sketch_norm'])):
        ref = common._as_numpy(skmap.apply(ab))
        map_errors.append(float(la.norm(arr-ref)/la.norm(ref)))
    assert max(map_errors)<1e-11, map_errors
    norm = torch.linalg.vector_norm
    dense = float(norm(A @ (b-A@x))/norm(A@b))
    ref = tt.to_dense(p['reference'].cores)
    err = float(norm(x-ref)/norm(ref))
    verification = _stamp()-t
    assert abs(dense-rel)<5e-12
    assert status!='converged' or max(dense,sk)<=cfg['tol']
    unit = b.numel()*b.element_size()
    return dict(method='sdgmres',steps=k,seed=seed,status=status,online=online,extra=0.,
        wall=online,verification_seconds=verification,residual=rel,dense_check=dense,rel_error=err,
        peak_allocated_bytes=peak,peak_basis_bytes=k*unit,peak_rank=0,trace=tr,
        setup_seconds=setup, timings=times, stencil=warm,
        sketch=dict(method='otts_r8',seeds=[seed+31,seed+59],rows=cfg['rows'],block_rank=8,
            cached_bytes=S.storage_bytes+theta.storage_bytes,verification=map_errors),
        selection=dict(q=4,algorithm=orth.metadata['method'],rule=orth.metadata['coefficient_rule'],
            normalization=orth.metadata['normalization'],svd_solves=orth.cache.svd_solves,
            indices=[step['selected_indices'] for step in orth.steps]),
        restart=None,tt_rounds=0,acceptance_checks=checks,sketch_residual=sk,
        memory=dict(gpu_basis_rows=k-store.off,host_basis_rows=store.off,
            gpu_basis_bytes=(k-store.off)*unit,host_basis_bytes=store.off*unit,
            cpu_capacity_bytes=host_capacity,
            host_mode=store.host_mode, loaded_rows=store.loaded,
            transfer_and_staging_seconds=store.transfer_time,
            capacity=store.capacity, vector_bytes=unit),device=str(b.device))

