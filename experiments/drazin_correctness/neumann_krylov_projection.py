"""Kressner--Tobler (2009), Algorithm 2, with block starts for Neumann TT data.

Run the small CPU checks from the repository root:
    python -B experiments/drazin_correctness/neumann_krylov_projection.py --check

This module extends the existing Neumann example only. Supply exactly A_mpo,
b_tt, dims, index and the known one-dimensional operators to project_solve().
Use the original TT-sDGMRES configuration. Set inner='sketch' to keep the
singular compressed problem and solve it by TT-sDGMRES, or inner='direct'
for a spectral Galerkin start and TT-sDGMRES correction only if needed.
Both paths verify the original problem and include setup in elapsed_seconds.
One-time CPU checks do not estimate GPU performance. No formal job is launched.
"""
from pathlib import Path
import argparse
import json
import math
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'storage_scaling'))
import tt_ops as tt
from problem import _laplacian, _sum_mpo, make_problem
from solver import solve


def neumann_factors(dims, device):
    w = [1 + .1*j/max(1, len(dims)-1) for j in range(len(dims))]
    return [_laplacian(n, device)*(a/(4*sum(w))) for n,a in zip(dims,w)]


def transform(mats, cores):
    return [torch.einsum('ji,aib->ajb', m, x) for m,x in zip(mats, cores)]


def constant(dims, like):
    return [like.new_full((1,n,1), 1/math.sqrt(n)) for n in dims]


def project_mean(x, z):
    return tt.add(x, z, -tt.dot(z, x))


def mode_starts(rhs, rtol=1.e-12):
    """SVD of each mode unfolding via a mixed canonical TT center."""
    x = tt.left_canonical(rhs)
    out = []
    for j in reversed(range(len(x))):
        a,n,b = x[j].shape
        center = x[j].permute(1,0,2).reshape(n,a*b)
        u,s,_ = torch.linalg.svd(center, full_matrices=False)
        rank = int((s > rtol*s[0]).sum())
        if rank == 0:
            raise ValueError('Empty starting block')
        out.append(u[:,:rank])
        if j:
            q,r = torch.linalg.qr(x[j].reshape(a,-1).T, mode='reduced')
            x[j] = q.T.reshape(-1,n,b)
            x[j-1] = x[j-1] @ r.T
    return out[::-1]


def basis(factor, start, levels, keep_constant):
    """Block Krylov basis, explicitly including the Neumann kernel if requested."""
    n = factor.shape[0]
    if keep_constant:
        c = factor.new_full((n,1), 1/math.sqrt(n))
        q = c
    else:
        q = start[:,:0]
    v = start
    for _ in range(levels):
        if q.shape[1] == n:
            break
        scale = torch.linalg.vector_norm(v)
        for _ in range(2):
            v = v - q @ (q.T @ v)
        u,s,_ = torch.linalg.svd(v,full_matrices=False)
        r = min(n-q.shape[1], int((s > 1.e-12*scale).sum()))
        if not r:
            break
        q = torch.cat((q,u[:,:r]),dim=1)
        v = factor @ u[:,:r]
    return q


def direct_start(local, bases, projected, eps):
    # Diagonalize only the small factors. Never assemble the product basis
    # or the matrix of the Kronecker sum. The reduced RHS is a dense core.
    dims = [u.shape[1] for u in bases]
    if math.prod(dims) > 1_000_000:
        raise ValueError('Reduced core too large for direct mode; use inner=sketch.')
    eig = [torch.linalg.eigh(a) for a in local]
    rhs = tt.to_dense(transform([v.T for _,v in eig],projected)).reshape(dims)
    lam = 0.
    for j,(w,_) in enumerate(eig):
        shape = [1]*len(dims)
        shape[j] = len(w)
        lam = lam+w.reshape(shape)
    keep = lam > 100*torch.finfo(rhs.dtype).eps*lam.max()
    y = torch.zeros_like(rhs)
    y[keep] = rhs[keep]/lam[keep]
    return transform([u@v for u,(_,v) in zip(bases,eig)], tt.dense_to_tt(y,dims,eps))


@torch.inference_mode()
def project_solve(problem, factors, config, inner='sketch', levels=1, monitor=False):
    if inner not in ('direct','sketch') or levels < 1 or problem['index'] != 1:
        raise ValueError('Expected a Neumann sum of index one and positive block depth')
    b, A, dims = problem['b_tt'], problem['A_mpo'], problem['dims']
    if b[0].dtype != torch.float64:
        raise ValueError('Expected one Neumann factor per mode and float64 data')
    device = b[0].device
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    cfg = dict(config, record_true_each_step=monitor)
    excluded = 0.
    cycles = 0
    history = []
    def clock():
        if device.type=='cuda':
            torch.cuda.synchronize(device)
        return time.perf_counter()-start-excluded
    if factors is None:
        factors = neumann_factors(dims,device)
    if len(factors)!=len(dims):
        raise ValueError('Missing Neumann factor')
    z = constant(dims,b[0])
    denom = float(tt.norm(tt.matvec(A,b)))
    if denom == 0:
        raise ValueError('The relative transformed residual requires nonzero Ab')
    if monitor:
        history.append(dict(cycle=0, total_arnoldi_steps=0, seconds=clock(),
                            true_relative_residual=1., record_kind='initial'))
    def tracked_solve(data,settings,lift,offset):
        # The instrumented solver calls the observer inside its excluded
        # diagnostic clock. Original-space stop checks below remain charged.
        nonlocal excluded,cycles
        measurements = []
        def observe(candidate):
            trial = project_mean(lift(candidate), z)
            g = tt.matvec(A,tt.add(b,tt.matvec(A,trial),-1.))
            measurements.append(float(tt.norm(g))/denom)
        if monitor:
            settings = dict(settings, original_space_observer=observe)
        before = clock()
        result = solve('tt_sdgmres',data,settings)
        excluded += result['metrics']['diagnostic_seconds']
        if monitor:
            records = result['true_residual_history'][1:]
            if len(measurements)!=len(records):
                raise RuntimeError('Missing original-space measurements. Use the instrumented notebook.')
            for item,value in zip(records,measurements):
                history.append(dict(cycle=cycles+item['cycle'],
                    total_arnoldi_steps=offset+item['total_arnoldi_steps'],
                    seconds=before+item['seconds'], true_relative_residual=value,
                    record_kind='diagnostic' if item['record_kind']=='diagnostic' else 'projected_check'))
        cycles += result['cycles']
        return result
    f = project_mean(b,z)
    blocks = mode_starts(f)
    U = [basis(a,v,levels,inner=='sketch') for a,v in zip(factors,blocks)]
    local = [u.T @ a @ u for a,u in zip(factors,U)]
    sizes = [u.shape[1] for u in U]
    projected = transform([u.T for u in U], b if inner=='sketch' else f)
    setup = clock()
    n_inner = n_outer = 0
    if inner == 'direct':
        x = direct_start(local, U, projected, cfg['eps_solution'])
    else:
        small = dict(A_mpo=_sum_mpo(local), b_tt=projected, dims=sizes, index=1)
        reduced = tracked_solve(small,cfg,lambda v: transform(U,v),0)
        x = transform(U, reduced['solution'])
        n_inner = reduced['iterations']
    x = project_mean(x,z)
    rhs = tt.add(b,tt.matvec(A,x),-1.)
    initial = float(tt.norm(tt.matvec(A,rhs)))/denom
    if initial > cfg['tol']:
        if monitor and inner=='direct':
            history.append(dict(cycle=0,total_arnoldi_steps=0,seconds=clock(),
                                true_relative_residual=initial,record_kind='projected_check'))
        if initial >= 1.:
            # Reject a start that did not reduce the transformed residual.
            x = tt.scale(b,0.)
            rhs = b
        # The correction has its own denominator. Maintain the original
        # absolute target tol*||Ab|| and recertify after the TT addition.
        correction_tol = cfg['tol'] * denom / float(tt.norm(tt.matvec(A,rhs)))
        correction = tracked_solve(dict(problem,b_tt=rhs),dict(cfg,tol=correction_tol),
                                   lambda v: tt.add(x,v),n_inner)
        n_outer = correction['iterations']
        x = project_mean(tt.add(x,correction['solution']),z)
    rel = float(tt.norm(tt.matvec(A,tt.add(b,tt.matvec(A,x),-1.))))/denom
    pollution = abs(float(tt.dot(z,x)))
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elapsed = clock()
    if monitor:
        history.append(dict(cycle=cycles,total_arnoldi_steps=n_inner+n_outer,
                            seconds=elapsed,true_relative_residual=rel,record_kind='solver_check'))
    return dict(solution=x, elapsed_seconds=elapsed, diagnostic_seconds=excluded,
                trace=history, cycles=cycles, setup_seconds=setup,
                start_ranks=[v.shape[1] for v in blocks], reduced_dims=sizes,
                compressed_steps=n_inner, correction_steps=n_outer,
                projected_start_residual=initial, true_residual=rel,
                constant_component=pollution, converged=rel<=cfg['tol'])


def check():
    """Small correctness checks only, including a nonmanufactured RHS."""
    torch.set_num_threads(2)
    cfg = json.loads((HERE.parent/'storage_scaling/experiment_plan.json').read_text())['settings']
    cfg.update(seed=0,record_true_each_step=False)
    p = make_problem(n=10,order=3,seed=1729,cp_rank=4,device='cpu',with_full=True)
    original = {key:p[key] for key in ('A_mpo','b_tt','index','dims')}
    factors = neumann_factors(p['dims'],'cpu')
    for right in ('manufactured','independent'):
        data = dict(original)
        if right=='independent':
            gen=torch.Generator().manual_seed(314)
            vec=[torch.randn((1,n,1), generator=gen,dtype=torch.float64) for n in p['dims']]
            data['b_tt']=tt.add(vec,p['null_tt'])
        b = tt.to_dense(data['b_tt'])
        A = p['A_operator']
        norm = torch.linalg.vector_norm
        base=solve('tt_sdgmres',data,cfg)
        print(right, 'baseline',base['iterations'],base['true_relative_residual'])
        assert base['converged']
        for inner in ('direct','sketch'):
            r=project_solve(data,factors,cfg,inner,1 if right=='manufactured' else 2)
            x=tt.to_dense(r.pop('solution'))
            actual=float(norm(A@(b-A@x))/norm(A@b))
            assert abs(r['true_residual']-actual)<1e-12 and r['constant_component']<1e-9
            if right=='manufactured':
                r['solution_error']=float(norm(x-p['x_reference'])/norm(p['x_reference']))
                if inner=='direct':
                    assert r['solution_error']<1.e-10 and r['correction_steps']==0
            if right=='independent' and inner=='direct':
                assert r['correction_steps']>0
            r.pop('elapsed_seconds')
            print(right,inner,r,flush=True)
            assert r['converged'] and actual<=cfg['tol']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    if parser.parse_args().check:
        check()
    else:
        parser.print_help()
