"""Reduce diagnostic memory without changing tolerances or TT rank selection.

Only newly allocated A*x temporaries are consumed. Arnoldi vectors, saved
samples, the problem, and the recovered solution are not modified.
"""
import math
import time
import run_experiment as worker
import torch
from source_tt import TTN, reshape_f, fro, chop_rank


def round_owned(x, eps, cfg):
    """Same QR/SVD arithmetic as source_tt.round_tt; take ownership of cores.

    The caller MUST discard x after this call. Omitting the initial full copy
    saves one complete high-rank tensor; each old core is freed as replaced.
    No numerical rank cap or extra truncation is introduced.
    """
    eps=float(eps)
    if not math.isfinite(eps) or not 0<=eps<1:raise ValueError('Invalid tolerance')
    left=1;panels=[]
    for g in x.cores:
        rows=left*g.shape[1];right=g.shape[2];panels.append(rows*right);left=min(rows,right)
    estimate=8*(2*sum(g.numel() for g in x.cores)+12*max(panels))
    if estimate>cfg['max_workspace_bytes']:
        raise MemoryError(f'Owned diagnostic TT-round estimate {estimate} bytes exceeds budget')
    cores=x.cores;d=len(cores);x.cores=[]  # Explicit ownership transfer.
    norms=[0.0]*d
    for k in range(d-1):
        r0,n,r1=cores[k].shape
        q,transfer=torch.linalg.qr(reshape_f(cores[k],(r0*n,r1)),mode='reduced')
        norms[k+1]=fro(transfer)
        if norms[k+1]!=0:transfer=transfer/norms[k+1]
        nxt=cores[k+1]
        cores[k]=reshape_f(q,(r0,n,q.shape[1])).clone()
        cores[k+1]=reshape_f(transfer@reshape_f(nxt,(r1,nxt.shape[1]*nxt.shape[2])),
                              (q.shape[1],nxt.shape[1],nxt.shape[2]))
        del nxt
    local_eps=eps/math.sqrt(d-1) if d>1 else eps
    for k in range(d-1,0,-1):
        r0,n,r1=cores[k].shape
        u,singular_values,vh=torch.linalg.svd(reshape_f(cores[k],(r0,n*r1)),full_matrices=False)
        rank=chop_rank(singular_values,fro(singular_values)*local_eps)
        transfer=u[:,:rank]*singular_values[:rank];prev=cores[k-1]
        cores[k-1]=reshape_f(reshape_f(prev,(prev.shape[0]*prev.shape[1],r0))@transfer,
                              (prev.shape[0],prev.shape[1],rank))
        cores[k]=reshape_f(vh[:rank],(rank,n,r1)).clone()
        del prev
    norms[0]=fro(cores[0])
    if norms[0]!=0:cores[0]=cores[0]/norms[0]
    common=math.exp(sum(math.log(v) for v in norms)/d) if all(v>0 for v in norms) else 0.
    result=TTN([common*g for g in cores])
    if any(not bool(torch.isfinite(g).all()) for g in result.cores):
        raise FloatingPointError('Nonfinite diagnostic rounding')
    return result


def actual_check(problem,x,sketch,rhs_norm,cfg):
    started=time.perf_counter();tt=worker.tt
    x=tt.add_tt(x,tt.scale_left(problem['q'],-tt.inner_tt(problem['q'],x)))
    raw_ax=worker.action(problem['mpo'],x);ax_norm=tt.norm_tt(raw_ax)
    ax=round_owned(raw_ax,cfg['diagnostic_eps'],cfg);del raw_ax
    raw_aax=worker.action(problem['mpo'],ax);del ax
    aax_norm=tt.norm_tt(raw_aax)
    aax=round_owned(raw_aax,cfg['diagnostic_eps'],cfg);del raw_aax
    qk=tt.add_tt(problem['g'],tt.scale_left(aax,-1));del aax
    return dict(rho_true=tt.norm_tt(qk)/problem['g_norm'],
        rho_sketch_recovered=float(worker.la.norm(sketch.apply(qk)))/rhs_norm,
        diagnostic_rounding_bound=cfg['diagnostic_eps']*(ax_norm+aax_norm)/problem['g_norm'],
        solution_rank=worker.rank(x),diagnostic_seconds=time.perf_counter()-started,
        diagnostic_implementation='owned_temporaries_same_qr_svd')


def validate():
    import json
    import numpy as np
    from pathlib import Path
    cfg=dict(worker.PRESET,n=4,d=3)
    p=worker.make_problem(4,3,cfg);gen=torch.Generator().manual_seed(53)
    tests=[p['g'],p['xstar'],worker.tt.gaussian_tt((4,)*5,(1,7,13,9,6,1),gen)]
    for x in tests:
        for eps in [1e-11,1e-5]:
            expected=worker.tt.round_tt(x,eps)
            got=round_owned(x.copy(),eps,cfg)
            assert all(torch.equal(a,b) for a,b in zip(expected.cores,got.cores))
    sketch=worker.RowKR(p['shape'],400,3);rn=float(worker.la.norm(sketch.apply(p['g'])))
    x=worker.tt.scale_left(p['xstar'],.73)
    old=worker.actual_check(p,x,sketch,rn,cfg);new=actual_check(p,x,sketch,rn,cfg)
    for key in ['rho_true','rho_sketch_recovered','diagnostic_rounding_bound']:
        np.testing.assert_array_equal(old[key],new[key])
    result=dict(passed=True,rounding_cases=6,rounding_equal='bitwise on tested inputs',
                diagnostic_equal='bitwise on tested input',eps_unchanged=1e-11,
                limitation='No universal bitwise claim across BLAS implementations')
    Path(__file__).with_name('diagnostic_memory_validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':validate()
