"""Algorithm 3.1, uploaded inside the frozen Fig. 5.1 dependency bundle."""
import sys, math, json, time, hashlib, base64, zlib, gc
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'experiments'/'tt_m7_comparison_20261114'))
from engine import core,common,_stamp,stable_norm,make_bounded_sketch,apply_operator_chain
from chain_rounders import make_factory
from orthogonalization import candidate_indices
from suite_models import build,precheck,_dense,power_mpo
from bounds_eval import evaluate_bounds
from contraction import convection_condition
import numpy as np
import scipy.linalg as la
import torch

def make_maps(p, rows, seed):
    m=make_bounded_sketch('otts_r8',p['shape'],rows,int(seed),max_workspace_bytes=64*1024**2)
    m.cores=tuple(t.to(p['b'].device) for t in m.cores)
    m.metadata['device']=str(p['b'].device)
    assert m.rows==rows and m.blocks*8==rows
    return m

def as_np(x):
    return common._as_numpy(x).reshape(-1).copy()

def gram_step(p, basis, h, j, local, cfg, aux, theta):
    w=local.round(p['action'](basis[-1]),cfg['eps_b'])
    arm=cfg['arm']
    if arm=='pick4':
        ids=candidate_indices(j+1,16,20261214)
        aux.append(as_np(theta.apply(basis[-1])))
        coef=la.lstsq(np.column_stack([aux[i] for i in ids]),as_np(theta.apply(w)),lapack_driver='gelsd')[0]
        selected=sorted(ids[t] for t in np.argsort(-np.abs(coef),kind='stable')[:4])
    else:
        ell=(j+1 if arm=='full' else int(arm[1:]) if arm.startswith('w') else 2)
        selected=range(max(0,j+1-ell),j+1)
    for i in selected:
        h[i,j]=core.ttn_inner(basis[i],w)
        w=local.sum_round([w,basis[i]],[1.,-h[i,j]],cfg['eps_b'])
    h[j+1,j]=stable_norm(w)
    if h[j+1,j]==0:
        return None,len(selected)
    return w.scaled(1./h[j+1,j]),len(selected)

def reconstruct(x0,basis,y,rr,eps):
    x=x0
    for alpha,v in zip(y,basis):
        if x is None: x=rr.round(v.scaled(float(alpha)),eps)
        else: x=rr.sum_round([x,v],[1.,float(alpha)],eps)
    return x

def new_round(seed,cap):
    rr=make_factory('predictive',core,common.KRPRounder)(seed,cap)
    rr.stats.update(forced_splits=0,forced_calls=0,at_limit_calls=0)
    rr.stats['natural_fallbacks']=0
    original=rr._sum_round
    def guarded(xs,weights,eps):
        try:
            return original(xs,weights,eps)
        except RuntimeError as exc:
            if 'KRP validation failed at natural rank' not in str(exc): raise
            from chain_rounders import QRRounder
            det=QRRounder(core,cap)
            det.stats.update(forced_calls=0,forced_splits=0)
            v=det.sum_round(xs,weights,eps)
            rr.stats['natural_fallbacks']+=1
            for name in ('forced_calls','forced_splits'):
                rr.stats[name]+=det.stats[name]
            rr.previous[tuple(v.shape)]=list(v.ranks)
            return v
    rr._sum_round=guarded
    return rr

def new_column(H,j,a):
    # j zero based, k=j+1-a correction directions. Start from e_k.
    k=j+1-a
    col=np.eye(1,k,k-1).reshape(-1)
    for n in range(k,j+2):
        col=H[:n+1,:n] @ col
    return col

def independent(p,x):
    op=p['A_operator']
    b=_dense(p['b'])
    r=b-op@_dense(x)
    for _ in range(p['index']):
        r,b=op@r,op@b
    return float(torch.linalg.vector_norm(r)/torch.linalg.vector_norm(b))

def diagnostic_action(p):
    local=p['local'].cpu().numpy()
    n,d=local.shape[1],len(local)
    def A(z):
        v=z.reshape((n,)*d+(-1,))
        out=np.zeros_like(v)
        for i,B in enumerate(local):
            sl=slice(0,n-3) if i and p['index']==3 else slice(None)
            u=np.moveaxis(v[sl],i,0)
            part=(B@u.reshape(B.shape[1],-1)).reshape(u.shape)
            out[sl]+=np.moveaxis(part,0,i)
        return out.reshape(z.shape)
    return A

def parameters(p):
    local=p['local'].cpu().numpy()
    if p['index']==1:
        return convection_condition(local)
    # Spectrum of the restriction to range(A^3): the regular SPD block.
    eig=[np.linalg.eigvalsh(local[0,:-3,:-3])]+[np.linalg.eigvalsh(B) for B in local[1:]]
    lo,hi=sum(v[0] for v in eig),sum(v[-1] for v in eig)
    return dict(omega=2./(hi+lo),contraction=(hi-lo)/(hi+lo),lambda_min=lo,lambda_max=hi)

def solve(p,cfg):
    diag=cfg['kind']=='diag'
    a=p['index']
    repeat=cfg['repeat']
    seed=20262114+1000*repeat
    cap=cfg['rank_cap']
    direct=cfg['arm']=='direct'
    if p['b'].device.type=='cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    if diag:
        A=diagnostic_action(p)
        cond=parameters(p)
        assert np.allclose(A(as_np(_dense(p['b']))), as_np(_dense(p['action'](p['b']))),atol=1.e-12,rtol=2.e-12)
    trace=[] if diag else [dict(step=0,cycle=0,residual=1.,sketch_residual=1.,seconds=0.)]
    ranks=[]
    start=_stamp()
    local=new_round(seed,cap)
    final=new_round(seed+1000003,cap)
    gb=p['power'](p['b'],a)
    gn=stable_norm(gb)
    x0,x,g=None,None,gb
    image=power_mpo(p['local'],a+1,p.get('gate')) if direct else None
    proj=steps=cycles=0
    status='iteration_limit'
    time_cols=time_orth=time_ls=time_reco=time_verify=0.
    while steps<cfg['maxit']:
        cycles+=1
        cycle_seed=seed+31+100003*(cycles-1)
        S=make_maps(p,cfg['rows'],cycle_seed)
        theta=make_maps(p,480,cycle_seed+28) if cfg['arm']=='pick4' else None
        beta=stable_norm(g)
        if beta==0: raise ArithmeticError('Unexpected zero cycle residual')
        sg=as_np(S.apply(g))
        sgn=la.norm(sg if x0 is None else as_np(S.apply(gb)))
        if sgn==0: raise ArithmeticError('Zero sketched RHS')
        basis=[g.scaled(1./beta)]
        aux=[]
        sq=[] if direct else [as_np(S.apply(basis[0]))]
        if diag:
            gv=as_np(_dense(g))
            Q=[as_np(_dense(basis[0]))]
        ranks.append(max(basis[0].ranks))
        width=min(cfg['m'],cfg['maxit']-steps)
        H=np.zeros((width+a+1,width+a))
        cols=[]
        for j in range(width+a):
            tic=_stamp()
            v,added=gram_step(p,basis,H,j,local,cfg,aux,theta)
            proj+=added
            time_orth+=_stamp()-tic
            tic=_stamp()
            broken=v is None
            if broken:
                if diag: raise ArithmeticError('Breakdown in non-broken diagnostics')
                k=min(j+1,width)
                if direct:
                    for i in range(len(cols),k):
                        cols.append(as_np(apply_operator_chain(S,image,basis[i],1)))
                    W=np.column_stack(cols)
                else:
                    W=np.column_stack(sq)@np.linalg.matrix_power(H[:j+1,:j+1],a+1)[:,:k]
            else:
                basis.append(v)
                ranks.append(max(v.ranks))
                if not direct: sq.append(as_np(S.apply(v)))
                if diag: Q.append(as_np(_dense(v)))
                if j<a:
                    time_cols+=_stamp()-tic
                    continue
                k=j+1-a
                if direct:
                    col=as_np(apply_operator_chain(S,image,basis[k-1],1))
                else:
                    col=np.column_stack(sq)@new_column(H,j,a)
                cols.append(col)
                W=np.column_stack(cols)
            time_cols+=_stamp()-tic
            tic=_stamp()
            y,_,lsrank,sv=la.lstsq(W,sg,lapack_driver='gelsd')
            sk=float(la.norm(sg-W@y)/sgn)
            time_ls+=_stamp()-tic
            if not math.isfinite(sk): raise ArithmeticError('Nonfinite model')
            if diag:
                # A fresh reconstruction of each prefix. Its random stream
                # starts just as if this were the only check of the cycle.
                rr=new_round(seed+1000003,cap)
                x=reconstruct(None,basis[:k],y,rr,cfg['eps_x'])
                obs=evaluate_bounds(A,a,k,np.column_stack(Q),H[:j+2,:j+1],
                                    np.column_stack(sq),gv,sg,y,as_np(_dense(x)),
                                    cond['omega'],cond['contraction'])
                chk=independent(p,x)
                if not np.isclose(obs['true_residual'],chk,rtol=1.e-6,atol=2.e-11):
                    raise ArithmeticError((obs['true_residual'],chk))
                obs.update(step=k,independent=chk,basis_rank=max(v.ranks),solution_rank=max(x.ranks),
                           natural_fallbacks=rr.stats['natural_fallbacks'],reconstruction_forced=rr.stats['forced_calls'],basis_forced=local.stats['forced_calls'])
                trace.append(obs)
                if k==width:
                    status='diagnosed'
                    steps=k
                    break
                continue
            if not (broken or k==width or sk<=cfg['tol'] or _stamp()-start>=cfg['seconds']):
                continue
            tic=_stamp()
            x=reconstruct(x0,basis[:k],y,final,cfg['eps_x'])
            time_reco+=_stamp()-tic
            tic=_stamp()
            r=core.ttn_axpy(p['b'],p['action'](x),-1.,eps=None)
            g=p['power'](r,a)
            actual=stable_norm(g)/gn
            time_verify+=_stamp()-tic
            steps+=k
            trace.append(dict(cycle=cycles,step=steps,seconds=_stamp()-start,
                              residual=actual,sketch_residual=sk,ls_rank=int(lsrank),
                              basis_rank=max(ranks),solution_rank=max(x.ranks),breakdown=broken,
                              projections=proj,rounds=local.stats['calls'],seed=cycle_seed))
            if actual<=cfg['tol']: status='converged'
            elif _stamp()-start>=cfg['seconds']: status='time_limit'
            x0=x
            break
        if diag or status!='iteration_limit': break
    elapsed=_stamp()-start
    peak_alloc=torch.cuda.max_memory_allocated() if p['b'].device.type=='cuda' else 0
    tic=_stamp()
    measured=independent(p,x)
    audit=_stamp()-tic
    if not diag:
        if abs(measured-actual)>max(1.e-10,1.e-5*actual):
            status='check_disagreement'
        elif status=='converged' and measured>cfg['tol']: status='tolerance_missed'
    return dict(**cfg,seed=seed,trace=trace,status=status,cycles=cycles,
                online=None if diag else elapsed,diagnostic_seconds=elapsed if diag else None,
                independent_check_s=audit,residual=measured,steps=steps,
                projections=proj,rounds=local.stats['calls'],peak_rank=max(ranks),peak_bytes=peak_alloc,
                basis_natural_fallbacks=local.stats['natural_fallbacks'],final_natural_fallbacks=final.stats['natural_fallbacks'],
                forced_local=local.stats['forced_calls'],forced_final=None if diag else final.stats['forced_calls'],
                final_rounds=None if diag else final.stats['calls'],model_info=p['metadata'],
                condition=cond if diag else None,
                split_seconds=None if diag else dict(columns=time_cols,arnoldi=time_orth,
                      ls=time_ls,reconstruction=time_reco,true_check=time_verify))

def serialize(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False,
                      default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist()).encode()

@torch.inference_mode()
def run():
    spec=json.loads((ROOT/'jobs.json').read_text(encoding='utf-8'))
    dev='cpu' if spec['smoke'] else 'cuda'
    gpu='CPU' if dev=='cpu' else torch.cuda.get_device_name(0)
    if spec['gpu'] not in gpu:
        raise RuntimeError('Incorrect GPU '+gpu)
    torch.set_default_dtype(torch.float64)
    core.configure_tt(dev)
    jobs=spec['jobs']
    prev=None
    for job in jobs:
        key=(job['case'],job['n'],job['d'])
        if prev!=key:
            p=build(*key,dev)
            check=precheck(p)
            if not spec['smoke'] and job['kind']=='perf':
                assert p['metadata']['operator_hash']=='140a2cb37e5ed72a827b5e3725209c7bad8b1dc70b79abc43ee34abddc70d1fa'
                assert p['metadata']['rhs_hash']=='e96d5a6ed3e553f1340e71dfe39298d6375e3dfb7c7fac78d8b1046fb9d03260'
            print('CHECK',key,max(check.values()),gpu,flush=True)
            if dev=='cuda':
                warm=build(key[0],8,3,dev)
                for arm in (['w2','direct','pick4'] if job['kind']=='perf' else ['w2']):
                    solve(warm,dict(job,m=2,maxit=2,arm=arm))
            prev=key
        print('START',job['id'],flush=True)
        gc.collect()
        if dev=='cuda': torch.cuda.empty_cache()
        r=solve(p,job)
        r.update(gpu=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,
                 audit=check,source_hash=spec['hash'])
        body=serialize(r)
        print('RESULT',hashlib.sha256(body).hexdigest(),base64.b64encode(zlib.compress(body,9)).decode(),flush=True)
        print('DONE',job['id'],r['status'],r['steps'],'%.4g'%r['residual'],
              '%.2fs'%(r['online'] or r['diagnostic_seconds']),flush=True)

if __name__=='__main__':
    run()
