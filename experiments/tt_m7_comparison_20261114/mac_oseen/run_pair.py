"""The two Fig. 5.8 branches on the same augmented MAC operator."""
import sys, time, json, base64, hashlib, zlib, subprocess, gc, math
from pathlib import Path
import worker as w
import torch
import numpy as np
import scipy.linalg as la
import audit
from model import MAC, halves, grid, small_checks

def transformed(q):
    # All padding entries of the transformed residual are obtained from
    # the two 1D boundary slices. Both norms refer to the stored TT iterate.
    X,C,Y=halves(q)
    C=C.permute(1,0,2)
    u=(X[-1] @ C[[1,3]]) @ Y.T
    v=(Y[-1] @ C[[6,7]].transpose(-1,-2)) @ X.T
    pad=float(u.square().sum()+v.square().sum())
    total=w.stable_norm(q)
    if pad>0.25*total**2:
        # Avoid subtracting nearly equal quantities. Compute each active
        # block's norm from restricted QR factors instead.
        rx=[torch.linalg.qr(t,mode='r').R for t in (X,X[:-1])]
        ry=[torch.linalg.qr(t,mode='r').R for t in (Y,Y[:-1])]
        physical=sum((rx[int(i in [1,3])]@c@ry[int(i in [6,7])].T).square().sum()
                     for i,c in enumerate(C))
        return math.sqrt(float(physical)),total
    return math.sqrt(max(0.,total**2-pad)),total

def solve(p,cfg,show):
    # Reuse the archived Fig. 5.8 TTStack, KRP rounders, Arnoldi updates,
    # least-squares driver and iterate reconstruction.
    direct=cfg['arm']=='direct'
    seed=cfg['seed']
    times=dict(columns=0.,arnoldi=0.,ls=0.,reconstruction=0.,true_check=0.)
    now=w._stamp
    trace=[dict(cycle=0,step=0,seconds=0.,residual=1.,augmented_residual=1.,sketch_residual=1.)]
    gpu=p['b'].device.type=='cuda'
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=now()
    local=w.new_round(seed,cfg['rank_cap'])
    final=w.new_round(seed+1000003,cfg['rank_cap'])
    gb=p['action'](p['b'])
    gn=w.stable_norm(gb)
    g,x0=gb,None
    steps=proj=cycles=peak=post=0
    status='iteration_limit'
    while steps<cfg['maxit']:
        cycles+=1
        cycle_seed=seed+31+100003*(cycles-1)
        S=w.make_maps(p,cfg['rows'],cycle_seed)
        beta=w.stable_norm(g)
        if beta==0: raise ArithmeticError('unexpected zero cycle residual')
        sg=w.as_np(S.apply(g))
        sgn=la.norm(sg if x0 is None else w.as_np(S.apply(gb)))
        if sgn==0: raise ArithmeticError('zero sketched RHS')
        basis=[g.scaled(1./beta)]
        sq=[] if direct else [w.as_np(S.apply(basis[0]))]
        width=min(cfg['m'],cfg['maxit']-steps)
        H=np.zeros((width+2,width+1))
        cols=[]
        peak=max(peak,max(basis[0].ranks))
        for j in range(width+1):
            t=now()
            v,added=w.gram_step(p,basis,H,j,local,cfg,None,None)
            proj+=added
            times['arnoldi']+=now()-t
            t=now()
            broken=v is None
            if not broken:
                basis.append(v)
                peak=max(peak,max(v.ranks))
                post=max(post,max(v.ranks))
                if not direct: sq.append(w.as_np(S.apply(v)))
                if j<1:
                    times['columns']+=now()-t
                    continue
            k=min(j+1,width) if broken else j
            if direct:
                for i in range(len(cols),k):
                    # Two copies of the same MAC MPO, contracted with S and q_i.
                    cols.append(w.as_np(w.apply_operator_chain(S,p['operator_cores'],basis[i],2)))
                W=np.column_stack(cols)
            elif broken:
                W=np.column_stack(sq)@np.linalg.matrix_power(H[:j+1,:j+1],2)[:,:k]
            else:
                cols.append(np.column_stack(sq)@w.new_column(H,j,1))
                W=np.column_stack(cols)
            times['columns']+=now()-t
            t=now()
            y,_,lsrank,sv=la.lstsq(W,sg,lapack_driver='gelsd')
            sk=float(la.norm(sg-W@y)/sgn)
            if not math.isfinite(sk): raise ArithmeticError('nonfinite least squares')
            times['ls']+=now()-t
            if not (broken or k==width or sk<=cfg['tol'] or now()-start>=cfg['seconds']):
                continue
            t=now()
            x=w.reconstruct(x0,basis[:k],y,final,cfg['eps_x'])
            times['reconstruction']+=now()-t
            t=now()
            r=w.core.ttn_axpy(p['b'],p['action'](x),-1.,eps=None)
            g=p['action'](r)
            physical,extended=transformed(g)
            actual=physical/gn
            times['true_check']+=now()-t
            steps+=k
            trace.append(dict(cycle=cycles,step=steps,seconds=now()-start,
                              residual=actual,augmented_residual=extended/gn,
                              sketch_residual=sk,ls_rank=int(lsrank),basis_rank=peak,
                              post_round_rank=post,solution_rank=max(x.ranks),breakdown=broken,
                              projections=proj,rounds=local.stats['calls'],seed=cycle_seed))
            if show:
                print('CYCLE',cfg['arm'],steps,'res=%.8e time=%.2f rank=%d/%d'%
                      (actual,trace[-1]['seconds'],post,max(x.ranks)),flush=True)
            if max(physical,extended)<=cfg['tol']*gn: status='converged'
            elif now()-start>=cfg['seconds']: status='time_limit'
            x0=x
            break
        if status!='iteration_limit': break
    elapsed=now()-start
    peak_bytes=torch.cuda.max_memory_allocated() if gpu else 0
    tic=now()
    check=audit.audit(grid(x),p['nu'])
    verify=now()-tic
    for key in ('residual','augmented_residual'):
        if not math.isclose(check[key],trace[-1][key],rel_tol=1.e-5,abs_tol=1.e-10):
            raise ArithmeticError((key,check,trace[-1]))
    if status=='converged' and check['augmented_residual']>cfg['tol']:
        status='tolerance_missed'
    return dict(**cfg,trace=trace,status=status,cycles=cycles,online=elapsed,
                independent_check_s=verify,residual=check['residual'],steps=steps,
                projections=proj,rounds=local.stats['calls'],peak_rank=peak,peak_bytes=peak_bytes,
                peak_post_round_rank=post,model_info=p['metadata'],audit=check,split_seconds=times,
                basis_natural_fallbacks=local.stats['natural_fallbacks'],
                final_natural_fallbacks=final.stats['natural_fallbacks'],
                forced_local=local.stats['forced_calls'],forced_final=final.stats['forced_calls'],
                final_rounds=final.stats['calls'])

@torch.inference_mode()
def main():
    smoke=sys.argv[1]=='check'
    digest=sys.argv[2]
    dest=Path(sys.argv[3])
    device='cpu' if smoke else 'cuda'
    name='CPU-small-check' if smoke else torch.cuda.get_device_name(0)
    if not smoke and name!='NVIDIA L4': raise RuntimeError('Need NVIDIA L4')
    torch.set_default_dtype(torch.float64)
    w.core.configure_tt(device)
    print('DEVICE',name,torch.__version__,flush=True)
    errors=small_checks(device)
    print('CHECKS',errors,flush=True)
    b=3 if smoke else 12
    problem=MAC(b,1.,device).problem()
    opts=dict(case='mac_oseen',n=2*b**3,shape=problem['shape'],nu=1.,seed=20262114,
              rows=480,rank_cap=200,m=4 if smoke else 40,maxit=9 if smoke else 300,
              tol=1e-8,eps_b=1e-8,eps_x=1e-8,seconds=1000,smoke=smoke,
              gpu=name,source_hash=digest,repeat=0,torch=str(torch.__version__),window=2)
    if not smoke:
        warm=MAC(3,1.,device).problem()
        for arm in ['direct','w2']:
            solve(warm,dict(opts,arm=arm,maxit=3,m=2),False)
        del warm
        print('WARMUP_OK',flush=True)
    for arm in ['direct','w2']:
        gc.collect()
        if not smoke: torch.cuda.empty_cache()
        path=dest/('run_'+arm+'.json')
        if path.exists():
            raw=path.read_bytes()
            a=json.loads(raw)
            if a['source_hash']!=digest or a['arm']!=arm or a['gpu']!=name:
                raise ValueError('existing file has a different configuration')
        else:
            print('START',arm,flush=True)
            a=solve(problem,dict(opts,arm=arm),True)
            a['checks']=errors
            raw=w.serialize(a)
            path.with_suffix('.part').write_bytes(raw)
            path.with_suffix('.part').replace(path)
        print('DONE',arm,a['steps'],a['status'],a['online'],a['audit'],flush=True)
        if not smoke:
            print('ARCHIVE_ROW',hashlib.sha256(raw).hexdigest(),
                  base64.b64encode(zlib.compress(raw,9)).decode(),flush=True)
    print('PAIR_COMPLETE',name,flush=True)
if __name__=='__main__': main()
