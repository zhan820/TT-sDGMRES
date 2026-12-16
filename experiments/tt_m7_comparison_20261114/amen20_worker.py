"""Run both methods on the same original system. All production data are in TT."""
import gc, sys, time, json, math, traceback
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
sys.modules['amen20_worker']=sys.modules[__name__]
from highdim_worker import make_problem, core, torch, np, stable_norm, serial, tensor, _product
from amen20_solver import run_amen
from suite_models import apply_mpo
clock=time.perf_counter


def residual_norm(f,op,x):
    """Left-to-right QR of f-op*x with no full TT sum or squared-norm cancellation."""
    r=None
    for j,(b,a,v) in enumerate(zip(f.cores,op,x.cores)):
        m=torch.einsum('aijb,cjd->acibd',a,v).reshape(a.shape[0]*v.shape[0],a.shape[1],-1)
        if j==0:
            z=torch.cat([b,-m],dim=2)
        else:
            rb=r[:,:b.shape[0]]@b.flatten(1)
            rm=r[:,b.shape[0]:]@m.flatten(1)
            if j==x.d-1:
                return float(torch.linalg.vector_norm(rb+rm))
            z=torch.cat([rb.view(len(r),b.shape[1],-1),rm.view(len(r),b.shape[1],-1)],dim=2)
        r=torch.linalg.qr(z.flatten(0,1),mode='r').R
    raise ValueError('Need at least two modes')


def problem(case,n,d):
    if case=='convection':
        from pc20_core import model,spectral
        p=model(case,n,d,'cpu')
        pi=_product([torch.as_tensor(spectral(m)[3]) for m in p['local']])
        ref=None
        p['local']=torch.as_tensor(p['local'])
    else:
        p,(ref,pi,_)=make_problem(case,n,d,'cpu')
    one=_product([torch.ones(n)]*d)
    assert abs(float(core.ttn_inner(pi,one))-1)<5.e-13
    for ell,g in zip(p['local'],pi.cores):
        assert float(torch.linalg.norm(g.ravel()@ell))<1.e-9
        assert float(torch.linalg.norm(ell.sum(dim=1)))<1.e-9
    return p,pi,one,ref


def project(x,one,pi):
    return core.ttn_axpy(x,one,-float(core.ttn_inner(pi,x)),eps=None)


def warm(case,cfg):
    p,pi,one,_=problem(case,4,3)
    job=dict(cfg,seed=1234,n=4,d=3,nswp=1,maxit=1,period=1,smoke=True,replay=False)
    f=project(p['b'],one,pi)
    run_amen(p,pi,f,job,lambda x: dict(eta=residual_norm(p['action'](p['b']),p['powers'][2],x)))
    tensor(p,job)


def measurement(p,pi,one,ref,job,method,out):
    seed=job['seed']
    case=job['case']
    first=clock()
    b=p['b']
    f=project(b,one,pi)
    setup_rhs=clock()-first
    g=p['action'](b)
    denom=stable_norm(g)
    def assess(x):
        return dict(eta=residual_norm(g,p['powers'][2],x)/denom)
    def metrics(x):
        return dict(**assess(x),centered_rel=residual_norm(f,p['powers'][1],x)/stable_norm(f),
                    null_rel=abs(float(core.ttn_inner(pi,x)))*math.sqrt(math.prod(p['shape']))/stable_norm(x))
    gc.collect()
    if method=='amen':
        t=clock()
        # Compress the known projected RHS to numerical rank for the AMEn initialization.
        rhs=core.ttn_round(f,1.e-14)
        form=clock()-t+setup_rhs
        denom0=clock()
        g=p['action'](b)
        denom=stable_norm(g)
        form+=clock()-denom0
        rec=run_amen(p,pi,rhs,job,assess)
        for z in rec['trace']:
            z['seconds']+=form
        rec['online']=rec['seconds']+form
        rec['rhs_setup_s']=form
    else:
        rec=tensor(p,job)
        rec['trace_online']=rec['trace']
        rec['trace']=[dict(step=t['step'],seconds=t['seconds'],rank=t.get('solution_rank',0),
                           eta=t['residual'],kind=t['kind']) for t in rec.pop('points')]
    u=rec.pop('_solution')
    t=clock()
    x=project(u,one,pi)
    proj=clock()-t
    vals=metrics(x)
    post=clock()-t
    seconds=rec['online']+post
    rank=max(x.ranks)
    ok=(rec['status']=='converged' and vals['eta']<=job['tol'] and
        vals['null_rel']<=job['tol'] and max(rank,rec['peak_rank'])<=job['rank_cap'] and
        rec.get('sketch_residual',0.)<=job['tol'] and seconds<=job['seconds'])
    rec.update(vals,success=ok,rank=rank,ranks=list(x.ranks),peak_rank=max(rec['peak_rank'],rank),
               seconds=seconds,projection_s=proj,output_check_s=post-proj,solution_rel=None,
               projection_count=1,entry_count=x.storage,initial_eta=rec['trace'][0]['eta'],
               pre_projection_eta=rec['trace'][-1]['eta'],pre_projection_rank=max(u.ranks))
    rec['trace'].append(dict(step=rec['steps'],seconds=seconds,rank=rank,kind='projected',**vals))
    # Independent audit of A(b-Ax) with rank-2 MPO applied twice rather than the power MPO.
    t=clock()
    r=core.ttn_axpy(b,p['action'](x),-1.,eps=None)
    zero=g.scaled(0.)
    eta2=residual_norm(zero,p['powers'][1],r)/denom
    del r
    rec['audit_eta']=eta2
    if abs(eta2-vals['eta'])>max(1.e-10,1.e-5*abs(eta2)) or eta2>job['tol']:
        rec['success']=False
    if ref is not None:
        rec.update(solution_rel=stable_norm(core.ttn_axpy(x,ref,-1.,eps=None))/stable_norm(ref),
                   ref_check=residual_norm(f,p['powers'][1],ref)/stable_norm(f),
                   reference='analytical')
        assert rec['ref_check']<1.e-10
    if job['smoke']:
        from suite_models import _dense
        N=math.prod(p['shape'])
        assert N<=1024
        from functools import reduce
        I=np.eye(job['n'])
        A=sum(reduce(np.kron,[I]*i+[m.numpy()]+[I]*(job['d']-1-i)) for i,m in enumerate(p['local']))
        J=np.outer(np.ones(N),_dense(pi).numpy().ravel())
        b0=_dense(b).numpy().ravel()
        x0=_dense(x).numpy().ravel()
        dense=np.linalg.solve(A+J,b0-J@b0)
        rec['dense_solution_rel']=np.linalg.norm(x0-dense)/np.linalg.norm(dense)
        rec['dense_eta']=np.linalg.norm(A@(b0-A@x0))/np.linalg.norm(A@b0)
        assert abs(rec['dense_eta']-eta2)<1.e-10
        if ref is not None:
            assert abs(rec['dense_solution_rel']-rec['solution_rel'])<1.e-10
    rec['audit_s']=clock()-t
    rec['pre_projection_null']=abs(float(core.ttn_inner(pi,u)))*math.sqrt(math.prod(p['shape']))/stable_norm(u)
    rec['case']=case
    rec['method']=method
    if ref is None:
        np.savez(out/(case+'_'+method+'_'+str(seed)+'.npz'),*[c.numpy() for c in x.cores])
    return rec


@torch.no_grad()
def main():
    cfg=json.loads(Path('config.json').read_text(encoding='utf8'))
    out=Path(sys.argv[1])
    case=cfg['case']
    assert cfg['device']=='cpu' and (cfg['smoke'] or cfg['n']==cfg['d']==20)
    torch.set_default_dtype(torch.float64)
    core.configure_tt('cpu')
    torch.set_num_threads(1)
    print('Runtime',torch.__version__,'CPU',torch.get_num_threads(),flush=True)
    if not cfg['smoke']:
        warm(case,cfg)
    p,pi,one,ref=problem(case,cfg['n'],cfg['d'])
    for seed in cfg['seeds']:
        for method in (cfg['methods'] if seed%2==0 else cfg['methods'][::-1]):
            path=out/(case+'_'+method+'_'+str(seed)+'.json')
            if path.exists() and not cfg['smoke']:
                old=json.loads(path.read_text(encoding='utf8'))
                if old.get('success') or not cfg['retry_failed']:
                    print('SKIP',path.name,old.get('status'),flush=True)
                    continue
            job=dict(cfg,seed=seed,replay=(seed==20261114 or cfg['smoke']))
            print('START',case,method,seed,flush=True)
            t=clock()
            try:
                result=measurement(p,pi,one,ref,job,method,out)
                print('DONE',case,method,seed,*[result[k] for k in
                      ('success','steps','seconds','eta','centered_rel','null_rel','rank','solution_rel')],flush=True)
            except Exception as exc:
                traceback.print_exc()
                if cfg['smoke']:
                    raise
                result=dict(case=case,method=method,seed=seed,success=False,status='failed',
                            error=repr(exc),seconds=clock()-t)
            result.update(config=job,torch_version=str(torch.__version__),cpu_threads=torch.get_num_threads(),
                          size=str(cfg['n']**cfg['d']),seed=seed)
            partial=path.with_suffix('.part')
            partial.write_text(json.dumps(result,allow_nan=False,default=serial,indent=1),encoding='utf8')
            partial.replace(path)
            if result['status']=='failed':
                break

if __name__=='__main__':
    main()
