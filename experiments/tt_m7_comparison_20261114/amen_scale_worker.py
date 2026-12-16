"""Paired CPU experiments with a common projected-solution error target."""
import sys, math, time, json, traceback, gc, statistics
from pathlib import Path
from amen20_worker import core, torch, np, stable_norm, serial, problem, project, tensor, residual_norm
from scale_amen_impl import run_amen
from amen20_reference import build_reference
now=time.perf_counter


def store(path,record):
    temp=path.with_suffix('.part')
    temp.write_text(json.dumps(record,default=serial,indent=1,allow_nan=False),encoding='utf8')
    temp.replace(path)


def reference(case,p,pi,one,ref,smoke):
    t=now()
    if ref is None:
        ref,audit=build_reference(p,pi,case)
    else:
        f=project(p['b'],one,pi)
        audit=dict(method='analytic_repair',centered_rel=residual_norm(f,p['powers'][1],ref)/stable_norm(f),
                   null_rel=abs(float(core.ttn_inner(pi,ref)))*math.sqrt(math.prod(p['shape']))/stable_norm(ref))
    if smoke:
        from suite_models import _dense
        from functools import reduce
        n,d=p['shape'][0],len(p['shape'])
        I=np.eye(n)
        A=sum(reduce(np.kron,[I]*i+[m.numpy()]+[I]*(d-1-i)) for i,m in enumerate(p['local']))
        J=np.outer(np.ones(n**d),_dense(pi).numpy().ravel())
        b=_dense(p['b']).numpy().ravel()
        exact=np.linalg.solve(A+J,b-J@b)
        audit['dense_ref_error']=np.linalg.norm(_dense(ref).numpy().ravel()-exact)/np.linalg.norm(exact)
        assert audit['dense_ref_error']<1.e-10
    assert audit['centered_rel']<1.e-9 and audit['null_rel']<1.e-9
    audit['elapsed']=now()-t
    return ref,audit


def trial(p,pi,one,ref,method,cfg):
    refnorm=stable_norm(ref)
    inspect_time=0.
    n,d=cfg['n'],cfg['d']
    def assess(u):
        nonlocal inspect_time
        t=now()
        # Compare u to a shifted copy of the reference. No change to the iterate.
        shifted=core.ttn_axpy(ref,one,float(core.ttn_inner(pi,u)),eps=None)
        err=stable_norm(core.ttn_axpy(u,shifted,-1.,eps=None))/refnorm
        inspect_time+=now()-t
        return {'eta':err}
    gc.collect()
    if method=='amen':
        t=now()
        rhs=core.ttn_round(project(p['b'],one,pi),1.e-14)
        prep=now()-t
        observations=[]
        def monitor(u):
            val=assess(u)
            observations.append(inspect_time)
            return val
        r=run_amen(p,pi,rhs,cfg,monitor)
        u=r.pop('_solution')
        r.pop('residual')
        r.update(monitored_s=r['seconds']+prep,seconds=r['seconds']+prep-inspect_time,
                 check_s=inspect_time,extra_reconstruction_s=0.,pre_error=r['trace'][-1]['eta'])
        for row,spent in zip(r['trace'],observations):
            row['solution_rel']=row.pop('eta')
            row['monitored_s']=row['seconds']+prep
            row['seconds']=row['monitored_s']-spent
    else:
        r=tensor(p,dict(cfg,assess=assess))
        u=r.pop('_solution')
    start=now()
    x=project(u,one,pi)
    proj=now()-start
    r['seconds']+=proj
    r['monitored_s']+=proj
    # Independent verification, after timing. No diagnostic feeds back into the solve.
    t=now()
    error=stable_norm(core.ttn_axpy(x,ref,-1.,eps=None))/refnorm
    if abs(error-r['pre_error'])>max(5e-11,error*1e-5):
        raise ArithmeticError('Mismatch between monitored and returned solution')
    g=p['action'](p['b'])
    eta=residual_norm(g,p['powers'][2],x)/stable_norm(g)
    null=abs(float(core.ttn_inner(pi,x)))*math.sqrt(n**d)/stable_norm(x)
    rank=max(x.ranks)
    r['peak_rank']=max(r['peak_rank'],rank)
    success=(r['status']=='converged' and error<=cfg['tol'] and r['peak_rank']<=cfg['rank_cap']
             and r['monitored_s']<=cfg['seconds'])
    assert all(a['solution_rel']>cfg['tol'] for a in r['trace'][:-1])
    assert abs(r['monitored_s']-r['seconds']-r['check_s']-r['extra_reconstruction_s'])<1e-6
    assert r['seconds']>0 and r['monitored_s']>=r['seconds']
    r.update(projection_count=1,projection_s=proj,solution_rel=error,rank=rank,ranks=list(x.ranks),
             success=success,eta=eta,null_rel=null,check_only_s=now()-t,reference_monitor_s=inspect_time)
    if cfg['smoke']:
        from suite_models import _dense
        v=_dense(ref).numpy()
        dense=np.linalg.norm(_dense(x).numpy()-v)/np.linalg.norm(v)
        assert abs(dense-error)<1.e-10
        r['dense_error']=dense
    return r


@torch.no_grad()
def main():
    cfg=json.loads(Path('config.json').read_text(encoding='utf8'))
    torch.set_default_dtype(torch.float64)
    core.configure_tt('cpu')
    torch.set_num_threads(1)
    out=Path(sys.argv[1])
    name=cfg['case']
    assert cfg['device']=='cpu'
    if not cfg['smoke']:
        p,pi,one,ref=problem(name,4,3)
        ref,_=reference(name,p,pi,one,ref,False)
        for m in cfg['methods']:
            trial(p,pi,one,ref,m,dict(cfg,n=4,d=3,maxit=2,nswp=1,seed=137))
    for n,d in cfg['sizes']:
        prefix=f'{name}_n{n}_d{d}_'
        print('MODEL',prefix,flush=True)
        p,pi,one,ref=problem(name,n,d)
        ref,audit=reference(name,p,pi,one,ref,cfg['smoke'])
        for seed in cfg['seeds']:
            for m in (cfg['methods'] if seed%2==0 else cfg['methods'][::-1]):
                file=out/(prefix+m+'_'+str(seed)+'.json')
                if not cfg['smoke'] and file.exists():
                    old=json.loads(file.read_text(encoding='utf8'))
                    if old['source_sha256']!=cfg['source_sha256']:
                        raise ValueError('Configuration changed. Check old record '+file.name)
                    continue
                print('START',file.stem,flush=True)
                start=now()
                try:
                    r=trial(p,pi,one,ref,m,dict(cfg,n=n,d=d,seed=seed))
                    print('DONE',file.stem,r['status'],r['steps'],'%.3fs / %.3fs %.4g rank %d'%(
                           r['seconds'],r['monitored_s'],r['solution_rel'],r['rank']),flush=True)
                except Exception as exc:
                    traceback.print_exc()
                    if cfg['smoke']:
                        raise
                    r=dict(success=False,status='exception',error=repr(exc),monitored_s=now()-start)
                r.update(n=n,d=d,size=str(n**d),case=name,method=m,seed=seed,ref_checks=audit,
                         tol=cfg['tol'],rank_cap=cfg['rank_cap'],cpu=cfg['hardware'],threads=torch.get_num_threads(),
                         config=cfg,source_sha256=cfg['source_sha256'],torch_version=str(torch.__version__))
                store(file,r)
                del r
                gc.collect()

if __name__=='__main__':
    main()
