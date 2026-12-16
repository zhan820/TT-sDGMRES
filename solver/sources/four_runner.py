"""Worker for one measured method. Packaged by compare_four.py."""
import sys
import json
import base64
import hashlib
import gc
import time
import zlib
import math
import platform
from pathlib import Path

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'experiments'/'tt_m7_comparison_20261114'))
from engine import core, torch, solve, audit, operator_audit, make_problem, stable_norm, _stamp
from product_space import product_space, lift
from compare_baselines import baseline, NeumannOperator, tt

def center(p,x):
    z=p['constant']
    return core.ttn_axpy(x,z,-core.ttn_inner(z,x),eps=None)

def relative(p,x,denom):
    rhs=core.ttn_axpy(p['b'],p['action'](x),-1.,eps=None)
    return rhs,stable_norm(p['action'](rhs))/denom

def verify(p,x):
    # This separate stencil check and solution error are never used by the iteration.
    start=_stamp()
    a=NeumannOperator(p['shape'],[1.]*len(p['shape']),p['b'].cores[0])
    norm=torch.linalg.vector_norm
    b=tt.to_dense(p['b'].cores)
    ref=tt.to_dense(p['reference'].cores)
    y=tt.to_dense(x.cores)
    res=float(norm(a@(b-a@y))/norm(a@b))
    err=float(norm(y-ref)/norm(ref))
    return res,err,_stamp()-start

def random_method(p,cfg,method,folder):
    projected=method=='projected_tt_sdgmres'
    stages=[]
    trace=[dict(step=0,seconds=0.,residual=1.,kind='initial')]
    online=extra=0.
    total=0
    info={}
    def stage(data,transform,opts,label):
        nonlocal online,extra,total
        if projected:
            # Called solely inside the engine's excluded diagnostic timer.
            data=dict(data,_audit=lambda xx: audit(p,transform(xx)))
        where=folder/label
        s=solve(data,opts,'plain',1,where)
        x=s.pop('_solution')
        if x is None or s['failure']:
            raise ArithmeticError((label,s['failure']))
        hist=[json.loads(line) for line in (where/'history.jsonl').read_text().splitlines()]
        for item in hist[1:]:
            trace.append(dict(step=total+item['iteration'],seconds=online+item['elapsed_online_seconds'],
                              residual=item['true_transformed_residual'],kind=label,
                              sketch_residual=item['sketched_relative_residual'],rank=item['max_tt_rank']))
        s['stage']=label
        s['stage_tolerance']=opts['tol']
        stages.append(s)
        online+=s['online_seconds']
        extra+=s['offline_audit_seconds']
        total+=s['last_completed_iteration']
        return x
    if not projected:
        x=stage(p,None,cfg,'plain')
        residual=stages[0]['last_metrics']['true_transformed_residual']
    else:
        start=_stamp()
        denom=stable_norm(p['action'](p['b']))
        U,small,info=product_space(p,levels=2)
        online=_stamp()-start
        info['setup_seconds']=online
        convert=lambda xx:center(p,lift(U,xx))
        small_x=stage(small,convert,dict(cfg,seconds=cfg['seconds']-online),'projected')
        start=_stamp()
        x=convert(small_x)
        rhs,residual=relative(p,x,denom)
        info.update(compressed_steps=total,initial_residual=residual,correction_steps=0)
        online+=_stamp()-start
        if cfg['tol']<residual and online<cfg['seconds'] and total<cfg['maxit']:
            # Use the same original absolute target. The correction uses
            # a fresh copy of the archived solver in the full TT space.
            start=_stamp()
            anchor=x
            if residual>=1.:
                anchor=p['constant'].scaled(0.)
                rhs=p['b']
            accept=cfg['tol']*denom/stable_norm(p['action'](rhs))
            combine=lambda xx:center(p,core.ttn_axpy(anchor,xx,1.,eps=None))
            online+=_stamp()-start
            opts=dict(cfg,tol=accept,seconds=max(.001,cfg['seconds']-online),
                      maxit=cfg['maxit']-total)
            dx=stage(dict(p,b=rhs),combine,opts,'correction')
            start=_stamp()
            x=combine(dx)
            _,residual=relative(p,x,denom)
            online+=_stamp()-start
            info['correction_steps']=total-info['compressed_steps']
    if trace[-1]['step']!=total: raise ArithmeticError('Missing last candidate')
    trace[-1].update(seconds=online,residual=residual,kind='solver_check')
    peak=torch.cuda.max_memory_allocated() if p['b'].device.type=='cuda' else 0
    dense,error,verification=verify(p,x)
    if abs(dense-residual)>5e-12: raise ArithmeticError((dense,residual))
    status=stages[-1]['status']
    if status=='converged_transformed_residual':
        status='converged' if max(dense,residual)<=cfg['tol'] else 'original_tolerance_missed'
    return dict(method=method,steps=total,status=status,residual=residual,rel_error=error,
                peak_rank=max(s['max_tt_rank'] for s in stages),peak_allocated_bytes=peak,
                peak_basis_bytes=max(s['basis_storage_bytes'] for s in stages),
                seed=cfg['seeds'][0],online=online,extra=extra,wall=online+extra,
                verification_seconds=verification,trace=trace,dense_check=dense,
                stages=stages,projection=info,device=str(p['b'].device))

def run(method,local=False):
    cfg=json.loads((root/'config.json').read_text())
    if not local:
        if not torch.cuda.is_available() or torch.cuda.get_device_name()!='NVIDIA L4':
            raise RuntimeError('This comparison requires NVIDIA L4')
        print('GPU:',torch.cuda.get_device_name(),method,flush=True)
    def execute(p,opts,where,tiny):
        if method=='sdgmres':
            from full_sdgmres import run_full
            return run_full(p,opts,tiny)
        if method in ('dgmres','tt_dgmres','fast_dgmres'):
            return baseline(p,opts,method,smoke=tiny)
        if p['b'].device.type=='cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        return random_method(p,opts,method,where)

    warm=execute(make_problem(5,3,102),dict(cfg,n=5,d=3,N=125,maxit=48),root/'warm',True)
    print('WARMUP',method,warm['status'],warm['residual'],warm['steps'],flush=True)
    if warm['status']!='converged': raise ArithmeticError('Warmup')
    if local:
        return
    del warm
    gc.collect()
    torch.cuda.empty_cache()
    p=make_problem(12,7,102)
    audit_info=operator_audit(p)
    for k,v in json.loads((root/'audit.json').read_text()).items():
        if type(v)==float: assert math.isclose(audit_info[k],v,rel_tol=1e-11,abs_tol=1e-13)
        else: assert v==audit_info[k],k
    assert all(v.device.type=='cuda' and v.dtype==torch.float64
               for v in [p['b'],p['reference'],p['constant'],*p['operator_cores']])
    rhs_hash=hashlib.sha256(b''.join(g.cpu().numpy().tobytes() for g in p['b'].cores)).hexdigest()
    assert rhs_hash=='1db430afa45aa7a21e70e1e223cd6f6b8f0e59e3e5333187404976bca72fc491'
    print('START',method,tuple(p['shape']),rhs_hash[:12],flush=True)
    r=execute(p,cfg,root/'formal',False)
    r.update(problem=audit_info,rhs_sha256=rhs_hash,env=dict(gpu=torch.cuda.get_device_name(),
             cuda=torch.version.cuda,torch=str(torch.__version__),python=platform.python_version(),
             dtype=str(p['b'].dtype),threads=torch.get_num_threads()))
    raw=json.dumps(r,separators=(',',':'),allow_nan=False).encode()
    print('RESULT4',method,hashlib.sha256(raw).hexdigest(),base64.b64encode(zlib.compress(raw,9)).decode(),flush=True)
    print('END',method,r['status'],r['steps'],r['online'],r['residual'],r['peak_rank'],
          r.get('projection',{}).get('reduced_dims'),flush=True)

if __name__=='__main__':
    run(sys.argv[1],sys.argv[2]=='--tiny-cpu')
