"""Colab worker for one method and one index-one row-generator experiment."""
import sys
import gc
import json
import base64
import hashlib
import zlib
from pathlib import Path

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'experiments'/'tt_m7_comparison_20261114'))
from engine import core, torch, solve, stable_norm, _stamp
from compare_baselines import baseline, tt
from full_sdgmres import run_full
from chain_models import Problem, apply_mpo
from fast_stencil import ChainOperator

def build(name,n,d,device):
    core.configure_tt(device)
    model=Problem(name,n=n,d=d,seed=20261121)
    op=tuple(t.to(device) for t in model.op)
    b=core.TTN([g.to(device) for g in model.b.cores])
    A=ChainOperator(model,b.cores[0])
    def action(v):
        return apply_mpo(op,v)
    def audit_only(v):
        r=core.ttn_axpy(b,action(v),-1.,eps=None)
        return dict(true_transformed_residual=stable_norm(action(r))/stable_norm(action(b)))
    def digest(cores):
        return hashlib.sha256(b''.join(t.cpu().contiguous().numpy().tobytes() for t in cores)).hexdigest()
    meta=dict(family=name,shape=model.shape,index=1,N=n**d,problem_seed=20261121,
              ranks=[g.shape[-1] for g in op[:-1]],operator_hash=digest(op),
              rhs_hash=digest(b.cores),params=model.params)
    return dict(shape=model.shape,index=1,metadata=meta,action=action,b=b,operator_cores=op,
                A_operator=A,_audit=audit_only)


def precheck(p):
    # Compare separate dense and MPO paths before any solve. Include boundary states.
    b=p['b']
    op=p['A_operator']
    norm=torch.linalg.vector_norm
    full=tt.to_dense(b.cores)
    ref=tt.to_dense(p['action'](b).cores)
    err=float(norm(op@full-ref)/norm(ref))
    ones=torch.ones_like(full)
    zero=float(norm(op@ones)/norm(ones))
    gen=torch.Generator(device='cpu').manual_seed(686)
    probe=core.TTN([torch.randn((1,n,1),generator=gen,dtype=torch.float64).to(b.device)
                    for n in p['shape']])
    f=tt.to_dense(probe.cores)
    exact=tt.to_dense(p['action'](probe).cores)
    e2=float(norm((op@f)-exact)/norm(exact))
    if not max(err,e2,zero) < 2.e-12 or not float(norm(ref))>0:
        raise ArithmeticError((err,e2,zero))
    return dict(rhs=err,random_product=e2,null_action=zero)


def tensor(p,cfg):
    if p['b'].device.type=='cuda':
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    folder=root/'tt_history'
    if folder.exists(): raise FileExistsError(str(folder))
    s=solve(p,cfg,'plain',1,folder)
    x=s.pop('_solution')
    fail=s['failure']
    status=s['status']
    if fail:
        if 'rank cap' in fail['error']:
            status='rank_cap'
        else:
            raise ArithmeticError(fail)
    hist=[json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
    peak=torch.cuda.max_memory_allocated() if p['b'].device.type=='cuda' else 0
    if x is None or not hist:
        raise ArithmeticError(s)
    # Always verify the candidate that generated the final successful log entry.
    start=_stamp()
    op=p['A_operator']
    b=tt.to_dense(p['b'].cores)
    y=tt.to_dense(x.cores)
    norm=torch.linalg.vector_norm
    dense=float(norm(op@(b-op@y))/norm(op@b))
    verify=_stamp()-start
    trace=[dict(step=0,seconds=0.,residual=1.,sketch_residual=1.,kind='initial')]
    for e in hist[1:]:
        trace.append(dict(step=e['iteration'],seconds=e['elapsed_online_seconds'],
                      residual=e['true_transformed_residual'],sketch_residual=e['sketched_relative_residual'],
                      kind=e['event'],rank=e['max_tt_rank']))
    residual=trace[-1]['residual']
    assert abs(dense-residual)<5.e-10,(dense,residual)
    if status=='converged_transformed_residual':
        status='converged' if max(residual,dense,trace[-1]['sketch_residual'])<=cfg['tol'] else 'tolerance_missed'
    if status=='converged' or status=='iteration_limit':
        trace[-1].update(kind='solver_check',seconds=s['online_seconds'])
    return dict(method='tt_sdgmres',status=status,steps=trace[-1]['step'],online=s['online_seconds'],
                extra=s['offline_audit_seconds'],wall=s['total_wall_seconds'],
                residual=residual,rel_error=None,dense_check=dense,trace=trace,
                peak_basis_bytes=s['basis_storage_bytes'],peak_rank=s['max_tt_rank'],
                peak_allocated_bytes=peak,seed=s['seed'],verification_seconds=verify,
                stats=s,sketch_residual=trace[-1]['sketch_residual'])


@torch.inference_mode()
def run(case, method, small):
    cfg=json.loads((root/'config.json').read_text())
    device='cpu' if small else 'cuda'
    if not small and (not torch.cuda.is_available() or torch.cuda.get_device_name()!='NVIDIA L4'):
        raise RuntimeError('NVIDIA L4 required')
    def execute(p,opts,tiny):
        if method=='sdgmres':
            return run_full(p,opts,tiny)
        if method=='tt_sdgmres':
            return tensor(p,opts)
        return baseline(p,opts,method,smoke=tiny)
    print('CHAIN_DEVICE',case,method,'cpu' if small else torch.cuda.get_device_name(),flush=True)
    size=4
    warm=build(case,size,3,device)
    print('WARM_MAP',precheck(warm),flush=True)
    result=execute(warm,dict(cfg,n=size,d=3,N=size**3,maxit=120),True)
    print('WARM',case,method,result['status'],result['residual'],flush=True)
    assert result['status']=='converged',result['status']
    if small:
        return
    del warm,result
    if method=='tt_sdgmres':
        (root/'tt_history').rename(root/'warm_history')
    gc.collect()
    torch.cuda.empty_cache()
    p=build(case,12,7,device)
    audit=precheck(p)
    gc.collect()
    torch.cuda.empty_cache()
    print('CHAIN_START',case,method,tuple(p['shape']),audit,flush=True)
    r=execute(p,cfg,False)
    r.update(case=case,problem=p['metadata'],precheck=audit,
             env=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                 cuda=torch.version.cuda,dtype=str(p['b'].dtype),threads=torch.get_num_threads()))
    raw=json.dumps(r,separators=(',',':'),allow_nan=False).encode()
    print('RESULT_CHAIN',case,method,hashlib.sha256(raw).hexdigest(),base64.b64encode(zlib.compress(raw,9)).decode(),flush=True)
    print('CHAIN_END',case,method,r['status'],r['steps'],r['online'],r['residual'],r['peak_rank'],flush=True)

if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],sys.argv[3]=='--tiny')

