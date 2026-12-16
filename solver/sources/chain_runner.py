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
        elif 'out of memory' in fail['error'].lower():
            status='gpu_memory_limit'
            torch.cuda.empty_cache()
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
                      kind=e['event'],rank=e['basis_rank'],solution_rank=e['solution_rank'],basis_bytes=e['basis_bytes'],
                      **{a:e[a] for a in ('main_map_s','aux_map_s','selector_s','main_ls_s','check_s','n_checks','forced_splits','forced_calls','final_forced_splits','final_forced_calls',
                                         'at_limit_calls','last_basis_rank','ls_rank','sv_ratio','max_arnoldi_relative_defect')}))
    residual=trace[-1]['residual']
    assert abs(dense-residual)<5.e-10,(dense,residual)
    if status=='converged_transformed_residual':
        status='converged' if max(residual,dense,trace[-1]['sketch_residual'])<=cfg['tol'] else 'tolerance_missed'
    if status in ('converged','iteration_limit'):
        trace[-1].update(kind='solver_check',seconds=s['online_seconds'])
    if fail: print('TT_LIMIT',fail['phase'],fail['error'][:240],flush=True)
    return dict(method='tt_sdgmres',status=status,steps=trace[-1]['step'],online=s['online_seconds'],
                extra=s['offline_audit_seconds'],wall=s['total_wall_seconds'],
                residual=residual,rel_error=None,dense_check=dense,trace=trace,
                peak_basis_bytes=s['basis_storage_bytes'],peak_rank=s['max_tt_rank'],
                peak_allocated_bytes=peak,seed=s['seed'],verification_seconds=verify,
                stats=s,sketch_residual=trace[-1]['sketch_residual'])




def worker(case,strategy,gpu):
    cfg=json.loads((root/'config.json').read_text())
    device=cfg['device']
    small=device=='cpu'
    if small:
        assert cfg['n']<=4 and cfg['maxit']<=20
    else:
        assert gpu==torch.cuda.get_device_name() and cfg['rank_cap']==200
    eps={'markov':1e-8,'overflow':1e-6}[case]
    cfg.update(round_eps=eps,solution_eps=eps,
               main_rows=100 if strategy=='both100' else 480,
               aux_rows=480 if strategy=='base' else 100)
    warm=build(case,4,3,device)
    precheck(warm)
    check=tensor(warm,dict(cfg,n=4,d=3,N=64,maxit=5))
    assert check['steps']==5 and abs(check['dense_check']-check['residual'])<5e-10
    (root/'tt_history').rename(root/'warm_history')
    del check,warm
    gc.collect()
    if not small:
        torch.cuda.empty_cache()
    p=build(case,cfg['n'],cfg['d'],device)
    audit=precheck(p)
    gc.collect()
    if not small:
        torch.cuda.empty_cache()
    r=tensor(p,cfg)
    r.update({name:r['stats'][name] for name in ('main_map_s','aux_map_s','selector_s','main_ls_s','check_s','n_checks')})
    r.update(case=case,strategy=strategy,main_rows=cfg['main_rows'],aux_rows=cfg['aux_rows'],problem=p['metadata'],config=cfg,precheck=audit,
             round_eps=eps,rank_cap=cfg['rank_cap'],maxit=cfg['maxit'],seconds_limit=cfg['seconds'],
             env=dict(gpu=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,
                      dtype=str(p['b'].dtype),threads=torch.get_num_threads()))
    b=json.dumps(r,allow_nan=False,separators=(',',':')).encode()
    print('ROWS_RECORD',case,strategy,hashlib.sha256(b).hexdigest(),base64.b64encode(zlib.compress(b,9)).decode(),flush=True)

if __name__=='__main__':
    torch.inference_mode()(worker)(*sys.argv[1:])
