"""Run one complete bundle using a single GPU and serialize each run immediately."""
import base64, json, sys, os, hashlib, time, traceback, zlib, gc, math
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'experiments'/'tt_m7_comparison_20261114'))
from engine import core, torch
from suite_models import build, precheck, _dense
from suite_dense import dense
from suite_projection import build_projection
from suite_solver import tensor
import numpy as np


def simple(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def compact(r):
    # Omit per-candidate QR flops and selector permutations; preserve TT ranks
    # and actual check points. All raw curves are stored in the notebook.
    for k in ['selected_indices','candidate_indices']:
        r.get('stats',{}).pop(k,None)
    for key in ('local_round_stats','final_round_stats'):
        stats=r.get('stats',{}).get(key,{})
        for k in list(stats):
            if isinstance(stats[k],(list,dict,tuple)):
                del stats[k]
    for t in r['trace']:
        for k in ['check_s','main_map_s','aux_map_s','selector_s','main_ls_s',
                  'reconstruction_s','sv_ratio','n_checks','forced_splits','final_forced_splits']:
            t.pop(k,None)
    return r


def verify(p,r):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start=time.perf_counter()
    op=p['A_operator']
    b=_dense(p['b'])
    x=r.pop('_solution')
    if not torch.is_tensor(x):
        x=_dense(x)
    u=b-op@x
    for _ in range(p['index']):
        u,b=op@u,op@b
    norm=torch.linalg.vector_norm
    chk=float(norm(u)/norm(b))
    err=None
    if p['x_ref'] is not None:
        reference=_dense(p['x_ref'])
        err=float(norm(x-reference)/norm(reference))
    if not math.isfinite(chk):
        raise FloatingPointError('Independent full residual is not finite')
    r.update(dense_check=chk,rel_error=err,verification_seconds=time.perf_counter()-start)
    if abs(chk-r['residual']) > max(2.e-10,chk*1.e-5):
        r['status']='verification_mismatch'
    if r['status']=='converged' and chk>r['config']['tol']:
        r['status']='tolerance_missed'


@torch.inference_mode()
def run():
    job=json.loads((root/'config.json').read_text(encoding='utf8'))
    dev=job['device']
    small=dev=='cpu'
    gpu='CPU' if small else torch.cuda.get_device_name()
    if not small and not any(name in gpu for name in ['A100','L4','T4']):
        raise RuntimeError('Unexpected GPU: '+gpu)
    torch.set_default_dtype(torch.float64)
    core.configure_tt(dev)
    environment=dict(gpu=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,
                     dtype='torch.float64',threads=torch.get_num_threads())
    print('SUITE_DEVICE',gpu,job['N'],flush=True)
    for case in job.pop('cases'):
        p=build(case,job['n'],job['d'],dev)
        audit=precheck(p)
        print('SUITE_CHECK',case,p['index'],max(audit.values()),flush=True)
        if not small:
            warm=build(case,5,3,dev)
            base=dict(job,n=5,d=3,N=125,maxit=4,period=4,rank_cap=8)
            for name in ('hist','q4','det','orig','x5'):
                tensor(warm,dict(base,strategy=name),build_projection)
            del warm
        for name in job['arms']:
            if [case,name] not in job['only']:
                continue
            cfg=dict(job,strategy=name,restart=40 if name=='dgmres40' else None)
            cfg.pop('arms')
            gc.collect()
            if not small:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            print('SUITE_START',case,name,flush=True)
            try:
                r=dense(p,cfg) if name.startswith('dgmres') else tensor(p,cfg,build_projection)
                if not small:
                    r['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
                r.update(case=case,method=name,config=cfg,env=environment,precheck=audit,problem=p['metadata'])
                verify(p,r)
                data=json.dumps(compact(r),separators=(',',':'),default=simple,allow_nan=False).encode()
                if not small:
                    print('SUITE_RECORD',case,name,hashlib.sha256(data).hexdigest(),
                          base64.b64encode(zlib.compress(data,9)).decode(),flush=True)
                print('SUITE_DONE',case,name,r['status'],r['steps'],'%.4fs'%r['online'],
                      '%.6e'%r['dense_check'],r['peak_rank'],len(data),flush=True)
                if small and r['status']=='verification_mismatch':
                    raise ArithmeticError((r['residual'],r['dense_check']))
                del r
            except Exception:
                print('SUITE_FAILED',case,name,traceback.format_exc()[-1300:],flush=True)
                if small:
                    raise
    print('SUITE_FINISHED',flush=True)


if __name__=='__main__':
    run()
