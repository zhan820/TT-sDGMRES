"""Higher-MPO-rank paired TT-DGMRES experiment; independent vector validation."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import sys, time, json, argparse, traceback, hashlib, shutil, platform, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for folder in ('sketch_comparison_20261018','sketch_scaling_20261018',
               'ttstack_paper_sync_20261018','sketch_select_orth_20261019','src_neumann_20261117'):
    sys.path.insert(0,str(ROOT/'experiments'/folder))
import problem_solver as common
from bounded_sketches import make_bounded_sketch
from fused_sketch import apply_operator_chain
from orthogonalization import SketchSelectOrthogonalizer
import numpy as np
import scipy.linalg as la
import torch
import psutil
from threadpoolctl import threadpool_limits, threadpool_info
sys.path.insert(0,str(Path(__file__).resolve().parent))
from problem import setup_problem, tt_to_dense
core=common.core
torch.set_num_threads(1)


def dump(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


def src_extension(p,orth,basis,compressor,eps,timer):
    target=timer.call('selection_sketch',lambda:common._as_numpy(
        apply_operator_chain(orth.sketch,p['operator_cores'],basis[-1],1)))
    raw_norm=float(la.norm(target,check_finite=False))
    if not np.isfinite(raw_norm): raise FloatingPointError('Nonfinite SRC target norm')
    if raw_norm==0: return None,0.
    coeff,diagnostic=timer.call('selection_small',orth.cache.solve,target)
    def select():
        ids=np.argsort(-np.abs(coeff),kind='stable')[:min(orth.budget,len(basis))]
        selected=coeff[ids].copy()
        correction=np.column_stack([orth.cache.columns[int(i)] for i in ids])@selected
        return ids,selected,float(la.norm(correction,check_finite=False))
    ids,selected,correction_norm=timer.call('selection_small',select)
    coefficient_norm=float(la.norm(coeff,check_finite=False))
    if not np.isfinite(correction_norm) or not np.isfinite(coefficient_norm):
        raise FloatingPointError('Nonfinite SRC correction norm')
    terms=[(p['operator_cores'],basis[-1],1.)]
    terms += [(None,basis[int(i)],-float(c)) for i,c in zip(ids,selected)]
    w=timer.call('round',compressor.sum_products,terms,eps)
    actual=orth._apply(w,timer)
    norm=float(la.norm(actual))
    threshold=100*np.finfo(float).eps*max(raw_norm,correction_norm)
    info=dict(selected_indices=ids.tolist(),selected_coefficients=selected.tolist(),
              post_round_sketch_norm=norm,breakdown_threshold=threshold,**diagnostic)
    orth.steps.append(info)
    if not np.isfinite(norm): raise FloatingPointError('Nonfinite SRC basis norm')
    if norm<=threshold: return None,norm
    if not np.isfinite(1./norm): raise FloatingPointError('SRC normalization overflow')
    v=w.scaled(1./norm)
    timer.call('selection_small',orth.cache.append,actual/norm)
    orth.basis.append(v)
    return v,norm



def compact_exact(x):
    """Two thin QR sweeps remove dimensional redundancy, without truncation."""
    cs=[g.clone() for g in x.cores]
    for j in range(len(cs)-1):
        rl,n,rr=cs[j].shape
        q,r=torch.linalg.qr(cs[j].reshape(rl*n,rr),mode='reduced')
        cs[j]=q.reshape(rl,n,q.shape[1])
        nxt=cs[j+1]
        cs[j+1]=(r@nxt.reshape(rr,-1)).reshape(r.shape[0],nxt.shape[1],nxt.shape[2])
    for j in range(len(cs)-1,0,-1):
        rl,n,rr=cs[j].shape
        q,r=torch.linalg.qr(cs[j].reshape(rl,n*rr).T,mode='reduced')
        cs[j]=q.T.reshape(q.shape[1],n,rr).contiguous()
        prev=cs[j-1]
        cs[j-1]=(prev.reshape(-1,rl)@r.T).reshape(prev.shape[0],prev.shape[1],r.shape[0])
    return core.TTN(cs)


def diagnose(p,x,bd,denom):
    xd=np.asarray(tt_to_dense(x)).reshape(-1)
    ref=np.asarray(tt_to_dense(p['reference'])).reshape(-1)
    residual=bd-p['dense_action'](xd)
    transformed=p['dense_action'](residual)
    q=np.asarray(tt_to_dense(p['constant'])).reshape(-1)
    return dict(transformed_rel_residual=float(la.norm(transformed)/denom),
                drazin_forward_error=float(la.norm(xd-ref)/la.norm(ref)),
                nullleak=float(abs(q@xd)/la.norm(xd)),
                ordinary_rel_residual=float(la.norm(residual)/la.norm(bd)),
                solution_norm=float(la.norm(xd)),
                method='Independent vector contraction and Kronecker term mode products')


def one(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    prep_tick=time.perf_counter()
    p=setup_problem(n=args.n,d=args.d,terms=args.terms,seed=102)
    bd=np.asarray(tt_to_dense(p['b'])).reshape(-1)
    denom=float(la.norm(p['dense_action'](bd)))
    preparation_seconds=time.perf_counter()-prep_tick
    if True:  # Only explicit validation helper may unfold a short vector.
        core.TTN.dense=lambda *a,**k: (_ for _ in ()).throw(AssertionError('Dense tensor forbidden'))
    timer=common._Timer()
    compressor=None
    if args.arm=='src':
        from src_round import SRCRounder
        compressor=SRCRounder(core,args.seed,initial_block=8,increment=8,
                             validation_samples=16,max_rank=args.rank_cap,safety_factor=.5)
    local=common.KRPRounder(core,args.seed,max_rank=args.rank_cap)
    final=common.KRPRounder(core,args.seed+1000003,max_rank=args.rank_cap)
    # Small common warm-up excluded, identical for every subprocess.
    torch.linalg.qr(torch.eye(8,dtype=torch.float64))
    tick=time.perf_counter();x=None;hist=[];basis=[];peak=1;weights=None;failure=None
    status='iteration_limit';attempted=0;checks=0;nextnorm=None
    try:
        S=timer.call('setup',make_bounded_sketch,'otts_r8',p['shape'],args.rows,args.seed+31,
                     max_workspace_bytes=64*1024**2)
        theta=timer.call('setup',make_bounded_sketch,'otts_r8',p['shape'],args.rows,args.seed+59,
                         max_workspace_bytes=64*1024**2)
        orth=SketchSelectOrthogonalizer(common,theta,budget=4)
        g=timer.call('initial',lambda:compact_exact(p['action'](p['b'])))
        gn=timer.call('initial',core.ttn_norm,g)
        sg=timer.call('image_sketch',lambda:common._as_numpy(S.apply(g)))
        sgn=float(la.norm(sg))
        basis=[orth.initialize(g,timer)];columns=[]
        for j in range(args.maxit):
            attempted=j+1
            col=timer.call('image_sketch',lambda:common._as_numpy(
                apply_operator_chain(S,p['operator_cores'],basis[j],2)))
            columns.append(col);W=np.column_stack(columns)
            weights,_,lsrank,singular=timer.call('ls',lambda:la.lstsq(W,sg,cond=None,check_finite=False,lapack_driver='gelsd'))
            sk=float(la.norm(W@weights-sg)/sgn)
            peak=max(peak,max(basis[j].ranks))
            row=dict(iteration=j+1,sketched_relative_residual=sk,peak_basis_rank=peak,
                     basis_ranks=list(basis[j].ranks),numerical_ls_rank=int(lsrank),
                     sigma_min=float(singular[-1]),sigma_max=float(singular[0]),
                     coefficient_norm=float(la.norm(weights)),elapsed=time.perf_counter()-tick)
            if sk<=args.tol:
                x=timer.call('reconstruction',final.sum_round,basis[:j+1],weights.tolist(),args.round_eps)
                def verify():
                    xd=np.asarray(tt_to_dense(x)).reshape(-1)
                    r=bd-p['dense_action'](xd)
                    return float(la.norm(p['dense_action'](r))/denom)
                actual=timer.call('true_check',verify);checks+=1
                row['actual_relative_residual']=actual
                if actual<=args.tol: status='converged'
            hist.append(row)
            with (out/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
            if (j+1)%10==0 or status=='converged':
                print(args.arm,args.seed,j+1,'sk',f'{sk:.3e}','sec',round(row['elapsed'],2),flush=True)
            if status=='converged':break
            if time.perf_counter()-tick>args.seconds:status='time_limit';break
            if j+1==args.maxit:break
            if args.arm=='baseline':
                av=timer.call('matvec',p['action'],basis[j])
                v,nextnorm=orth(av,basis,local,args.round_eps,'pure_rr',timer)
            else:
                v,nextnorm=src_extension(p,orth,basis,compressor,args.round_eps,timer)
            if v is None:status='basis_breakdown';break
            if sum(t.storage*8 for t in basis)+v.storage*8>512*1024**2:
                status='basis_memory_limit';break
            basis.append(v)
        if status!='converged' and weights is not None:
            x=timer.call('reconstruction',final.sum_round,basis[:len(weights)],weights.tolist(),args.round_eps)
    except Exception as exc:
        status='failed';failure=dict(error=repr(exc),traceback=traceback.format_exc())
    elapsed=time.perf_counter()-tick
    mi=psutil.Process().memory_info()
    record=dict(arm=args.arm,seed=args.seed,status=status,iterations=attempted,seconds=elapsed,
                preparation_seconds=preparation_seconds,
                n=args.n,d=args.d,N=args.n**args.d,problem=p['metadata'],rows=args.rows,tol=args.tol,round_eps=args.round_eps,
                peak_basis_rank=peak,peak_process_rss_mib=getattr(mi,'peak_wset',mi.rss)/1024**2,
                timings=dict(timer.times),counts=dict(timer.counts),true_checks=checks,failure=failure,
                round_stats=dict(compressor.stats if compressor else local.stats),
                final_round_stats=dict(final.stats),last_history=hist[-1] if hist else None)
    # Diagnostics do not influence basis, coefficients, or acceptance.
    if x is not None:
        dt=time.perf_counter()
        record['diagnostics']=diagnose(p,x,bd,denom)
        record['diagnostic_seconds']=time.perf_counter()-dt
        np.savez(out/'solution_cores.npz',**{f'core_{i}':t.detach().cpu().numpy() for i,t in enumerate(x.cores)})
    dump(out/'result.json',record)
    print('RESULT',json.dumps(record,ensure_ascii=False),flush=True)


def suite(args):
    out=Path(args.out)
    if (out/'protocol.json').exists():raise FileExistsError('Choose a fresh output directory')
    out.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),Path(__file__).with_name('problem.py'),
             ROOT/'experiments/src_neumann_20261117/src_round.py']
    sources += [ROOT/'experiments'/f for f in [
        'sketch_comparison_20261018/problem_solver.py','sketch_comparison_20261018/sketches.py',
        'sketch_scaling_20261018/bounded_sketches.py','ttstack_paper_sync_20261018/fused_sketch.py',
        'sketch_select_orth_20261019/orthogonalization.py','rounding_comparison_20261016/random_round.py']]
    sources += [Path(common.core.__file__),Path(common.core.__file__).with_name('runtime_setup.py')]
    snap=out/'executed_sources';snap.mkdir()
    hashes={}
    for p in sources:
        hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        shutil.copy2(p,snap/(p.parent.name+'__'+p.name))
    case=setup_problem(n=args.n,d=args.d,terms=args.terms,seed=102)
    proto=dict(vars(args),N=args.n**args.d,problem=case['metadata'],problem_seed=102,source_hashes=hashes,
               dtype='float64',device='CPU',threads=1,cpu=platform.processor(),
               python=platform.python_version(),libraries=dict(torch=torch.__version__,numpy=np.__version__),
               blas=threadpool_info(),base='adopted q=4 pinv sketch-select + implicit KRP sum_round',
               common_stop='sketch<=tol AND true transformed relative residual<=tol',
               timing='sketch setup+initial g+iterations+reconstruction+acceptance; problem construction and validation denominator preparation separately recorded, not timed; post-run diagnostics excluded',
               memory='process peak working set through timed solve, including interpreter and setup, excluding post-run diagnostics',
               rows_policy='same independent outer/selection sketches; compression random streams independent',
               ordering='alternating paired order; sequential subprocesses, no parallel timed solves',
               initial_g='Exact MPO action then two QR sweeps; no numerical rank truncation',
               validation='Independent short dense vectors and local Kronecker actions; no global matrix; validation is timed',
               compared_to_previous='Same q4/KRP/SRC implementations and precision; changed problem; no SRC cache optimization')
    dump(out/'protocol.json',proto)
    for rep in range(args.repeats):
        seed=args.seed+37*rep
        arms=['baseline','src'] if rep%2==0 else ['src','baseline']
        for arm in arms:
            dest=out/f'{arm}_r{rep+1}';dest.mkdir()
            cmd=[sys.executable,'-X','utf8',str(Path(__file__)),'--arm',arm,'--out',str(dest),
                 '--n',str(args.n),'--d',str(args.d),'--terms',str(args.terms),'--seed',str(seed),'--rows',str(args.rows),
                 '--tol',str(args.tol),'--round-eps',str(args.round_eps),'--maxit',str(args.maxit),
                 '--seconds',str(args.seconds),'--rank-cap',str(args.rank_cap)]
            print('START',arm,seed,flush=True)
            with (dest/'run.log').open('w',encoding='utf-8') as f:
                result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
            if (dest/'result.json').exists():
                rec=json.loads((dest/'result.json').read_text(encoding='utf-8'))
                print('END',arm,seed,rec['status'],round(rec['seconds'],3),rec.get('diagnostics'),flush=True)
            else:print('PROCESS FAILED',arm,seed,result.returncode,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--arm',choices=['suite','baseline','src'],default='suite')
    ap.add_argument('--out',required=True);ap.add_argument('--n',type=int,default=6)
    ap.add_argument('--d',type=int,default=5);ap.add_argument('--terms',type=int,default=15);ap.add_argument('--rows',type=int,default=480)
    ap.add_argument('--seed',type=int,default=20261118);ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--tol',type=float,default=1e-9);ap.add_argument('--round-eps',type=float,default=1e-11)
    ap.add_argument('--maxit',type=int,default=200);ap.add_argument('--seconds',type=float,default=600.)
    ap.add_argument('--rank-cap',type=int,default=256)
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        suite(args) if args.arm=='suite' else one(args)
