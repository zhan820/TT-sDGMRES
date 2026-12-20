"""Post-run physical residuals of unrounded ell=1 candidate combinations.

The original solver and failed final RR reconstruction run unchanged. Passive
hooks retain stored TT bases and least-squares coefficients. Only afterward do
we expand vectors for these bounded-size diagnostics; no dense global matrix
is assembled. These are not residuals of successfully rounded TT solutions.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import csv, hashlib, json, math, sys, time
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/pure_rr_convergence_20261019'))
import solver
from problems import setup_problem
sys.path.insert(0,str(ROOT/'experiments/sketch_scaling_20261018'))
from bounded_sketches import make_bounded_sketch
import numpy as np
import torch
from threadpoolctl import threadpool_limits

OUT=ROOT/'output/experiments/guarded_orth_20261019'


def dense_left(v):
    a=v.cores[0][0].numpy()
    for core in v.cores[1:]:
        a=np.tensordot(a,core.numpy(),axes=([-1],[0]))
    return a[...,0]


def dense_right(v):
    a=v.cores[-1][:,:,0].numpy()
    for core in reversed(v.cores[:-1]):
        a=np.tensordot(core.numpy(),a,axes=([-1],[0]))
    return a[0]


def local_matrices(problem):
    # The existing benchmark MPO is an exact rank-two Kronecker sum.
    return [g[0 if mu==0 else 1,:,:,0].numpy()
            for mu,g in enumerate(problem['operator_cores'])]


def action(x,matrices):
    result=np.zeros_like(x)
    for mu,matrix in enumerate(matrices):
        term=np.tensordot(matrix,x,axes=([1],[mu]))
        result+=np.moveaxis(term,0,mu)
    return result


def power(x,matrices,n):
    for _ in range(n):
        x=action(x,matrices)
    return x


def compensated_add(total,correction,term):
    y=term-correction
    updated=total+y
    correction=(updated-total)-y
    return updated,correction


def diagnostics(p,basis,weights):
    started=time.perf_counter()
    matrices=local_matrices(p)
    reference=dense_left(p['reference'])
    rhs=dense_left(p['b'])
    ax_tt=dense_left(p['action'](p['reference']))
    ax_dense=action(reference,matrices)
    action_difference=float(np.linalg.norm(ax_tt-ax_dense)/np.linalg.norm(ax_tt))
    assert action_difference<1e-12
    denom_vector=power(rhs,matrices,p['index'])
    gtt=solver.common._power(p,p['b'],p['index'],solver.common._Timer())
    denom_difference=float(np.linalg.norm(dense_left(gtt)-denom_vector)/np.linalg.norm(denom_vector))
    assert denom_difference<1e-12
    denom=float(np.linalg.norm(denom_vector))
    xleft=np.zeros(p['shape']);cleft=np.zeros_like(xleft)
    xright=np.zeros_like(xleft);cright=np.zeros_like(xleft)
    xnaive=np.zeros_like(xleft)
    max_basis_reassociation=0.0
    for v,y in zip(basis,weights):
        left=dense_left(v);right=dense_right(v)
        max_basis_reassociation=max(max_basis_reassociation,float(np.linalg.norm(left-right)))
        xleft,cleft=compensated_add(xleft,cleft,float(y)*left)
        xright,cright=compensated_add(xright,cright,float(y)*right)
        xnaive+=float(y)*left
    def errors(x):
        residual=power(rhs-action(x,matrices),matrices,p['index'])
        return dict(transformed_relative_residual=float(np.linalg.norm(residual)/denom),
                    forward_relative_error=float(np.linalg.norm(x-reference)/np.linalg.norm(reference)),
                    ordinary_relative_residual=float(np.linalg.norm(rhs-action(x,matrices))/np.linalg.norm(rhs)),
                    solution_norm=float(np.linalg.norm(x)),
                    nullleak=float(np.linalg.norm([np.sum(dense_left(q)*x) for q in p['null_basis']]))/float(np.linalg.norm(x)))
    return dict(primary=errors(xleft),alternative_core_contraction=errors(xright),
                ordinary_summation=errors(xnaive),
                candidate_reassociation_relative_difference=float(np.linalg.norm(xleft-xright)/np.linalg.norm(xleft)),
                candidate_summation_relative_difference=float(np.linalg.norm(xleft-xnaive)/np.linalg.norm(xleft)),
                max_basis_reassociation_absolute_difference=max_basis_reassociation,
                operator_action_relative_check=action_difference,
                transformed_rhs_relative_check=denom_difference,
                denominator_norm=denom,diagnostic_seconds=time.perf_counter()-started)


def run(old):
    case=old['case'];p=setup_problem(case['n'],case['d'],case['seed'],case['family'])
    sketch=make_bounded_sketch('otts_r8',p['shape'],old['rows'],old['sketch_seed'])
    original_next,original_ls=solver.next_basis,solver.scipy.linalg.lstsq
    saved={}
    def capture_next(av,basis,rounder,eps,style,timer):
        answer=original_next(av,basis,rounder,eps,style,timer)
        saved['basis']=list(basis)+([] if answer[0] is None else [answer[0]])
        return answer
    def capture_ls(*args,**kwargs):
        answer=original_ls(*args,**kwargs)
        saved['weights']=answer[0].copy()
        return answer
    with patch.object(solver,'next_basis',capture_next),patch.object(solver.scipy.linalg,'lstsq',capture_ls):
        result=solver.solve(p,sketch,seed=old['round_seed'],maxit=old['maxit'],tol=old['tol'],
                            round_eps=old['round_eps'],basis_style='pure_rr',final_modes=('whole',),max_seconds=240)
    assert len(result['history'])==len(old['history'])
    for new_step,old_step in zip(result['history'],old['history']):
        for key in ('iteration','sketched_relative_residual','coefficient_norm','coefficient_l1','numerical_ls_rank'):
            assert new_step[key]==old_step[key],(case['name'],old['sketch_seed'],key)
    assert result['reconstructions'][0]['reconstruction_status']==old['reconstructions'][0]['reconstruction_status']=='error'
    assert result['summary']['physical_residual_checks_in_solver']==0
    basis=saved['basis'][:len(saved['weights'])]
    assert len(basis)==len(saved['weights'])
    data=dict(case=case,sketch_seed=old['sketch_seed'],round_seed=old['round_seed'],
              candidate='Unrounded sum of stored TT bases and final LS coefficients',
              iterations=result['summary']['iterations'],
              sketch_relative_residual=result['summary']['sketched_relative_residual'],
              coefficient_l1=float(np.linalg.norm(saved['weights'],1)),
              final_tt_reconstruction='failed, unchanged',
              original_history_matches_exactly=True,**diagnostics(p,basis,saved['weights']))
    with (OUT/'ell1_unrounded_diagnostics.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
    print(f"{case['name']} seed={old['sketch_seed']} actual={data['primary']['transformed_relative_residual']:.8e} "
          f"forward={data['primary']['forward_relative_error']:.8e} "
          f"alternate={data['alternative_core_contraction']['transformed_relative_residual']:.8e}",flush=True)


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    inputs=[json.loads(x) for x in (OUT/'confirmation.jsonl').read_text(encoding='utf-8').splitlines()]
    inputs=[x for x in inputs if x['mode']=='ell1']
    output=OUT/'ell1_unrounded_diagnostics.jsonl'
    done={(x['case']['name'],x['sketch_seed']) for x in map(json.loads,output.read_text(encoding='utf-8').splitlines())} if output.exists() else set()
    with threadpool_limits(limits=1):
        for old in inputs:
            if (old['case']['name'],old['sketch_seed']) not in done:
                run(old)
    results=[json.loads(x) for x in output.read_text(encoding='utf-8').splitlines()]
    flat=[dict(case=r['case']['name'],seed=r['sketch_seed'],iterations=r['iterations'],
               sketch_relative_residual=r['sketch_relative_residual'],**r['primary'],
               alternate_transformed_relative_residual=r['alternative_core_contraction']['transformed_relative_residual'])
          for r in results]
    with (OUT/'ell1_unrounded_diagnostics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    meta=dict(records=len(results),candidate='Before final randomized TT rounding',
              evaluation='Full physical vectors only post-run, Kahan sum; no global dense operator matrix',
              checks='Exact original histories; independent dense/TT operator agreement; left/right TT contraction and naive/Kahan sensitivity',
              source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'ell1_unrounded_protocol.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
