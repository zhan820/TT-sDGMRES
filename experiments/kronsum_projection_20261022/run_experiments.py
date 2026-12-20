"""Core-only projection experiments with analytic and independent oracles."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import csv
import gc
import hashlib
import json
import math
import random
import shutil
import statistics
import time
from pathlib import Path
import projection as subject  # Runtime setup before torch/numpy.
from threadpoolctl import threadpool_limits

torch,ROOT = subject.torch,subject.ROOT
OUT=ROOT/'output/experiments/kronsum_projection_20261022'


def norm_local(x):
    return float(torch.linalg.vector_norm(x)/math.sqrt(x.shape[0]))


def traceless_random(n,generator):
    m=torch.randn(n,n,dtype=torch.float64,generator=generator)
    m-=torch.trace(m)/n*torch.eye(n,dtype=torch.float64)
    return m/norm_local(m)


def product_mpo(matrices):
    return tuple(m[None,:,:,None].clone() for m in matrices)


def pair_mpo(matrices):
    """Sum of all adjacent two-mode interactions, normalized Frobenius=1."""
    d=len(matrices)
    result=[]
    for mu,x in enumerate(matrices):
        eye=torch.eye(x.shape[0],dtype=torch.float64)
        g=torch.zeros(3,x.shape[0],x.shape[0],3,dtype=torch.float64)
        g[0,:,:,0],g[0,:,:,1],g[1,:,:,2],g[2,:,:,2]=eye,x,x,eye
        if mu==0:
            g=g[0:1].clone()/math.sqrt(d-1)
        if mu==d-1:
            g=g[:,:,:,2:3].clone()
        result.append(g)
    return tuple(result)


def random_gauge(cores,seed,condition=1.0):
    generator=torch.Generator().manual_seed(seed)
    result=[g.clone() for g in cores]
    for mu in range(len(result)-1):
        rank=result[mu].shape[-1]
        q,_=torch.linalg.qr(torch.randn(rank,rank,dtype=torch.float64,generator=generator))
        if condition==1:
            gauge,inverse=q,q.T
        else:
            diagonal=torch.logspace(0,math.log10(condition),rank,dtype=torch.float64)
            gauge=q*diagonal[None,:]
            inverse=q.T/diagonal[:,None]
        result[mu]=torch.einsum('aijb,bc->aijc',result[mu],gauge)
        result[mu+1]=torch.einsum('ab,bijc->aijc',inverse,result[mu+1])
    return tuple(result)


def construction(n,d,seed,beta,family='coupled',condition=1):
    gen=torch.Generator().manual_seed(seed)
    local=[traceless_random(n,gen)*math.sqrt(.75/d) for _ in range(d)]
    x=[traceless_random(n,gen) for _ in range(d)]
    reference=subject.kron_sum_mpo(local,scalar=.5)
    pair=pair_mpo(x)
    interaction=subject.add_mpo(subject.scaled_mpo(pair,math.sqrt(.7)),
                                product_mpo(x),alpha=math.sqrt(.3))
    if family=='pure_coupling':
        original=interaction
    elif family=='random_mpo':
        ranks=[1]+[12]*(d-1)+[1]
        original=tuple(torch.randn(ranks[i],n,n,ranks[i+1],dtype=torch.float64,
                                   generator=gen)/math.sqrt(n*ranks[i+1]) for i in range(d))
        original=subject.scaled_mpo(original,1/subject.mpo_norm_normalized(original))
        reference=None
    else:
        original=subject.add_mpo(reference,interaction,alpha=beta)
    return random_gauge(original,seed+1000003,condition),dict(local=local,x=x,
                reference=reference,interaction=interaction,family=family,beta=beta,
                expected_input_norm=(1.0 if family!='coupled' else math.sqrt(1+beta*beta)),
                expected_eta=(1.0 if family=='pure_coupling' else
                              None if family=='random_mpo' else beta/math.sqrt(1+beta*beta)))


def bilinear(cores,left,right):
    env=torch.ones(1,dtype=torch.float64)
    for g,u,v in zip(cores,left,right):
        contracted=torch.einsum('i,aijb->ajb',u,g)
        transfer=torch.einsum('ajb,j->ab',contracted,v)
        env=env@transfer
    return float(env[0])


def oracle_bilinear(info,left,right):
    overlaps=[float(u@v) for u,v in zip(left,right)]
    k=.5*math.prod(overlaps)
    for i,m in enumerate(info['local']):
        k+=float(left[i]@m@right[i])*math.prod(z for j,z in enumerate(overlaps) if j!=i)
    acted=[float(u@x@v) for u,x,v in zip(left,info['x'],right)]
    pair=sum(acted[i]*acted[i+1]*math.prod(z for j,z in enumerate(overlaps) if j not in (i,i+1))
             for i in range(len(acted)-1))/math.sqrt(len(acted)-1)
    interaction=math.sqrt(.7)*pair+math.sqrt(.3)*math.prod(acted)
    return (interaction if info['family']=='pure_coupling' else k+info['beta']*interaction),k


def storage_bytes(cores):
    return sum(g.numel()*g.element_size() for g in cores)


def action_check(operator,projected,info,n,d,seed):
    """Independent sum-of-rank-one output oracle, no dense global vectors."""
    gen=torch.Generator().manual_seed(seed+3000003)
    factors=[torch.randn(n,dtype=torch.float64,generator=gen) for _ in range(d)]
    factors=[v/torch.linalg.vector_norm(v) for v in factors]
    def term(local_factors,coefficient):
        result=subject.core.TTN([v.reshape(1,n,1).clone() for v in local_factors])
        return result.scaled(coefficient)
    def sum_terms(terms):
        answer=terms[0]
        for item in terms[1:]:
            answer=subject.core.ttn_add(answer,item)
        return answer
    k_terms=[term(factors,.5)]
    for mu,m in enumerate(info['local']):
        updated=list(factors);updated[mu]=m@factors[mu]
        k_terms.append(term(updated,1))
    reference_k=sum_terms(k_terms)
    if info['family']=='pure_coupling':
        all_terms=[]
        coupling_scale=1.0
    else:
        all_terms=list(k_terms)
        coupling_scale=info['beta']
    if coupling_scale:
        acted=[x@v for x,v in zip(info['x'],factors)]
        for mu in range(d-1):
            updated=list(factors);updated[mu:mu+2]=acted[mu:mu+2]
            all_terms.append(term(updated,coupling_scale*math.sqrt(.7/(d-1))))
        all_terms.append(term(acted,coupling_scale*math.sqrt(.3)))
    reference=sum_terms(all_terms)
    actual=subject.core.TTN([torch.einsum('aijb,j->aib',g,v) for g,v in zip(operator,factors)])
    fitted=subject.core.TTN([torch.einsum('aijb,j->aib',g,v) for g,v in zip(projected,factors)])
    norm=float(subject.core.ttn_norm(reference))
    error=float(subject.core.ttn_norm(subject.core.ttn_add_scaled(actual,reference,-1)))
    if info['family']=='pure_coupling':
        fit_error=float(subject.core.ttn_norm(fitted))
        fit_norm=norm
    else:
        fit_error=float(subject.core.ttn_norm(subject.core.ttn_add_scaled(fitted,reference_k,-1)))
        fit_norm=float(subject.core.ttn_norm(reference_k))
    return dict(input_action_relative_error=error/norm,
                recovered_action_relative_error=fit_error/fit_norm,
                oracle_output_norm=norm,
                global_dense_vectors=False)


def run_one(config):
    n,d,seed,beta=config['n'],config['d'],config['seed'],config['beta']
    started=time.perf_counter()
    operator,oracle=construction(n,d,seed,beta,config['family'],config['gauge_condition'])
    setup=time.perf_counter()-started
    results=[]
    for repeat in range(3):
        started=time.perf_counter()
        result=subject.project_kronecker_sum(operator)
        results.append(dict(total=time.perf_counter()-started,
                            projection=result['projection_seconds'],diagnostics=result['diagnostic_seconds']))
    input_norm=result['input_norm_normalized']
    projected_norm=subject.mpo_norm_normalized(result['mpo'])
    expected=oracle['expected_eta']
    recovery=None
    if config['family']=='coupled':
        recovery=subject.mpo_norm_normalized(subject.add_mpo(result['mpo'],oracle['reference'],-1))
    # Re-project the actual residual cores. Vanishing projection independently
    # checks the normal equations of this linear least-squares problem.
    residual_projection=subject.project_kronecker_sum(result['residual_mpo'])
    orthogonality=subject.mpo_norm_normalized(residual_projection['mpo'])/input_norm
    if config['family']=='random_mpo':
        oracle_errors=[]
    else:
        generator=torch.Generator().manual_seed(seed+2000003)
        oracle_errors=[]
        for _ in range(4):
            left=[torch.randn(n,dtype=torch.float64,generator=generator) for _ in range(d)]
            left=[u/torch.linalg.vector_norm(u) for u in left]
            right=[u+.2*torch.randn(n,dtype=torch.float64,generator=generator) for u in left]
            right=[v/torch.linalg.vector_norm(v) for v in right]
            truth,k=oracle_bilinear(oracle,left,right)
            actual=bilinear(operator,left,right)
            fitted=bilinear(result['mpo'],left,right)
            oracle_errors.append(dict(input_absolute=abs(actual-truth),
                 projection_absolute=abs(fitted-(0.0 if config['family']=='pure_coupling' else k))))
    difference_energy=(input_norm**2-projected_norm**2-result['residual_norm_normalized']**2)/input_norm**2
    success=all(math.isfinite(x) for x in (input_norm,result['relative_error'],orthogonality))
    assert success
    assert orthogonality<1e-10,orthogonality
    if expected is not None:
        assert abs(result['relative_error']-expected)<1e-10
        assert abs(input_norm-oracle['expected_input_norm'])<1e-10
    if recovery is not None:
        assert recovery<1e-10
    assert all(max(item.values())<1e-10 for item in oracle_errors)
    action=None
    if config['family']=='coupled' and ((n==24 and d==24) or d==48 or config['gauge_condition']>1):
        action=action_check(operator,result['mpo'],oracle,n,d,seed)
        assert action['input_action_relative_error']<1e-10
        assert action['recovered_action_relative_error']<1e-10
    record=dict(**config,N=str(n**d),setup_seconds=setup,
                measured_eta=result['relative_error'],expected_eta=expected,
                eta_absolute_error=None if expected is None else abs(result['relative_error']-expected),
                recovery_absolute_normalized=recovery,input_norm_normalized=input_norm,
                projected_norm_normalized=projected_norm,
                residual_norm_normalized=result['residual_norm_normalized'],
                residual_projection_relative=orthogonality,
                pythagorean_relative_defect=abs(difference_energy),
                independent_bilinear_checks=oracle_errors,
                independent_action_check=action,
                projection_seconds_median=statistics.median(r['projection'] for r in results),
                diagnostic_seconds_median=statistics.median(r['diagnostics'] for r in results),
                total_seconds_median=statistics.median(r['total'] for r in results),
                timings=results,input_core_bytes=storage_bytes(operator),
                projected_core_bytes=storage_bytes(result['mpo']),
                residual_core_bytes=storage_bytes(result['residual_mpo']),
                input_max_bond=max(g.shape[3] for g in operator),
                projected_max_bond=max(g.shape[3] for g in result['mpo']),
                success=True,global_dense_operator=False,
                solver_convergence_test=False)
    print(f"{config['family']} d={d} n={n} beta={beta:g} seed={seed}: "
          f"eta={record['measured_eta']:.8g} expected={expected} "
          f"recovery={recovery} total={1000*record['total_seconds_median']:.2f}ms",flush=True)
    return record


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seeds=[103,211,347]
    jobs=[dict(n=n,d=d,seed=seed,beta=beta,family='coupled',gauge_condition=1.0)
          for n,d in [(8,12),(8,24),(24,24)] for seed in seeds for beta in [0,.01,.1,1]]
    jobs += [dict(n=8,d=48,seed=seed,beta=.1,family='coupled',gauge_condition=1.0) for seed in seeds]
    jobs += [dict(n=8,d=24,seed=seed,beta=1,family=family,gauge_condition=1.0)
             for family in ['pure_coupling','random_mpo'] for seed in seeds]
    jobs += [dict(n=8,d=24,seed=seed,beta=1e-12,family='coupled',gauge_condition=10.0) for seed in seeds]
    protocol=dict(jobs=jobs,repeats_per_job=3,threads=1,torch_version=torch.__version__,
                  norm_scaling='Frobenius/sqrt(N)',
                  analytic_design='K0 normalized norm1; pair+global traceless couplings E normalized norm1, orthogonal to all Kronecker sums',
                  gauge='independent random orthogonal bonds; condition10 stress explicitly recorded',
                  dense_policy='no global dense operators in this experiment',
                  memory_policy='exact core tensor storage; excludes backend and QR workspaces',
                  stopping_policy='operator approximation test only, not a TT-DGMRES solve')
    files=[Path(__file__),Path(subject.__file__),Path(__file__).parent/'test_projection.py',
           ROOT/'experiments/sketch_comparison_20261018/problem_solver.py',
           Path(subject.core.__file__)]
    protocol['source_hashes']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    protocol_path=OUT/'protocol.json'
    if protocol_path.exists():
        raise RuntimeError('Experiment already exists; choose a new output folder rather than overwrite')
    protocol_path.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    for i,path in enumerate(files):
        shutil.copy2(path,OUT/(str(i)+'_'+path.name))
    random.Random(2026102242).shuffle(jobs)
    records=[]
    with threadpool_limits(limits=1):
        warm=construction(4,4,11,.1)[0]
        subject.project_kronecker_sum(warm)
        for job in jobs:
            try:
                record=run_one(job)
            except Exception as exc:
                import traceback
                record=dict(**job,success=False,error=repr(exc),traceback=traceback.format_exc())
                print('FAILED',job,repr(exc),flush=True)
            records.append(record)
            with (OUT/'records.jsonl').open('a',encoding='utf-8') as handle:
                handle.write(json.dumps(record,allow_nan=False)+'\n')
            gc.collect()
    columns=['family','d','n','seed','beta','gauge_condition','success','N','measured_eta','expected_eta',
             'recovery_absolute_normalized','projection_seconds_median','diagnostic_seconds_median',
             'total_seconds_median','input_core_bytes','projected_core_bytes','residual_core_bytes']
    with (OUT/'summary.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns,extrasaction='ignore')
        writer.writeheader();writer.writerows(records)


if __name__=='__main__':
    main()
