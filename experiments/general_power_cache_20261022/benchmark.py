"""General MPO power caching: exact product versus operator-only compression.

No nearest Kronecker-sum approximation and no change to solver vector rounding.
Full-space objects are used only for a tiny independent correctness oracle.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import hashlib
import json
import math
import random
import shutil
import statistics as st
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
for folder in ('kronsum_projection_20261022','sketch_scaling_20261018','ttstack_paper_sync_20261018'):
    sys.path.insert(0,str(ROOT/'experiments'/folder))
import projection as common
from bounded_sketches import make_bounded_sketch
from fused_sketch import apply_operator_chain
from threadpoolctl import threadpool_limits
torch,core=common.torch,common.core
OUT=ROOT/'output/experiments/general_power_cache_20261022'


def multiply(a,b):
    a,b=common.checked_cores(a),common.checked_cores(b)
    if len(a)!=len(b) or any(x.shape[2]!=y.shape[1] for x,y in zip(a,b)):
        raise ValueError('Incompatible MPO product')
    return tuple(torch.einsum('aijb,cjkd->acikbd',x,y).reshape(
        x.shape[0]*y.shape[0],x.shape[1],y.shape[2],x.shape[3]*y.shape[3]) for x,y in zip(a,b))


def power(a,p,storage_limit=64*1024**2):
    if p<1:
        raise ValueError('Need positive exponent')
    predicted=sum(g.shape[0]**p*g.shape[1]*g.shape[2]*g.shape[3]**p*8 for g in a)
    if predicted>storage_limit:
        raise MemoryError(f'Predicted output cores {predicted} bytes exceed limit {storage_limit}')
    result=tuple(g.clone() for g in a)
    for _ in range(1,p):
        result=multiply(a,result)
    return result


def compress(a,eps):
    # Standard TT-SVD rounding only for this operator preprocessing experiment.
    # The solver's adaptive KRP basis/solution rounder is never called/changed.
    flattened=core.TTN([g.reshape(g.shape[0],g.shape[1]*g.shape[2],g.shape[3]) for g in a])
    rounded=core.ttn_round(flattened,eps)
    return tuple(g.reshape(g.shape[0],old.shape[1],old.shape[2],g.shape[2])
                 for g,old in zip(rounded.cores,a))


def dense(a):
    value=a[0][0]
    for g in a[1:]:
        value=torch.tensordot(value,g,dims=([-1],[0]))
    value=value[...,0]
    modes=len(a)
    return value.permute(list(range(0,2*modes,2))+list(range(1,2*modes,2))).reshape(
        math.prod(g.shape[1] for g in a),math.prod(g.shape[2] for g in a))


def generate(n,d,h,seed):
    gen=torch.Generator().manual_seed(seed)
    ranks=[1]+[h]*(d-1)+[1]
    a=tuple(torch.randn(ranks[i],n,n,ranks[i+1],generator=gen,dtype=torch.float64)
            /math.sqrt(n*ranks[i+1]) for i in range(d))
    return common.scaled_mpo(a,1/common.mpo_norm_normalized(a))


def vector(n,d,seed,rank=4):
    gen=torch.Generator().manual_seed(seed)
    ranks=[1]+[rank]*(d-1)+[1]
    x=core.TTN([torch.randn(ranks[i],n,ranks[i+1],generator=gen,dtype=torch.float64)
                 /math.sqrt(n*ranks[i+1]) for i in range(d)])
    return x.scaled(1/core.ttn_norm(x))


def nbytes(a):
    return sum(g.numel()*g.element_size() for g in a)


def relative(a,b):
    return float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b))


def validate():
    a=generate(2,3,2,99)
    b=generate(2,3,2,101)
    product_error=relative(dense(multiply(a,b)),dense(a)@dense(b))
    assert product_error<2e-13
    x=vector(2,3,103,2)
    sketch=make_bounded_sketch('otts_r8',(2,2,2),16,107)
    checks=[]
    for p in (2,3,4):
        raw=power(a,p)
        rounded=compress(raw,1e-10)
        expected=torch.linalg.matrix_power(dense(a),p)
        raw_error=relative(dense(raw),expected)
        rounded_error=relative(dense(rounded),expected)
        direct=apply_operator_chain(sketch,a,x,p)
        cached=apply_operator_chain(sketch,raw,x,1)
        checks.append(dict(p=p,power_dense_error=raw_error,rounded_dense_error=rounded_error,
                           sketch_error=relative(cached,direct)))
        assert raw_error<2e-13 and rounded_error<2e-9 and relative(cached,direct)<2e-13
    return dict(independent_dense_matrix_size=8,product_error=product_error,powers=checks)


def run_one(n,d,h,p,seed):
    a=generate(n,d,h,seed)
    x=vector(n,d,seed+1)
    sketch=make_bounded_sketch('otts_r8',(n,)*d,128,seed+2,max_workspace_bytes=64*1024**2)
    started=time.perf_counter();raw=power(a,p);raw_setup=time.perf_counter()-started
    started=time.perf_counter();rounded=compress(raw,1e-10);round_setup=time.perf_counter()-started
    power_error=common.mpo_norm_normalized(common.add_mpo(raw,rounded,-1))/common.mpo_norm_normalized(raw)
    functions=dict(layered=lambda:apply_operator_chain(sketch,a,x,p),
                   cached_exact=lambda:apply_operator_chain(sketch,raw,x,1),
                   cached_compressed=lambda:apply_operator_chain(sketch,rounded,x,1))
    values={name:fn().clone() for name,fn in functions.items()}
    errors={name:relative(value,values['layered']) for name,value in values.items()}
    assert errors['cached_exact']<1e-11
    assert power_error<2e-9 and errors['cached_compressed']<1e-7
    timings={name:[] for name in functions}
    rng=random.Random(seed+3)
    for _ in range(5):
        order=list(functions);rng.shuffle(order)
        for name in order:
            started=time.perf_counter();functions[name]();timings[name].append(time.perf_counter()-started)
    medians={name:st.median(times) for name,times in timings.items()}
    break_even={}
    for name,setup in [('cached_exact',raw_setup),('cached_compressed',raw_setup+round_setup)]:
        saving=medians['layered']-medians[name]
        break_even[name]=math.ceil(setup/saving) if saving>0 else None
    output=dict(n=n,d=d,N=str(n**d),input_bond=h,p=p,seed=seed,
                raw_power_bonds=[g.shape[3] for g in raw[:-1]],
                compressed_power_bonds=[g.shape[3] for g in rounded[:-1]],
                input_core_bytes=nbytes(a),raw_power_core_bytes=nbytes(raw),
                compressed_power_core_bytes=nbytes(rounded),raw_setup_seconds=raw_setup,
                compression_extra_seconds=round_setup,compression_tolerance=1e-10,
                compression_policy='one operator-only TT-SVD after exact power; peak construction is not reduced',
                power_relative_Frobenius_error=power_error,sketch_relative_errors=errors,
                timings=timings,median_seconds=medians,break_even_calls=break_even,
                one_hundred_call_seconds=dict(layered=100*medians['layered'],
                    cached_exact=raw_setup+100*medians['cached_exact'],
                    cached_compressed=raw_setup+round_setup+100*medians['cached_compressed']),
                global_dense_operator=False,original_A_replaced_by_kronsum=False,
                full_dgmres_test=False)
    print(f'n={n} d={d} h={h} p={p} seed={seed}: ranks {h**p} -> '
          f'{max(output["compressed_power_bonds"])}; ms '+
          str({key:round(1000*value,3) for key,value in medians.items()}),flush=True)
    return output


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    output=OUT/'results.json'
    if output.exists():
        raise FileExistsError(output)
    jobs=[(4,8,2,2),(4,8,2,4),(6,6,3,3),(4,8,4,3)]
    with threadpool_limits(limits=1):
        validation=validate()
        results=[run_one(*job,seed) for job in jobs for seed in (103,211)]
    paths=[Path(__file__),Path(common.__file__),Path(core.__file__),
           ROOT/'experiments/ttstack_paper_sync_20261018/fused_sketch.py',
           ROOT/'experiments/sketch_scaling_20261018/bounded_sketches.py']
    hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    for i,path in enumerate(paths):
        shutil.copy2(path,OUT/(str(i)+'_'+path.name))
    data=dict(validation=validation,runs=results,source_hashes=hashes,
              configuration=dict(seeds=[103,211],repeats=5,sketch_rows=128,sketch='OTTS R8',input_vector_rank=4,
                                 output_core_storage_limit_bytes=64*1024**2,threads=1),
              scope='general random MPO; exact A powers plus independent operator-only compression; not a solver benchmark')
    output.write_text(json.dumps(data,indent=2),encoding='utf-8')
    print('Saved',output,flush=True)


if __name__=='__main__':
    main()
