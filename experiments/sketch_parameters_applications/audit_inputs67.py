"""CPU input/representation checks, no formal solve or GPU work."""
import json
import math
from pathlib import Path
import torch
import tt_ops as tt
from problems import make_problem, _term_mpo

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
rows=[]
for convection in (1.,4.):
    for coupling in (1.,8.):
        c=dict(family='coupled',n=8,order=3,index=1,convection=convection,coupling=coupling)
        p=make_problem(c,with_full=True)
        op=p['A_operator']
        e0=torch.zeros(5,5); e0[0,0]=1
        sector=op.similarity@e0@op.inverse
        exact=None
        for weight,factors in op.physical.terms:
            term=_term_mpo(sector,factors,op.physical.dims,[torch.eye(8)]*3,weight/op.physical.scale)
            exact=term if exact is None else tt.add(exact,term)
        comp=[core.reshape(core.shape[0],core.shape[1]*core.shape[2],core.shape[-1]) for core in p['A_mpo']]
        frob_error=float(tt.norm(tt.add(comp,exact,-1))/tt.norm(exact))
        rhs_error=float(torch.linalg.vector_norm(p['b_full']-(op@p['x_reference']+p['zero_component']))/torch.linalg.vector_norm(p['b_full']))
        sample_errors=[]
        for seed in (23,41):
            vector=torch.randn(p['b_full'].shape,generator=torch.Generator().manual_seed(seed))
            vector_tt=tt.dense_to_tt(vector,p['dims'],eps=0)
            actual=tt.to_dense(tt.matvec(p['A_mpo'],vector_tt))
            ref=op@vector
            sample_errors.append(float(torch.linalg.vector_norm(actual-ref)/torch.linalg.vector_norm(ref)))
        dims=p['dims']; d=len(dims)
        r=[1]+[min(math.prod(dims[:i]),math.prod(dims[i:])) for i in range(1,d)]+[1]
        R=[1]+[core.shape[-1] for core in p['A_mpo']]
        b=[1]+[core.shape[-1] for core in p['b_tt']]
        first=[R[i]*r[i] for i in range(d+1)]
        added=[1]+[first[i]+b[i] for i in range(1,d)]+[1]
        second=[R[i]*added[i] for i in range(d+1)]
        max_bytes=max(8*dims[i]*second[i]*second[i+1] for i in range(d))
        total_bytes=sum(8*dims[i]*second[i]*second[i+1] for i in range(d))
        A=op
        reference_res=float(torch.linalg.vector_norm(A@(p['b_full']-A@p['x_reference']))/torch.linalg.vector_norm(A@p['b_full']))
        row=dict(case_id=f'C{int(convection)}K{int(coupling)}',N=math.prod(dims),
            mpo_ranks=R,rhs_ranks=b,max_possible_solution_ranks=r,
            second_product_ranks=second,max_second_product_core_bytes=max_bytes,
            total_second_product_core_bytes=total_bytes,
            regular_symmetric_part_lower_bound=p['metadata']['regular_symmetric_part_lower_bound'],
            operator_mpo_frobenius_relative_error=frob_error,
            rhs_relative_error_against_original=rhs_error,
            sampled_matvec_relative_errors=sample_errors,
            reference_transformed_relative_residual=reference_res,
            purpose='CPU input check only; core storage estimate excludes QR/workspace/cache')
        assert max(frob_error,rhs_error,max(sample_errors),reference_res)<1e-11,row
        rows.append(row)
out=Path(__file__).resolve().parent/'checks67_cpu'/'input_audit.json'
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(rows,indent=2),encoding='utf-8')
print(json.dumps(rows,indent=2))
