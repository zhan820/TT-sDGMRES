"""Tiny independent algebra checks; no formal GPU timing."""
import json
import math
import torch
import tt_ops as tt
from sketches import RowKhatriRao, make_sketch, small_checks
from experiment4 import fixed_residual_space, measure


def main():
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    rows=[small_checks()]
    space=fixed_residual_space(3,device='cpu',n=3,m=12)
    assert space['metadata']['actual_correction_dimension']==12
    assert space['metadata']['space_rank']==13
    dims=(3,3,3)
    n=math.prod(dims)
    for kind in ('kr','ttstack'):
        sketch=make_sketch(kind,dims,32,8,3,space['columns'][0][0])
        eye=torch.eye(n)
        explicit=torch.stack([sketch.apply(tt.dense_to_tt(eye[:,j],dims,0.))
                              for j in range(n)],dim=1)
        contracted=torch.stack([sketch.apply(v) for v in space['columns']],dim=1)/space['lengths'][None,:]
        reference=explicit@space['dense']
        relative=float(torch.linalg.vector_norm(contracted-reference)/torch.linalg.vector_norm(reference))
        assert relative<1e-11,(kind,relative)
        q=space['dense']@space['transform']
        direct_singular=torch.linalg.svdvals(explicit@q)
        record=measure(space,kind,32,8,3,'cpu')
        assert abs(record['sigma_min']-float(direct_singular[-1]))<1e-10
        assert abs(record['sigma_max']-float(direct_singular[0]))<1e-10
        ratio=record['quasioptimal_ratio']
        assert ratio>=1-1e-8
        assert ratio<=record['sigma_max']/record['sigma_min']*(1+1e-8)
        rows.append(dict(kind=kind,N=n,space_rank=space['metadata']['space_rank'],
                         contraction_relative_error=relative,
                         singular_values_verified=True,least_squares_bound_verified=True))
    print(json.dumps(dict(status='passed',purpose='CPU algebra check, not formal results',checks=rows),indent=2))


if __name__=='__main__': main()
