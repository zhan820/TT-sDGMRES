"""Independent small dense checks of the three residual definitions.

This is a correctness check (n=4,d=3), never a production data generator.
It also tests STTA sample superposition against direct contraction, and
checks exact-recovery and deliberately insufficient-width recovery cases.
"""
import json
from pathlib import Path
from run_experiment import PRESET, make_problem, product, action, RowKR, actual_check, tt
import numpy as np
import torch
from source_algorithms import STTA
from validate_small import full


def main():
    cfg=dict(PRESET,n=4,d=3)
    p=make_problem(4,3,cfg)
    basis=[]
    for j in range(64):
        basis.append(product([np.eye(4)[i] for i in np.unravel_index(j,(4,4,4))]))
    A=np.column_stack([full(action(p['mpo'],v)) for v in basis])
    sketch=RowKR(p['shape'],400,3)
    S=np.stack([np.kron(np.kron(sketch.factors[0][i].numpy(),
        sketch.factors[1][i].numpy()),sketch.factors[2][i].numpy()) for i in range(400)])
    # An independently constructed full basis makes the pre-recovery residual
    # small; an insufficient STTA width can then separate the three quantities.
    g=full(p['g']);weights=np.linalg.lstsq(S@A@A,S@g,rcond=None)[0]
    W=np.column_stack([sketch.apply_power(p['mpo'],v,2) for v in basis])
    reported=np.linalg.norm(W@weights-S@g)/np.linalg.norm(S@g)
    dense_reported=np.linalg.norm(S@(g-A@A@weights))/np.linalg.norm(S@g)
    np.testing.assert_allclose(W,S@A@A,atol=3e-15)
    np.testing.assert_allclose(reported,dense_reported,atol=2e-14)
    checks=[]
    for width in [2,50]:
        stream=STTA(p['shape'],width,torch.Generator().manual_seed(200003))
        for v in basis:stream.capture(v)
        recovered=stream.recover(weights)
        metrics=actual_check(p,recovered,sketch,np.linalg.norm(S@g),cfg)
        x=full(recovered);q=full(p['q']);x=x-q*(q@x)
        dense_res=g-A@A@x
        expected_true=np.linalg.norm(dense_res)/np.linalg.norm(g)
        expected_sketch=np.linalg.norm(S@dense_res)/np.linalg.norm(S@g)
        np.testing.assert_allclose(metrics['rho_true'],expected_true,atol=2e-10,rtol=1e-8)
        np.testing.assert_allclose(metrics['rho_sketch_recovered'],expected_sketch,atol=2e-10,rtol=1e-8)
        # Vector identity separates recovery effects from the sketch norm.
        e=x-weights
        np.testing.assert_allclose(dense_res,(g-A@A@weights)-A@A@e,atol=2e-15)
        if width==50:
            assert np.linalg.norm(x-weights)/np.linalg.norm(weights)<1e-10
        else:
            assert expected_true>1e-4 and reported<1e-12
        checks.append(dict(width=width,reported=reported,true=metrics['rho_true'],
                           recovered_sketch=metrics['rho_sketch_recovered'],
                           relative_recovery_error=float(np.linalg.norm(e)/np.linalg.norm(weights))))
    report=dict(passed=True,role='Small independent correctness test, not experimental evidence',
                dense_dimension=64,checks=checks)
    Path(__file__).with_name('residual_definition_validation.json').write_text(
        json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report))


if __name__=='__main__':main()
