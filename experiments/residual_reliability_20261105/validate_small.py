"""Dense reference validation ONLY for n=4,d=3 (64 unknowns)."""
import json
from pathlib import Path
from run_experiment import PRESET, make_problem, action, RowKR, actual_check, BoundedSTTA, tt
import tempfile
import numpy as np
import torch
from source_algorithms import STTA


def full(x):
    value=x.cores[0].numpy()[0]
    for g in x.cores[1:]:
        value=np.tensordot(value,g.numpy(),axes=(-1,0))
    return value[...,0].reshape(-1)


def main():
    c=dict(PRESET,n=4,d=3)
    p=make_problem(4,3,c)
    eye=np.eye(64)
    cols=[]
    for j in range(64):
        indices=np.unravel_index(j,p['shape'])
        x=tt.TTN([torch.as_tensor(np.eye(4)[i],dtype=torch.float64).reshape(1,4,1)
                  for i in indices])
        cols.append(full(action(p['mpo'],x)))
    A=np.column_stack(cols)
    assert np.linalg.matrix_rank(A,tol=1e-12)==63
    assert np.linalg.matrix_rank(A@A,tol=1e-12)==63
    assert np.linalg.norm(A@np.ones(64))<1e-13
    assert np.linalg.norm(A.T@np.ones(64))<1e-13
    assert np.linalg.norm(A@A.T-A.T@A)>1e-6
    np.testing.assert_allclose(full(p['g']),A@full(p['b']),atol=2e-14)
    q=full(p['q'])
    np.testing.assert_allclose(np.linalg.solve(A+np.outer(q,q), full(p['b'])-.1*q),
                               full(p['xstar']),atol=1e-12)
    sketch=RowKR(p['shape'],400,3)
    S=np.stack([np.kron(np.kron(sketch.factors[0][i].numpy(),sketch.factors[1][i].numpy()),
                                   sketch.factors[2][i].numpy()) for i in range(400)])
    np.testing.assert_allclose(sketch.apply(p['g']),S@full(p['g']),atol=2e-15)
    np.testing.assert_allclose(sketch.apply_power(p['mpo'],p['xstar'],2),S@A@A@full(p['xstar']),atol=2e-15)
    x=tt.scale_left(p['xstar'],.73)
    metrics=actual_check(p,x,sketch,np.linalg.norm(S@full(p['g'])),c)
    r=A@(full(p['b'])-A@full(x))
    np.testing.assert_allclose(metrics['rho_true'],np.linalg.norm(r)/np.linalg.norm(A@full(p['b'])),rtol=1e-10)
    np.testing.assert_allclose(metrics['rho_sketch_recovered'],np.linalg.norm(S@r)/np.linalg.norm(S@A@full(p['b'])),rtol=1e-10)
    stream=STTA(p['shape'],50,torch.Generator().manual_seed(200003))
    stream.capture(p['xstar']); stream.capture(p['g'])
    xr=stream.recover([.73,.17])
    np.testing.assert_allclose(full(xr),.73*full(p['xstar'])+.17*full(p['g']),atol=1e-10)
    with tempfile.TemporaryDirectory() as directory:
        bounded=BoundedSTTA(p['shape'],50,3,Path(directory)/'samples')
        bounded.ram_bytes=32*1024**2  # Force both samples to disk for this test.
        bounded.capture(p['xstar']);bounded.capture(p['g'])
        xd=bounded.recover([.73,.17])
        assert all(torch.equal(a,b) for a,b in zip(xr.cores,xd.cores))
        bounded.close()
    report=dict(passed=True,dense_validation_dimension=64,operator_rank=63,
                rank_A_squared=63,normalized_operator_norm=float(np.linalg.norm(A,2)),
                true_residual=metrics['rho_true'],recovered_sketch_residual=metrics['rho_sketch_recovered'],
                stta_relative_error=float(np.linalg.norm(full(xr)-(.73*full(p['xstar'])+.17*full(p['g'])))/np.linalg.norm(full(xr))))
    Path(__file__).with_name('validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
