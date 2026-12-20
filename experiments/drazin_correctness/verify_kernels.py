"""Independent small CPU correctness checks; not experiment results."""
import json
import torch
try:
    from . import tt_ops as tt
    from .solvers import solve
except ImportError:
    import tt_ops as tt
    from solvers import solve


def main():
    torch.set_num_threads(1)
    torch.manual_seed(919)
    dtype = torch.float64
    dims = (3, 4, 2)
    n = 24
    a = torch.randn(n, n, dtype=dtype)
    x, y = torch.randn(n, dtype=dtype), torch.randn(n, dtype=dtype)
    tx, ty = tt.dense_to_tt(x, dims), tt.dense_to_tt(y, dims)
    mpo = tt.dense_to_mpo(a, dims)
    assert torch.allclose(tt.mpo_to_dense(mpo), a, atol=1e-12, rtol=1e-12)
    assert torch.allclose(tt.to_dense(tt.matvec(mpo, tx)), a@x, atol=1e-11, rtol=1e-11)
    assert torch.allclose(tt.dot(tx, ty), x@y, atol=1e-12, rtol=1e-12)
    assert torch.allclose(tt.norm(tx), torch.linalg.vector_norm(x), atol=1e-12, rtol=1e-12)
    summed = tt.add(tx, ty, -0.31)
    assert torch.allclose(tt.to_dense(summed), x-0.31*y, atol=1e-12, rtol=1e-12)
    rounded = tt.round_tt(summed, 0.1)
    assert float(torch.linalg.vector_norm(tt.to_dense(rounded)-(x-0.31*y))) <= 0.1*float(torch.linalg.vector_norm(x-0.31*y))*(1+1e-10)
    sketch = tt.OrthogonalTTStack(dims, 32, 8, 42, x)
    dense_sketch = []
    for block in range(4):
        dense_sketch.append(tt.to_dense([core[block] for core in sketch.cores]).reshape(8, n))
    dense_sketch = torch.cat(dense_sketch, dim=0)/2
    assert torch.allclose(sketch.apply(tx), dense_sketch@x, atol=1e-12, rtol=1e-12)
    for block in range(4):
        t = dense_sketch[8*block:8*(block+1)]*2
        assert torch.allclose(t@t.T, 3*torch.eye(8, dtype=dtype), atol=1e-12, rtol=1e-12)

    outcomes = []
    for index in (1, 2, 3, 4):
        n, dims = 16, (4, 4)
        stable = n-index
        a = torch.zeros(n, n, dtype=dtype)
        a[:stable, :stable] = torch.diag(torch.tensor([1.5+(j%2)*0.5 for j in range(stable)], dtype=dtype))
        if index > 1:
            a[stable: n-1, stable+1: n] = torch.eye(index-1, dtype=dtype)
        reference = torch.zeros(n, dtype=dtype)
        reference[:stable] = torch.linspace(0.2, 1.0, stable, dtype=dtype)
        b = a@reference
        b[-1] += 2.0
        mpo = tt.dense_to_mpo(a, dims, 1e-14)
        rhs = tt.dense_to_tt(b, dims)
        for method in ('dgmres', 'tt_dgmres', 'tt_sdgmres'):
            result = solve(method, a, mpo, b, rhs, index,
                           {'m': 5, 'max_cycles': 2, 'window': 2, 'tol': 1e-10,
                            'eps_basis': 1e-14, 'eps_solution': 1e-14,
                            'breakdown_tol': 1e-12,
                            'sketch_rows': 32, 'sketch_rank': 4})
            error = float(torch.linalg.vector_norm(result['solution_dense']-reference)/torch.linalg.vector_norm(reference))
            assert result['converged'] and error < 1e-10, (index, method, result['true_relative_residual'], error)
            assert result['metrics']['breakdown_events'] > 0, (index, method, 'no breakdown')
            assert result['iterations'] == 2, (index, method, result['iterations'])
            outcomes.append({'index': index, 'method': method,
                             'arnoldi_steps': result['iterations'], 'relative_error': error})
    print(json.dumps({'kernel_checks': 'passed', 'early_breakdown': outcomes}, indent=2))


if __name__ == '__main__':
    main()
