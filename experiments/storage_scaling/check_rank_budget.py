"""Small CPU diagnostic, separate from the L4 storage experiment.

Run with python experiments/storage_scaling/check_rank_budget.py.
For capped directions, both column constructions use identical TT basis generation, cycle length and
checks at cycle boundaries. A compressed starting basis direction is permitted.
The H-product model uses beta*S*q1 as in solver.py. Direct columns use S*g.
Dense vectors are only used for an independent check on this 6^4 example.
"""
import math
import json
import torch
from problem import make_problem
from solver import tt, _least_squares, solve

N, D, MAX_M, CYCLES, TOL = 6, 4, 20, 12, 1e-8


def cap_middle(v, cap):
    """Best rank-cap cut between modes (1,2) and (3,4) of a four-core TT."""
    if cap is None or v[1].shape[-1] <= cap:
        return v
    a, b, c, d = tt.left_canonical(v)
    q, r = torch.linalg.qr(d.reshape(d.shape[0], -1).T, mode='reduced')
    d = q.T.reshape(-1, d.shape[1], 1).contiguous()
    c = torch.tensordot(c, r.T, dims=1)
    u, s, vh = torch.linalg.svd(c.reshape(c.shape[0], -1), full_matrices=False)
    keep = min(cap, s.numel())
    b = torch.tensordot(b, u[:, :keep]*s[:keep], dims=1)
    c = vh[:keep].reshape(keep, c.shape[1], -1).clone()
    return [a, b, c, d]


@torch.inference_mode()
def check(problem, cap, direct, budget=None, verbose=False):
    def apply(v):
        return tt.matvec(problem['A_mpo'], v)

    def direction(v):
        v = cap_middle(v, cap)
        return tt.scale(v, 1/float(tt.norm(v)))

    b = problem['b_tt']
    ab = apply(b)
    denominator = float(tt.norm(ab))
    x = tt.scale(b, 0.)
    g = ab
    peak, peak_middle = 0, 0
    steps = 0
    ranks_used = []
    for cycle in range(CYCLES*(MAX_M+1)):
        if budget:
            # Bound both outer ranks by N, r2 by cap. m+2 tensors for index 1.
            M = min(MAX_M, budget // (8*2*N*N*(1+cap)) - 2)
        else:
            M = MAX_M
        M = min(M, CYCLES*(MAX_M+1)-steps-1)
        if M <= 0:
            break
        steps += M+1
        ranks_used.append(cap)
        old_x, old_g = x, g
        beta = float(tt.norm(g))
        q = tt.round_tt(tt.scale(g, 1/beta), 1e-14)
        basis = [direction(q)]
        S = tt.OrthogonalTTStack(problem['dims'], 256, 16, 100003*cycle, b[0])
        h = torch.zeros((M+2, M+1), dtype=torch.float64)
        for j in range(M+1):
            w = tt.round_tt(apply(basis[j]), 1e-12)
            for i in range(max(0, j-1), j+1):
                h[i,j] = tt.dot(basis[i], w)
                w = tt.round_tt(tt.add(w, basis[i], -h[i,j]), 1e-12)
            w = cap_middle(w, cap)
            h[j+1,j] = tt.norm(w)
            if h[j+1,j] <= 1e-14:
                raise ArithmeticError('Early breakdown in the diagnostic')
            basis.append(tt.scale(w, 1/h[j+1,j]))
        peak = max(peak, sum(tt.storage(v) for v in basis))
        peak_middle = max(peak_middle, max(v[1].shape[-1] for v in basis))
        if direct:
            W = torch.stack([S.apply(apply(apply(v))) for v in basis[:M]], 1)
            rhs = S.apply(g)
        else:
            SV = torch.stack([S.apply(v) for v in basis], 1)
            W = SV @ (h @ h[:M+1, :M])
            rhs = beta*SV[:,0]
        y, _, _, _ = _least_squares(W, rhs)
        for i in range(M):
            x = tt.round_tt(tt.add(x, basis[i], y[i]), 1e-12)
        g = apply(tt.add(b, apply(x), -1.))
        relative = float(tt.norm(g))/denominator
        if budget:
            assert peak <= budget
            ratio = float(tt.norm(g))/beta
            if verbose:
                print(cycle+1, cap, M, steps, peak, 'trial ratio/relative:', round(ratio,5), f'{relative:.2e}', flush=True)
            if ratio >= 1.:
                x, g = old_x, old_g
                relative = beta/denominator
                if cap >= N*N:
                    break
            if ratio > .5:
                cap = min(N*N, cap*2)
        if relative <= TOL:
            break
    op = problem['A_operator']
    xd, bd = tt.to_dense(x), problem['b_dense']
    dense_check = float(torch.linalg.vector_norm(op @ (bd - op @ xd)) /
                        torch.linalg.vector_norm(op @ bd))
    if not math.isclose(relative, dense_check, rel_tol=1e-6, abs_tol=1e-13):
        raise AssertionError((relative, dense_check))
    error = float(torch.linalg.vector_norm(xd-problem['x_reference']) /
                  torch.linalg.vector_norm(problem['x_reference']))
    return (len(ranks_used), steps, peak_middle, peak, relative, error)


@torch.inference_mode()
def exp_check(p, k):
    A = p['A_mpo']
    b, z = p['b_tt'], p['null_tt']
    apply = lambda v: tt.matvec(A, v)
    def project(v):
        return tt.add(v, z, -tt.dot(z,v))
    g = apply(b)
    g0 = project(tt.round_tt(g, 1e-14))
    # The null mode of each one-dimensional Neumann matrix is constant.
    weights = p['metadata']['weights']
    from problem import _laplacian
    eig, U = torch.linalg.eigh(_laplacian(N, 'cpu'))
    eig[0] = 0.
    def heat(t):
        result = []
        for v, w in zip(g0, weights):
            dvec = torch.exp((-t*w/(4*sum(weights)))*eig)
            kernel = (U*dvec) @ U.T
            result.append(torch.einsum('ij,ajb->aib', kernel, v))
        return result
    lmin = p['metadata']['smallest_positive_eigenvalue']
    lmax = p['metadata']['largest_eigenvalue']
    times = [0.] + torch.logspace(math.log10(0.5/lmax), math.log10(math.log(1/TOL)/lmin),
                                  k-1, dtype=torch.float64).tolist()
    sketch = tt.OrthogonalTTStack(p['dims'], 256, 16, 0, b[0])
    W = torch.stack([sketch.apply(apply(apply(heat(t)))) for t in times], 1)
    scales = torch.linalg.vector_norm(W, dim=0)
    u, s, vh = torch.linalg.svd(W/scales, full_matrices=False)
    keep = s > 1e-11*s[0]
    coeff = vh[keep].T @ ((u[:,keep].T @ sketch.apply(g)) / s[keep])
    coeff /= scales
    x = tt.scale(z, 0.)
    for t, c in zip(times, coeff):
        x = tt.round_tt(tt.add(x, heat(t), c), 1e-12)
    x = project(x)
    residual = float(tt.norm(apply(tt.add(b, apply(x), -1.))) / tt.norm(g))
    op = p['A_operator']
    bd, xd = p['b_dense'], tt.to_dense(x)
    dense_check = float(torch.linalg.vector_norm(op @ (bd - op @ xd)) /
                        torch.linalg.vector_norm(op @ bd))
    if not math.isclose(residual, dense_check, rel_tol=1e-6, abs_tol=1e-13):
        raise AssertionError((residual, dense_check))
    error = float(torch.linalg.vector_norm(xd-p['x_reference']) /
                  torch.linalg.vector_norm(p['x_reference']))
    return (k, int(keep.sum()), [x.shape[-1] for x in g0[:-1]], tt.storage(g0), residual, error, float(tt.dot(z,x)))


def reference(p):
    config = dict(m=MAX_M, max_cycles=CYCLES, window=2, seed=0, tol=TOL,
                  sketch_rows=256, sketch_rank=16, eps_basis=1e-12, eps_solution=1e-12)
    result = solve('tt_sdgmres', p, config)
    op, bd = p['A_operator'], p['b_dense']
    x = tt.to_dense(result['solution'])
    residual = float(torch.linalg.vector_norm(op @ (bd - op @ x)) /
                     torch.linalg.vector_norm(op @ bd))
    assert math.isclose(residual, result['true_relative_residual'], rel_tol=1e-6, abs_tol=1e-13)
    return dict(arnoldi_steps=result['iterations'], cycles=result['cycles'],
                peak_logical_basis_bytes=result['metrics']['peak_basis_bytes'],
                true_relative_residual=residual,
                relative_solution_error=float(torch.linalg.vector_norm(x-p['x_reference']) /
                                              torch.linalg.vector_norm(p['x_reference'])))


def main():
    torch.set_num_threads(1)
    p = make_problem(n=N, order=D, device='cpu', with_full=True, seed=1729)
    budget = 8*N**D*(MAX_M+2)
    def show(**data):
        print(json.dumps(data, allow_nan=False), flush=True)

    show(device='cpu', formal=False, torch=str(torch.__version__), shape=p['dims'],
         problem_seed=1729, sketch_seed=0, sketch_rows=256, block_rank=16,
         tol=TOL, full_basis_bytes=budget)
    show(method='original_tt_sdgmres', **reference(p))
    for k in (16,20,24,32,40,48):
        columns, effective, bonds, size, residual, error, null = exp_check(p,k)
        show(method='heat', columns=columns, retained_singular_values=effective,
             stored_bonds=bonds, single_direction_bytes=size, true_relative_residual=residual,
             relative_solution_error=error, constant_component=null)
    for cap, limit in [(c,None) for c in (None,8,13,16,24)] + [(8,budget),(N*N,budget)]:
        for direct in ((False, True) if limit is None else (False,)):
            cycles, steps, middle, peak, residual, error = check(p,cap,direct,limit)
            show(method='cycle_end_direct' if direct else 'cycle_end_h_product',
                 initial_rank_cap=cap, budget=limit, cycles=cycles, arnoldi_steps=steps,
                 max_middle_rank=middle, peak_logical_basis_bytes=peak,
                 true_relative_residual=residual, relative_solution_error=error)


if __name__ == '__main__':
    main()
