"""Frozen TT input families for ablation and residual-gap diagnostics."""
import math
import torch
import tt_ops as tt
import neumann_problem as neumann


class JordanOperator:
    def __init__(self, physical, similarity, inverse, nilpotent):
        self.physical, self.similarity, self.inverse = physical, similarity, inverse
        self.nilpotent = nilpotent
        self.dims = (5,) + physical.dims
        self.shape = (math.prod(self.dims),)*2
        self.dtype, self.device = similarity.dtype, similarity.device

    def __matmul__(self, value):
        m = math.prod(self.physical.dims)
        cols = 1 if value.ndim == 1 else value.shape[1]
        canonical = (self.inverse @ value.reshape(5, -1)).reshape(5, m, cols)
        out = (self.nilpotent @ canonical.reshape(5, -1)).reshape(5, m, cols)
        out[0] = .15*canonical[0] + .85*(self.physical @ canonical[0])
        return (self.similarity @ out.reshape(5, -1)).reshape(value.shape)


def make_problem(case, device='cpu'):
    p = neumann.make_problem(n=case['n'], order=case['order'], seed=1729,
                             device=device, with_full=False)
    if case['family'] == 'neumann':
        return p
    if case['family'] != 'jordan':
        raise ValueError(case['family'])
    a = int(case['index'])
    if a not in (2, 3):
        raise ValueError('Jordan diagnostics use index 2 or 3.')
    gen = torch.Generator().manual_seed(29)
    def orth():
        q, r = torch.linalg.qr(torch.randn(5, 5, generator=gen, dtype=torch.float64))
        return q * torch.sign(torch.diagonal(r))[None, :]
    ql, qr = orth(), orth()
    scales = torch.exp(torch.linspace(-math.log(2)/2, math.log(2)/2, 5, dtype=torch.float64))
    similarity = ((ql*scales) @ qr.T).to(device)
    inverse = ((qr/scales) @ ql.T).to(device)
    nilpotent = torch.zeros((5, 5), dtype=torch.float64, device=device)
    for j in range(1, a):
        nilpotent[j, j+1] = 1
    e0 = torch.zeros_like(nilpotent)
    e0[0, 0] = 1
    sector = similarity @ e0 @ inverse
    nilsector = similarity @ nilpotent @ inverse
    # B=.15 I+.85 L; add the shift to one local term in the exact rank-two sum.
    n, d = case['n'], case['order']
    weights = p['metadata']['weights']
    lap = neumann._laplacian(n, device)
    locals_ = [.85*w/(4*sum(weights))*lap for w in weights]
    locals_[0] = locals_[0] + .15*torch.eye(n, dtype=torch.float64, device=device)
    regular_mpo = neumann._sum_mpo(locals_)
    term1 = [sector.reshape(1,25,1)] + [c.reshape(c.shape[0],n*n,c.shape[-1]) for c in regular_mpo]
    term2 = [nilsector.reshape(1,25,1)] + [torch.eye(n, dtype=torch.float64, device=device).reshape(1,n*n,1) for _ in range(d)]
    cores = tt.add(term1, term2)
    dims = (5,) + (n,)*d
    mpo = [c.reshape(c.shape[0], size, size, c.shape[-1]) for c,size in zip(cores,dims)]
    reference = [similarity[:,0].reshape(1,5,1)] + p['x_reference_tt']
    reference = tt.scale(reference, 1/tt.norm(reference))
    null = [similarity[:,a].reshape(1,5,1)] + p['null_tt']
    null = tt.scale(null, 1/tt.norm(null))
    regular_rhs = tt.matvec(mpo, reference)
    b = tt.add(regular_rhs, null, float(tt.norm(regular_rhs)))
    op = JordanOperator(p['A_operator'], similarity, inverse, nilpotent)
    metadata = dict(family='similarity_Jordan_plus_shifted_Neumann', dimension=math.prod(dims),
        dims=list(dims), index=a, physical_order=d, grid_points_per_physical_mode=n,
        similarity_condition=2., regular_block='0.15 I + 0.85 Neumann',
        operator_mpo_ranks=[c.shape[-1] for c in mpo[:-1]],
        operator_mpo_storage_bytes=tt.storage(mpo), rhs_tt_ranks=[c.shape[-1] for c in b[:-1]],
        input_truncation=False, construction_seed=1729, similarity_seed=29,
        full_vectors_constructed=False, index_certificate='B positive definite; nilpotent Jordan block size a')
    return dict(A_operator=op, A_mpo=mpo, b_tt=b, x_reference_tt=reference,
                null_tt=null, dims=dims, index=a, metadata=metadata)


def small_checks():
    checks=[]
    for a in (2,3):
        p=make_problem(dict(family='jordan',n=3,order=2,index=a))
        n=math.prod(p['dims'])
        dense=p['A_operator'] @ torch.eye(n,dtype=torch.float64)
        mpo=tt.mpo_to_dense(p['A_mpo'])
        b,x,z=[tt.to_dense(p[k]) for k in ('b_tt','x_reference_tt','null_tt')]
        ap=torch.linalg.matrix_power(dense,a)
        err=float(torch.linalg.vector_norm(dense-mpo)/torch.linalg.vector_norm(dense))
        residual=float(torch.linalg.vector_norm(ap@(b-dense@x))/torch.linalg.vector_norm(ap@b))
        terminal=float(torch.linalg.vector_norm(ap@z))
        penultimate=float(torch.linalg.vector_norm(torch.linalg.matrix_power(dense,a-1)@z))
        assert max(err,residual,terminal)<1e-11 and penultimate>1e-3
        checks.append(dict(N=n,index=a,mpo_relative_error=err,reference_residual=residual,
                           chain_terminal_norm=terminal,chain_penultimate_norm=penultimate))
    return checks
