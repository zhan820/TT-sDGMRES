"""Matrix-free coupled convection--diffusion problems with a known Drazin solution.

The ambient dimension is N = 5*n**physical_order and the nonsingular block has
dimension M = n**physical_order.  No N-by-N array is built by make_problem.
The nilpotent block fixes the index; the coupled regular block fixes the
Krylov difficulty.  dense_oracle_checks is restricted to N <= 512.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Sequence

import torch

try:
    from . import tt_ops as tt
except ImportError:
    import tt_ops as tt


def _axis_apply(x, factor, axis):
    if factor.ndim == 1:
        shape = [1] * x.ndim
        shape[axis] = factor.numel()
        return x * factor.reshape(shape)
    moved = x.movedim(axis, 0)
    return (factor @ moved.reshape(factor.shape[1], -1)).reshape(moved.shape).movedim(0, axis)


class PhysicalOperator:
    """Sum of explicitly stored Kronecker terms; vectors are not compressed."""
    def __init__(self, dims, terms, scale):
        self.dims = tuple(dims)
        self.terms = terms
        self.scale = float(scale)
        self.shape = (math.prod(dims),) * 2
        self.dtype = next(f for _, fs in terms for f in fs.values()).dtype
        self.device = next(f for _, fs in terms for f in fs.values()).device

    def __matmul__(self, value):
        if value.ndim not in (1, 2) or value.shape[0] != self.shape[1]:
            raise ValueError('Expected a vector or column matrix of physical dimension M.')
        shape = self.dims + (() if value.ndim == 1 else (value.shape[1],))
        tensor = value.reshape(shape)
        result = torch.zeros_like(tensor)
        for weight, factors in self.terms:
            work = tensor
            for axis, factor in factors.items():
                work = _axis_apply(work, factor, axis)
            result = result + (weight / self.scale) * work
        return result.reshape(value.shape)

    @property
    def storage_bytes(self):
        unique = {id(f): f for _, fs in self.terms for f in fs.values()}
        return sum(f.numel() * f.element_size() for f in unique.values())


class CoupledDrazinOperator:
    """(S0 x I) diag(B, J_a x I, 0) (S0^{-1} x I)."""
    def __init__(self, physical, similarity, inverse, nilpotent):
        self.physical = physical
        self.similarity = similarity
        self.inverse = inverse
        self.nilpotent = nilpotent
        self.dtype, self.device = similarity.dtype, similarity.device
        self.dims = (similarity.shape[0],) + physical.dims
        self.shape = (math.prod(self.dims),) * 2

    def __matmul__(self, value):
        if value.ndim not in (1, 2) or value.shape[0] != self.shape[1]:
            raise ValueError('Expected a vector or column matrix of ambient dimension N.')
        m = self.physical.shape[0]
        columns = 1 if value.ndim == 1 else value.shape[1]
        canonical = (self.inverse @ value.reshape(5, -1)).reshape(5, m, columns)
        result = (self.nilpotent @ canonical.reshape(5, -1)).reshape(5, m, columns)
        # J acts only in sectors 1,...,a; the regular sector is sector 0.
        result[0] = self.physical @ canonical[0]
        return (self.similarity @ result.reshape(5, -1)).reshape(value.shape)

    @property
    def storage_bytes(self):
        return self.physical.storage_bytes + sum(t.numel()*t.element_size() for t in
            (self.similarity, self.inverse, self.nilpotent))


def _orthogonal(n, generator):
    q, r = torch.linalg.qr(torch.randn(n, n, generator=generator, dtype=torch.float64))
    signs = torch.sign(torch.diagonal(r))
    return q * torch.where(signs == 0, torch.ones_like(signs), signs)[None, :]


def _positive_profile(grid, phase, frequency):
    # Each factor lies in [0.2,1]; all coupling terms are positive semidefinite.
    return 0.6 + 0.4 * torch.sin(frequency * math.pi * grid + phase)


def _random_tt(dims: Sequence[int], rank: int, generator):
    d = len(dims)
    ranks = [1] + [min(rank, math.prod(dims[:i]), math.prod(dims[i:]))
                   for i in range(1, d)] + [1]
    cores = [torch.randn(ranks[i], n, ranks[i+1], generator=generator, dtype=torch.float64)
             / math.sqrt(max(1, ranks[i]*n)) for i, n in enumerate(dims)]
    return tt.scale(cores, 1.0 / tt.norm(cores))


def _term_mpo(sector, factors, dims, identities, coefficient=1.0):
    result = [(sector * coefficient).reshape(1, 25, 1)]
    for axis, n in enumerate(dims):
        factor = factors.get(axis, identities[axis])
        matrix = torch.diag(factor) if factor.ndim == 1 else factor
        result.append(matrix.reshape(1, n*n, 1))
    return result


def make_coupled(n=8, physical_order=4, index=2, convection=8.0, coupling=4.0,
                 seed=1729, device='cpu', *, zero_amplitude=1.0, diffusion=0.05,
                 shift=0.1, interaction_terms=12, reference_rank=4,
                 similarity_condition=5.0, input_tolerance=1e-14, with_full=False):
    """Build tensor cores and an independent matrix-free reference operator.

    B = [shift I + sum_mu (diffusion*w_mu*L_mu + convection*c_mu*D_mu)
         + coupling*positive_separable_potential] / scale.
    L is the Dirichlet negative Laplacian and D is centered first difference.
    D is skew-symmetric. The positive potential contains distinct pair factors
    and full-order separable terms; both sources share total weight one.
    """
    n, d, a = int(n), int(physical_order), int(index)
    if n < 2 or d < 1 or not 1 <= a <= 4:
        raise ValueError('Require n>=2, physical_order>=1, and index in 1,...,4.')
    values = (convection, coupling, zero_amplitude, diffusion, shift, similarity_condition, input_tolerance)
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError('All parameters must be finite.')
    if min(convection, coupling, zero_amplitude) < 0 or diffusion <= 0 or shift <= 0:
        raise ValueError('Require nonnegative convection/coupling/amplitude and positive diffusion/shift.')
    if interaction_terms < 0 or reference_rank < 1 or not 1 <= similarity_condition <= 10:
        raise ValueError('Invalid interaction count, reference rank, or similarity condition.')
    if not 0 <= input_tolerance <= 1e-12:
        raise ValueError('Input tolerance must lie in [0,1e-12].')
    dims = (n,) * d
    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    h = 1.0 / (n+1)
    grid = torch.arange(1, n+1, dtype=torch.float64) * h
    identity = torch.eye(n, dtype=torch.float64)
    laplace = (2*identity - torch.diag(torch.ones(n-1, dtype=torch.float64), 1)
               - torch.diag(torch.ones(n-1, dtype=torch.float64), -1)) / h**2
    derivative = (torch.diag(torch.ones(n-1, dtype=torch.float64), 1)
                  - torch.diag(torch.ones(n-1, dtype=torch.float64), -1)) / (2*h)
    diffusion_weights = [10.0**(-mu/max(1,d-1)) for mu in range(d)]
    convection_weights = [1.0 + 0.3*mu/max(1,d-1) for mu in range(d)]
    terms = [(float(shift), {})]
    for mu in range(d):
        terms.append((float(diffusion)*diffusion_weights[mu], {mu: laplace}))
        if convection:
            terms.append((float(convection)*convection_weights[mu], {mu: derivative}))
    potentials = []
    for mu in range(d):
        for nu in range(mu+1, d):
            p = len(potentials)
            potentials.append({
                mu: _positive_profile(grid, 0.37*(p+1), 1.0 + 0.27*(p+1)),
                nu: _positive_profile(grid, 0.61*(p+1), 1.0 + 0.43*(p+1))})
    for p in range(int(interaction_terms)):
        potentials.append({mu: _positive_profile(grid, 0.19*(p+1)*(mu+1),
                                                1.0 + 0.13*(p+1)+0.17*mu)
                           for mu in range(d)})
    if coupling and not potentials:
        potentials = [{0: _positive_profile(grid, 0.37, 1.27)}]
    if coupling:
        terms.extend((float(coupling)/len(potentials), fs) for fs in potentials)
    scale = (float(shift) + 4*float(diffusion)*sum(diffusion_weights)/h**2
             + float(convection)*sum(convection_weights)/h + float(coupling))
    lower = (float(shift) + 4*float(diffusion)*sum(diffusion_weights)
             * math.sin(math.pi/(2*(n+1)))**2/h**2) / scale
    ql, qr = _orthogonal(5, generator), _orthogonal(5, generator)
    scales = torch.exp(torch.linspace(-math.log(similarity_condition)/2,
                                     math.log(similarity_condition)/2, 5, dtype=torch.float64))
    similarity = (ql * scales[None, :]) @ qr.T
    inverse = (qr * scales.reciprocal()[None, :]) @ ql.T
    nilpotent = torch.zeros(5, 5, dtype=torch.float64)
    for j in range(1, a):
        nilpotent[j, j+1] = 1.0
    # CPU generation fixes the problem across CPU/CUDA devices.
    reference_physical = _random_tt(dims, int(reference_rank), generator)
    null_physical = _random_tt(dims, 1, generator)
    similarity, inverse, nilpotent = [t.to(device) for t in (similarity, inverse, nilpotent)]
    terms = [(weight, {mu: f.to(device) for mu, f in fs.items()}) for weight, fs in terms]
    physical = PhysicalOperator(dims, terms, scale)
    operator = CoupledDrazinOperator(physical, similarity, inverse, nilpotent)
    e0 = torch.zeros(5, 5, dtype=torch.float64, device=device)
    e0[0, 0] = 1.0
    sector = similarity @ e0 @ inverse
    nil_sector = similarity @ nilpotent @ inverse
    identities = [identity.to(device) for _ in dims]
    mpo_vector = None
    for weight, factors in terms:
        term = _term_mpo(sector, factors, dims, identities, weight/scale)
        mpo_vector = term if mpo_vector is None else tt.add(mpo_vector, term)
    if a > 1:
        mpo_vector = tt.add(mpo_vector, _term_mpo(nil_sector, {}, dims, identities))
    before_ranks = [c.shape[-1] for c in mpo_vector[:-1]]
    mpo_vector = tt.round_tt(mpo_vector, input_tolerance)
    all_dims = (5,) + dims
    mpo = [c.reshape(c.shape[0], size, size, c.shape[-1]) for c, size in zip(mpo_vector, all_dims)]
    reference_tt = [similarity[:, 0].reshape(1, 5, 1)] + [c.to(device) for c in reference_physical]
    reference_tt = tt.scale(reference_tt, 1.0/tt.norm(reference_tt))
    null_tt = [similarity[:, a].reshape(1, 5, 1)] + [c.to(device) for c in null_physical]
    null_tt = tt.scale(null_tt, 1.0/tt.norm(null_tt))
    regular_rhs_tt = tt.matvec(mpo, reference_tt)
    regular_norm = float(tt.norm(regular_rhs_tt))
    # All methods receive the same represented rhs; its construction has no
    # full-vector step and no additional rhs rounding.
    btt = tt.add(regular_rhs_tt, null_tt, float(zero_amplitude)*regular_norm)
    mpo_reference_error = None
    rhs_tt_error = None
    if with_full:
        reference, zero_unit = tt.to_dense(reference_tt), tt.to_dense(null_tt)
        regular_rhs = operator @ reference
        zero_component = float(zero_amplitude)*regular_norm*zero_unit
        rhs = tt.to_dense(btt)
        norm = torch.linalg.vector_norm
        mpo_reference_error = float(norm(tt.to_dense(regular_rhs_tt)-regular_rhs)/norm(regular_rhs))
        rhs_tt_error = float(norm(rhs-(regular_rhs+zero_component))/norm(rhs))
    metadata = {
        'family': 'coupled_convection_diffusion_regular_plus_nilpotent',
        'dimension': math.prod(all_dims), 'regular_block_size': math.prod(dims),
        'dims': list(all_dims), 'physical_order': d, 'grid_points_per_physical_mode': n,
        'index': a, 'diffusion': float(diffusion), 'convection': float(convection),
        'coupling': float(coupling), 'shift': float(shift), 'operator_scale': scale,
        'regular_symmetric_part_lower_bound': lower, 'regular_operator_norm_upper_bound': 1.0,
        'diffusion_weights': diffusion_weights, 'convection_weights': convection_weights,
        'pair_potential_terms': d*(d-1)//2, 'full_order_potential_terms': int(interaction_terms),
        'physical_kronecker_terms': len(terms), 'similarity_condition_number_exact': float(similarity_condition),
        'operator_mpo_ranks_before_compression': before_ranks,
        'operator_mpo_ranks': [c.shape[-1] for c in mpo[:-1]],
        'operator_mpo_storage_bytes': tt.storage(mpo),
        'matrix_free_operator_storage_bytes': operator.storage_bytes,
        'dense_matrix_storage_bytes_if_materialized': 8*math.prod(all_dims)**2,
        'reference_tt_ranks': [c.shape[-1] for c in reference_tt[:-1]],
        'rhs_tt_ranks': [c.shape[-1] for c in btt[:-1]],
        'operator_mpo_reference_relative_error': mpo_reference_error,
        'rhs_tt_relative_error': rhs_tt_error, 'input_tolerance': float(input_tolerance),
        'construction_seed': int(seed), 'dtype': 'float64', 'device': str(device),
        'zero_amplitude': float(zero_amplitude),
        'zero_amplitude_definition': 'norm(b_null)/norm(A x_reference)',
        'index_certificate': 'sym(B) positive definite; J_a^a=0 and J_a^(a-1)!=0',
        'dense_matrix_constructed': False,
        'full_vectors_constructed': bool(with_full),
        'rhs_truncated': False,
    }
    if with_full and max(mpo_reference_error, rhs_tt_error) > 1e-11:
        raise RuntimeError('Input tensor representation failed the reference-vector check.')
    result = {'A_dense': operator, 'A_operator': operator, 'A_mpo': mpo,
            'b_tt': btt, 'x_reference_tt': reference_tt, 'null_tt': null_tt,
            'similarity': similarity, 'similarity_inverse': inverse, 'nilpotent_sector': nilpotent,
            'dims': all_dims, 'index': a, 'zero_amplitude': float(zero_amplitude),
            'seed': int(seed), 'metadata': metadata}
    if with_full:
        result.update(b_full=rhs,b_dense=rhs,x_reference=reference,regular_rhs=regular_rhs,
                      zero_component=zero_component,zero_unit=zero_unit)
    return result


def make_problem(case, device='cpu', with_full=False):
    """Dispatch the frozen parameter/application experiment family."""
    if case['family']=='neumann':
        import neumann_problem
        result=neumann_problem.make_problem(n=case['n'],order=case['order'],seed=1729,
                                           device=device,with_full=with_full)
        if with_full: result['b_full']=result['b_dense']
        return result
    if case['family']!='coupled':
        raise ValueError('Unknown family '+case['family'])
    return make_coupled(n=case['n'],physical_order=case['order'],index=case['index'],
        convection=case['convection'],coupling=case['coupling'],device=device,
        seed=1729,reference_rank=4,interaction_terms=6,shift=.1,diffusion=.05,
        input_tolerance=1e-14,with_full=with_full)


def dense_oracle_checks(problem):
    """Independent dense algebra check, explicitly forbidden above N=512."""
    operator = problem['A_operator']
    n, m, a = operator.shape[0], operator.physical.shape[0], problem['index']
    if n > 512:
        raise ValueError('Dense construction is restricted to small checks with N<=512.')
    eye = torch.eye(n, dtype=operator.dtype, device=operator.device)
    physical_eye = torch.eye(m, dtype=operator.dtype, device=operator.device)
    matrix = operator @ eye
    regular = operator.physical @ physical_eye
    similarity = torch.kron(operator.similarity, physical_eye)
    inverse = torch.kron(operator.inverse, physical_eye)
    inverse_regular = torch.linalg.solve(regular, physical_eye)
    drazin = similarity[:, :m] @ inverse_regular @ inverse[:m, :]
    norm = torch.linalg.vector_norm
    frob = lambda x: torch.linalg.matrix_norm(x, ord='fro')
    x, b = problem['x_reference'], problem['b_dense']
    pa = torch.linalg.matrix_power(matrix, a)
    transformed = pa @ (b-matrix@x)
    pzero = similarity[:, m:] @ inverse[m:, :]
    return {
        'N': n, 'index': a, 'purpose': 'small CPU construction check, not a formal experiment',
        'mpo_matrix_relative_error': float(frob(tt.mpo_to_dense(problem['A_mpo'])-matrix)/frob(matrix)),
        'drazin_reference_relative_error': float(norm(drazin@b-x)/norm(x)),
        'reference_transformed_relative_residual': float(norm(transformed)/norm(pa@b)),
        'null_chain_terminal_norm': float(norm(pa@problem['zero_unit'])),
        'null_chain_penultimate_norm': float(norm(torch.linalg.matrix_power(matrix,a-1)@problem['zero_unit'])),
        'reference_null_component_relative': float(norm(pzero@x)/norm(x)),
        'drazin_commutator_relative': float(frob(matrix@drazin-drazin@matrix)/frob(matrix@drazin)),
        'drazin_power_identity_relative': float(frob(torch.linalg.matrix_power(matrix,a+1)@drazin-pa)/frob(pa)),
        'regular_min_symmetric_eigenvalue': float(torch.linalg.eigvalsh((regular+regular.T)/2)[0]),
        'certified_lower_bound': problem['metadata']['regular_symmetric_part_lower_bound'],
        'regular_relative_nonnormality': float(frob(regular.T@regular-regular@regular.T)/frob(regular)**2),
        'operator_mpo_ranks': problem['metadata']['operator_mpo_ranks'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Run only N=45 CPU construction checks.')
    args = parser.parse_args()
    if not args.check:
        parser.error('Use --check for the small construction check; formal runs belong to the runner.')
    torch.set_num_threads(2)
    checks = []
    for a in (1,2,3,4):
        problem = make_coupled(n=3, physical_order=2, index=a, device='cpu',with_full=True)
        out = dense_oracle_checks(problem)
        for key in ('mpo_matrix_relative_error', 'drazin_reference_relative_error',
                    'reference_transformed_relative_residual', 'reference_null_component_relative',
                    'null_chain_terminal_norm', 'drazin_commutator_relative', 'drazin_power_identity_relative'):
            assert out[key] < 1e-10, (a, key, out[key])
        assert out['null_chain_penultimate_norm'] > 0.01
        assert out['regular_min_symmetric_eigenvalue'] >= out['certified_lower_bound']*(1-1e-12)
        assert out['regular_relative_nonnormality'] > 1e-5
        checks.append(out)
    print(json.dumps({'status':'passed','checks':checks}, indent=2))


if __name__ == '__main__':
    main()
