"""Low-rank, inconsistent Jordan--Neumann system with active nonnormality.

A = B (x) I + I (x) L, B = diag(gamma J_a(0), positive diagonal),
where L is a scaled Neumann Kronecker sum over the remaining spatial modes.
The first physical mode still has length n, so the total dimension is n**d.
Only local n-by-n matrices and TT cores are formed by this module.

For every positive spatial eigenvalue lambda the first a channels contain
lambda I + gamma J_a(0). Thus nonnormality persists in the invertible part
that Krylov iteration actually visits. The manufactured reference deliberately
excites these channels; it is never used to choose solver iterates or accept
convergence.
"""
from __future__ import annotations

import math
import numpy as np


def _tt():
    """Load Torch only for TT operations; DenseAction stays NumPy-only."""
    global core, torch, _compact_qr, _sum
    if "core" not in globals():
        from experiments.neumann_papertruncation_20261024.shared import core as _core, torch as _torch
        from experiments.neumann_papertruncation_20261024.problem import _compact_qr as _qr, _sum as _ttsum
        core, torch, _compact_qr, _sum = _core, _torch, _qr, _ttsum


def apply_mpo(operator, x):
    _tt()
    from experiments.neumann_papertruncation_20261024.problem import apply_mpo as _apply
    return _apply(operator, x)


def local_matrices(n, d, parameters):
    """Return B and one spatial path Laplacian, both of size n-by-n."""
    _tt()
    a = int(parameters.get("jordan_index", 2))
    gamma = float(parameters.get("jordan_strength", .1))
    lower = float(parameters.get("tail_min", .25))
    upper = float(parameters.get("tail_max", .75))
    diffusion = float(parameters.get("diffusion", 1.))
    head = torch.zeros((n, n), dtype=torch.float64)
    if a > 1:
        for j in range(a-1):
            head[j, j+1] = gamma
    if a < n:
        head[a:, a:] = torch.diag(torch.linspace(lower, upper, n-a, dtype=torch.float64))
    local = torch.diag(torch.tensor([1.]+[2.]*(n-2)+[1.], dtype=torch.float64))
    local -= torch.diag(torch.ones(n-1, dtype=torch.float64), 1)
    local -= torch.diag(torch.ones(n-1, dtype=torch.float64), -1)
    local *= diffusion/(4*(d-1))
    return head, local


def _kronsum_mpo(locals_):
    _tt()
    result = []
    for k, local in enumerate(locals_):
        n = local.shape[0]
        eye = torch.eye(n, dtype=torch.float64)
        block = torch.zeros((2, n, n, 2), dtype=torch.float64)
        block[0, :, :, 0] = eye
        block[1, :, :, 1] = eye
        block[0, :, :, 1] = local
        if k == 0:
            block = block[0:1]
        if k == len(locals_)-1:
            block = block[:, :, :, 1:2]
        result.append(block.contiguous())
    return tuple(result)


def _rank_one(factors):
    _tt()
    return core.TTN([torch.as_tensor(x, dtype=torch.float64).reshape(1, -1, 1)
                     for x in factors])


def _reference(n, d, seed, terms, a):
    """Broad spatial frequencies, with most energy in the Jordan channels.

Each rank-one term contains one zero-mean spatial factor. The whole vector
is therefore orthogonal to the full generalized zero eigenspace and belongs
to range(A**a), without multiplying a random vector by A**a first.
"""
    _tt()
    rng = np.random.default_rng(seed)
    frequencies = np.arange(n)
    modes = np.cos(np.pi*(np.arange(n)+.5)[:, None]*frequencies[None, :]/n)
    modes[:, 0] /= math.sqrt(n)
    modes[:, 1:] *= math.sqrt(2./n)
    vectors, weights = [], []
    for j in range(terms):
        head = np.zeros(n, dtype=np.float64)
        angles = (np.arange(a)+1)*(j+1)*.61
        head[:a] = .6 + np.abs(np.sin(angles))
        head[:a] /= np.linalg.norm(head[:a])
        if n > a:
            tail = rng.normal(size=n-a)
            head[a:] = .2*tail/np.linalg.norm(tail)
        head /= np.linalg.norm(head)
        factors = [head]
        zero_mode = 1+j % (d-1)
        for mu in range(1, d):
            coeff = rng.normal(size=n)/np.sqrt(1.+frequencies)
            if mu == zero_mode:
                coeff[0] = 0.
            value = modes @ coeff
            if mu == zero_mode:
                value -= value.mean()
            factors.append(value/np.linalg.norm(value))
        vectors.append(_rank_one(factors))
        weights.append((-1. if j % 3 == 2 else 1.)/math.sqrt(j+1.))
    reference = _compact_qr(_sum(vectors, weights))
    return core.scale_left(reference, 1./core.norm_tt(reference))


def structured_action(problem, x):
    """Apply A with exact rank-two MPO channels, with no operator-power cache."""
    _tt()
    shape = tuple(problem["shape"])
    if x.shape != shape:
        raise ValueError("Candidate shape differs from the Jordan--Neumann problem")
    params = problem["metadata"]["parameters"]
    scale = float(params["diffusion"])/(4*(len(shape)-1))
    a, gamma = int(params["jordan_index"]), float(params["jordan_strength"])
    n, d = shape[0], len(shape)
    tail = torch.linspace(float(params["tail_min"]), float(params["tail_max"]),
                          n-a, dtype=torch.float64) if n > a else None
    result = []
    for k, g in enumerate(x.cores):
        local_image = torch.zeros_like(g)
        if k == 0:
            if a > 1:
                local_image[:, :a-1, :] = gamma*g[:, 1:a, :]
            if n > a:
                local_image[:, a:, :] = g[:, a:, :]*tail.reshape(1, -1, 1)
        else:
            difference = g[:, :-1, :]-g[:, 1:, :]
            local_image[:, :-1, :] += difference
            local_image[:, 1:, :] -= difference
            local_image *= scale
        left, right = (1 if k == 0 else 2), (1 if k == d-1 else 2)
        image = g.new_zeros((left, g.shape[0], n, right, g.shape[2]))
        if k == 0:
            image[0, :, :, 0, :] = g
            image[0, :, :, 1, :] = local_image
        elif k == d-1:
            image[0, :, :, 0, :] = local_image
            image[1, :, :, 0, :] = g
        else:
            image[0, :, :, 0, :] = g
            image[0, :, :, 1, :] = local_image
            image[1, :, :, 1, :] = g
        result.append(image.reshape(left*g.shape[0], n, right*g.shape[2]))
    return core.TTN(result)


class DenseAction:
    """The same A acting on a full C-order vector; never forms a global A."""
    def __init__(self, shape, parameters):
        self.shape = tuple(map(int, shape))
        if len(set(self.shape)) != 1 or len(self.shape) < 2:
            raise ValueError("Equal physical modes and d>=2 are required")
        self.size = math.prod(self.shape)
        self.a = int(parameters["jordan_index"])
        self.gamma = float(parameters["jordan_strength"])
        self.scale = float(parameters["diffusion"])/(4*(len(self.shape)-1))
        self.tail = np.linspace(float(parameters["tail_min"]), float(parameters["tail_max"]),
                                self.shape[0]-self.a, dtype=np.float64)

    def __call__(self, vector):
        vector = np.asarray(vector, dtype=np.float64)
        if vector.shape != (self.size,):
            raise ValueError("Expected a full vector of length prod(shape)")
        tensor = vector.reshape(self.shape)
        result = np.zeros_like(tensor)
        if self.a > 1:
            result[:self.a-1] = self.gamma*tensor[1:self.a]
        if len(self.tail):
            result[self.a:] = tensor[self.a:]*self.tail.reshape((-1,)+(1,)*(len(self.shape)-1))
        for axis in range(1, len(self.shape)):
            lower = [slice(None)]*len(self.shape)
            upper = lower.copy()
            lower[axis], upper[axis] = slice(None, -1), slice(1, None)
            lower, upper = tuple(lower), tuple(upper)
            difference = (tensor[lower]-tensor[upper])*self.scale
            result[lower] += difference
            result[upper] -= difference
        return result.reshape(-1)


def build_problem(n, d=6, seed=2026, reference_terms=3, null_component=.1,
                  diffusion=1., jordan_index=2, jordan_strength=.1,
                  tail_min=.25, tail_max=.75):
    _tt()
    for name, value in (("n", n), ("d", d), ("seed", seed),
                        ("reference_terms", reference_terms), ("jordan_index", jordan_index)):
        if isinstance(value, bool) or int(value) != value:
            raise ValueError(name+" must be an integer")
    n, d, seed, reference_terms, a = map(int, (n, d, seed, reference_terms, jordan_index))
    if n < 3 or d < 2 or seed < 0 or reference_terms < 2 or not 1 <= a <= n:
        raise ValueError("Require n>=3, d>=2, seed>=0, terms>=2, 1<=index<=n")
    numbers = [diffusion, jordan_strength, tail_min, tail_max]
    if any(not math.isfinite(float(v)) or float(v) <= 0 for v in numbers):
        raise ValueError("Diffusion, Jordan strength and positive-tail endpoints must be positive finite")
    if tail_min > tail_max or not math.isfinite(float(null_component)) or null_component == 0:
        raise ValueError("Require tail_min<=tail_max and nonzero finite inconsistency")
    parameters = dict(n=n, d=d, seed=seed, reference_terms=reference_terms,
                      null_component=float(null_component), diffusion=float(diffusion),
                      jordan_index=a, jordan_strength=float(jordan_strength),
                      tail_min=float(tail_min), tail_max=float(tail_max))
    head, local = local_matrices(n, d, parameters)
    operator = _kronsum_mpo([head]+[local]*(d-1))
    shape = (n,)*d
    constant = np.ones(n, dtype=np.float64)/math.sqrt(n)
    null_basis = [_rank_one([np.eye(n)[j]]+[constant]*(d-1)) for j in range(a)]
    q = null_basis[-1]
    reference = _reference(n, d, seed, reference_terms, a)
    spatial_max = float(diffusion)*math.cos(math.pi/(2*n))**2
    spatial_min = float(diffusion)/(d-1)*math.sin(math.pi/(2*n))**2
    # Orthogonal diagonalization of L yields small blocks B+lambda I.
    # The spectral norm is convex in real lambda; both spectral endpoints occur.
    h = head.numpy()
    operator_norm = max(float(np.linalg.norm(h, 2)),
                        float(np.linalg.norm(h+spatial_max*np.eye(n), 2)))
    metadata = dict(family="jordan_neumann", shape=list(shape), n=n, d=d, N=n**d,
                    index=a, symmetric=(a == 1), problem_seed=seed, parameters=parameters,
                    operator="diag(gamma*J_a(0),positive diagonal) kron I + I kron scaled Neumann sum",
                    operator_ranks=[2]*(d-1), operator_spectral_norm=operator_norm,
                    operator_norm_proof="orthogonal spatial diagonalization; convex block norm maximum at spectral endpoints",
                    spatial_eigenvalue_interval=[0., spatial_max], smallest_positive_eigenvalue=spatial_min,
                    rhs="b=A*x_star+delta*(e_a kron constant_spatial), delta != 0",
                    reference="normalized product sum; each term has a zero-mean spatial factor; x_star=A^D b",
                    reference_use="RHS construction and offline validation only",
                    generalized_zero_space="span(e_1,...,e_a) kron constant_spatial",
                    index_proof="only lambda_spatial=0 has a singular B+lambda*I block; its largest zero Jordan block has size a",
                    nonnormality_active=("every positive spatial mode has a nonnormal lambda*I+gamma*J_a block in the invertible subspace"
                        if a > 1 else "a=1: J_1(0)=0, so this member is symmetric"),
                    dense_global_objects=False, reference_max_rank=max(reference.ranks),
                    backward_error="||A^a(b-Ax)||/(||A||^(a+1)||x||+||A^a b||)")
    problem = dict(shape=shape, operator_cores=operator, index=a, metadata=metadata,
                   reference=reference, q=q, null_basis=null_basis)
    problem["action"] = lambda x: structured_action(problem, x)
    b = _compact_qr(_sum([problem["action"](reference), q], [1., float(null_component)]))
    problem["b"] = b
    channel_fractions = []
    for j in range(a):
        cores = [g.clone() for g in reference.cores]
        mask = torch.zeros(n, dtype=torch.float64)
        mask[j] = 1.
        cores[0] *= mask.reshape(1, n, 1)
        channel_fractions.append(core.norm_tt(core.TTN(cores))**2)
    nilpotent_cores = [g.clone() for g in reference.cores]
    first = torch.zeros_like(nilpotent_cores[0])
    first[:, :a-1, :] = float(jordan_strength)*nilpotent_cores[0][:, 1:a, :]
    nilpotent_cores[0] = first
    norm_ax = core.norm_tt(problem["action"](reference))
    metadata.update(reference_jordan_channel_energy_fractions=channel_fractions,
                    reference_total_jordan_energy_fraction=sum(channel_fractions),
                    nilpotent_coupling_norm_over_Ax=core.norm_tt(core.TTN(nilpotent_cores))/norm_ax,
                    input_tt_max_rank=max(b.ranks))
    transformed = b
    for _ in range(a):
        transformed = problem["action"](transformed)
    transformed_norm = core.norm_tt(transformed)
    active_fractions = []
    for j in range(a):
        cores = [g.clone() for g in transformed.cores]
        mask = torch.zeros(n, dtype=torch.float64)
        mask[j] = 1.
        cores[0] *= mask.reshape(1, n, 1)
        active_fractions.append((core.norm_tt(core.TTN(cores))/transformed_norm)**2)
    metadata.update(transformed_rhs_jordan_channel_energy_fractions=active_fractions,
                    transformed_rhs_total_jordan_energy_fraction=sum(active_fractions),
                    transformed_rhs_norm=transformed_norm,
                    excitation_diagnostic="TT-only projection of x_star and A^a b onto first a physical channels; positive spatial frequencies retained")
    return problem


build = build_problem
