"""The existing inconsistent Neumann problem, using source-aligned TT containers.

Mathematical source: five_case_comparison_20261023/cases/neumann.py:16--19
and cases/_common.py:36--41,86--140. No global vector or matrix is formed.
The manufactured reference is used only to construct the test RHS and by
evaluate(); spd_system() does not read it.
"""
from __future__ import annotations

import math

try:
    from .shared import core, torch, np, add_tt
except ImportError:
    from shared import core, torch, np, add_tt


def _compact_qr(x):
    """Match the existing case's two QR sweeps without SVD truncation."""
    cs = [g.clone() for g in x.cores]
    for k in range(len(cs)-1):
        left, n, right = cs[k].shape
        q, r = torch.linalg.qr(cs[k].reshape(left*n, right), mode="reduced")
        cs[k] = q.reshape(left, n, q.shape[1])
        cs[k+1] = torch.tensordot(r, cs[k+1], dims=([1], [0]))
    for k in range(len(cs)-1, 0, -1):
        left, n, right = cs[k].shape
        q, r = torch.linalg.qr(cs[k].reshape(left, n*right).T, mode="reduced")
        cs[k] = q.T.reshape(q.shape[1], n, right).clone()
        cs[k-1] = torch.tensordot(cs[k-1], r.T, dims=([2], [0]))
    return core.TTN(cs)


def _sum(vectors, weights):
    result = core.scale_left(vectors[0], weights[0])
    for vector, weight in zip(vectors[1:], weights[1:]):
        if weight != 0:
            result = add_tt(result, core.scale_left(vector, weight))
    return result


def apply_mpo(operator, x):
    """Exact local MPO/TT contraction; cores have axes (bond,out,in,bond)."""
    if len(operator) != x.d or tuple(h.shape[2] for h in operator) != x.shape:
        raise ValueError("MPO and vector dimensions disagree")
    result = []
    for h, g in zip(operator, x.cores):
        product = torch.einsum("aijb,cjd->acibd", h, g)
        result.append(product.reshape(h.shape[0]*g.shape[0], h.shape[1],
                                      h.shape[3]*g.shape[2]))
    return core.TTN(result)


def _neumann_mpo(n, d, diffusion):
    local = torch.diag(torch.tensor([1.]+[2.]*(n-2)+[1.], dtype=torch.float64))
    off = torch.ones(n-1, dtype=torch.float64)
    local -= torch.diag(off, 1)+torch.diag(off, -1)
    local *= diffusion/(4*d)
    eye = torch.eye(n, dtype=torch.float64)
    operator = []
    for k in range(d):
        block = torch.zeros((2, n, n, 2), dtype=torch.float64)
        block[0, :, :, 0] = eye
        block[1, :, :, 1] = eye
        block[0, :, :, 1] = local
        if k == 0:
            block = block[0:1]
        if k == d-1:
            block = block[:, :, :, 1:2]
        operator.append(block.contiguous())
    return tuple(operator)


def _manufactured_reference(n, d, seed, terms):
    """Same coefficients, draw order and DCT basis as the existing case.

    Each product has one zero-mean factor. The n-by-n local cosine basis is
    reused; it is never a global n**d array.
    """
    rng = np.random.default_rng(seed)
    grid, frequencies = np.arange(n)+.5, np.arange(n)
    modes = np.cos(np.pi*grid[:, None]*frequencies[None, :]/n)
    modes[:, 0] /= math.sqrt(n)
    modes[:, 1:] *= math.sqrt(2./n)
    vectors, weights = [], []
    for j in range(terms):
        factors = []
        for mu in range(d):
            coefficients = rng.normal(size=n)/np.sqrt(1.+frequencies)
            if mu == j % d:
                coefficients[0] = 0.
            factor = modes @ coefficients
            if mu == j % d:
                factor -= factor.mean()
            factor = factor/np.linalg.norm(factor)
            factors.append(torch.as_tensor(factor, dtype=torch.float64).reshape(1, n, 1))
        vectors.append(core.TTN(factors))
        weights.append(float(rng.normal()))
    reference = _compact_qr(_sum(vectors, weights))
    return core.scale_left(reference, 1/core.norm_tt(reference))


def build_problem(n, d=5, seed=2026, reference_terms=3,
                  null_component=.1, diffusion=1):
    """Return A, inconsistent b, and the independently recorded Drazin target."""
    for name, value in (("n", n), ("d", d), ("seed", seed),
                        ("reference_terms", reference_terms)):
        if isinstance(value, bool) or int(value) != value:
            raise ValueError(f"{name} must be an integer")
    n, d, seed, reference_terms = map(int, (n, d, seed, reference_terms))
    diffusion, null_component = float(diffusion), float(null_component)
    if n < 3 or d < 2 or seed < 0 or reference_terms < 1:
        raise ValueError("Require n>=3, d>=2, seed>=0, reference_terms>=1")
    if not math.isfinite(diffusion) or diffusion <= 0 or not math.isfinite(null_component):
        raise ValueError("diffusion must be positive and finite; null_component finite")
    shape = (n,)*d
    operator = _neumann_mpo(n, d, diffusion)
    q = core.TTN([torch.full((1, n, 1), 1/math.sqrt(n), dtype=torch.float64)
                  for _ in range(d)])
    reference = _manufactured_reference(n, d, seed, reference_terms)

    def action(x):
        return apply_mpo(operator, x)

    b = _compact_qr(_sum([action(reference), q], [1., null_component]))
    spectral_norm = diffusion*math.cos(math.pi/(2*n))**2
    metadata = dict(
        family="neumann", shape=list(shape), N=n**d, n=n, d=d, index=1,
        symmetric=True, boundary="homogeneous Neumann", problem_seed=seed,
        parameters=dict(n=n, d=d, seed=seed, reference_terms=reference_terms,
                        null_component=null_component, diffusion=diffusion),
        operator="diffusion/(4*d) times the unscaled path-Laplacian Kronecker sum",
        operator_ranks=[int(h.shape[3]) for h in operator[:-1]],
        operator_spectral_norm=spectral_norm,
        smallest_positive_eigenvalue=diffusion/d*math.sin(math.pi/(2*n))**2,
        rhs="b=A*x_star+null_component*q, with ||q||=1 and A*q=0",
        reference="normalized three-or-configured-term broad-frequency zero-mean product sum; x_star=A^D*b",
        reference_max_rank=max(reference.ranks),
        reference_use="test RHS construction and offline diagnostics only",
        dense_global_objects=False,
        primary_metric="norm((A+q*q^T)*x-(b-q*(q^T*b)))/norm(b-q*(q^T*b))",
        backward_error="norm(A*(b-A*x))/(norm(A,2)^2*norm(x)+norm(A*b))",
        original_residual_floor="abs(q^T*b)/norm(b)",
        scaling_note="No h^(-2) factor; preserves the existing Neumann case definition.")
    return dict(shape=shape, b=b, reference=reference, q=q,
                operator_cores=operator, action=action, index=1, metadata=metadata)


def spd_system(problem):
    """Return G=A+qq^T, f=b-q(q^Tb) without accessing the reference solution."""
    if problem["index"] != 1 or not problem["metadata"].get("symmetric", False):
        raise ValueError("The constraint requires the symmetric index-one Neumann case")
    q, b, operator = problem["q"], problem["b"], problem["operator_cores"]
    if any(g.shape[0] != 1 or g.shape[2] != 1 for g in q.cores):
        raise ValueError("The normalized Neumann null vector must have TT rank one")
    if abs(core.norm_tt(q)-1.) > 1e-12:
        raise ValueError("The Neumann null vector is not normalized")
    projector = [torch.outer(g[0, :, 0], g[0, :, 0]).reshape(1, g.shape[1], g.shape[1], 1)
                 for g in q.cores]
    result = []
    for k, (a, p) in enumerate(zip(operator, projector)):
        if k == 0:
            result.append(torch.cat((a, p), dim=3))
        elif k == len(operator)-1:
            result.append(torch.cat((a, p), dim=0))
        else:
            block = a.new_zeros((a.shape[0]+1, a.shape[1], a.shape[2], a.shape[3]+1))
            block[:a.shape[0], :, :, :a.shape[3]] = a
            block[a.shape[0]:, :, :, a.shape[3]:] = p
            result.append(block)
    coefficient = core.inner_tt(q, b)
    rhs = _compact_qr(_sum([b, q], [1., -coefficient]))
    constraint = dict(reformulation="G=A+q*q^T; f=b-q*(q^T*b)",
                      target="unique zero-mean Drazin solution of the original inconsistent problem",
                      null_coefficient=coefficient,
                      reference_used=False, explicit_global_matrix=False,
                      operator_ranks=[int(h.shape[3]) for h in result[:-1]])
    return tuple(result), rhs, constraint


def _ratio(numerator, denominator):
    return float(numerator/denominator) if denominator > 0 else (0. if numerator == 0 else math.inf)


def evaluate(x, problem):
    """Offline, nontruncating TT diagnostics; never constructs an A**2 MPO."""
    if x.shape != problem["shape"]:
        raise ValueError("The candidate shape differs from the problem")
    b, q, action = problem["b"], problem["q"], problem["action"]
    xnorm, bnorm = core.norm_tt(x), core.norm_tt(b)
    bq, xq = core.inner_tt(q, b), core.inner_tt(q, x)
    residual = _sum([b, action(x)], [1., -1.])
    original_norm = core.norm_tt(residual)
    transformed_norm = core.norm_tt(action(residual))
    abnorm = core.norm_tt(action(b))
    f = _sum([b, q], [1., -bq])
    fnorm = core.norm_tt(f)
    constrained = _sum([residual, q], [1., -(bq+xq)])
    constrained_norm = core.norm_tt(constrained)
    reference = problem["reference"]
    error = core.norm_tt(_sum([x, reference], [1., -1.]))
    reference_norm = core.norm_tt(reference)
    spectral_norm = float(problem["metadata"]["operator_spectral_norm"])
    return dict(
        transformed_relative_residual=_ratio(transformed_norm, abnorm),
        constrained_relative_residual=_ratio(constrained_norm, fnorm),
        actual_relative_drazin_error=_ratio(error, reference_norm),
        relative_nullspace_component=_ratio(abs(xq), xnorm),
        original_relative_residual=_ratio(original_norm, bnorm),
        original_residual_floor=_ratio(abs(bq), bnorm),
        spectral_backward_error=_ratio(transformed_norm, spectral_norm**2*xnorm+abnorm),
        solution_norm=xnorm, nullspace_component=abs(xq),
        transformed_residual_norm=transformed_norm, original_residual_norm=original_norm,
        constrained_residual_norm=constrained_norm)
