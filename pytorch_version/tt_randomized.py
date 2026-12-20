"""Experimental sketch-based compression of a TT sum, with deterministic checks.

The sum is never assembled into large block-diagonal TT cores. Random TT
right sketches select left projection spaces. For certification, each input
is first right-canonicalized without truncation. At each cut the sum of the
local projection-defect Frobenius norms bounds that cut's discarded tensor.
Different cuts have orthogonal left ranges, hence their bounds combine in
quadrature. This conservative certificate may reject a useful sketch.

Like the budgeted SVD certificate, this is an exact-arithmetic projection
bound, NOT a rigorous enclosure of floating-point errors. Failed checks or
exhausted adaptive ranks fall back to deterministic budgeted compression.
The implementation is opt-in: certification/canonicalization can cost more
than it saves, especially for small tensors or strongly cancelling sums.
Per-term defects may cancel through different right-tail bases. The triangle
bound deliberately does not credit that cancellation, so even a sketch wide
enough for the sum's exact rank may be rejected and use the fallback.

Related randomized TT sum algorithms: https://arxiv.org/abs/2110.04393 .
This implementation's conservative per-term certificate is not a claim to
reproduce the paper's particular algorithm or published speedup.
"""

import math
import operator

import torch

try:
    from . import tt_core as _core
    from .tt_candidate import ttn_combine_budgeted, _upward
except ImportError:
    import tt_core as _core
    from tt_candidate import ttn_combine_budgeted, _upward


TT_RANDOMIZED_VERSION = 1


def _integer(value, name, minimum):
    if isinstance(value, bool) or str(getattr(value, 'dtype', '')) in ('bool', 'torch.bool'):
        raise ValueError(name + ' must be an integer.')
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(name + ' must be an integer.') from exc
    if value < minimum:
        raise ValueError(name + ' is too small.')
    return value


def _right_canonical_copy(vector):
    cores = _core._ttn_copy_cores64(vector)
    for k in range(vector.d - 1, 0, -1):
        r, n, s = cores[k].shape
        q, transfer = torch.linalg.qr(cores[k].reshape(r, n * s).T, mode='reduced')
        cores[k] = q.T.reshape(q.shape[1], n, s).contiguous()
        cores[k - 1] = torch.tensordot(cores[k - 1], transfer.T, dims=([2], [0]))
    if any(not bool(torch.isfinite(g).all()) for g in cores):
        raise FloatingPointError('Randomized input canonicalization became nonfinite.')
    return cores


def _sketch_attempt(terms, coefficients, shape, rank, generator):
    d = len(shape)
    device = terms[0][0].device
    natural = [min(math.prod(shape[:k]), math.prod(shape[k:])) for k in range(1, d)]
    sketch_ranks = [1] + [min(rank, r) for r in natural] + [1]
    probes = [torch.randn(sketch_ranks[k], shape[k], sketch_ranks[k + 1],
                          device=device, dtype=torch.float64, generator=generator)
              / math.sqrt(shape[k] * sketch_ranks[k + 1]) for k in range(d)]
    environments = []
    for cores in terms:
        env = [None] * (d + 1)
        env[d] = cores[-1].new_ones((1, 1))
        for k in range(d - 1, 0, -1):
            work = torch.einsum('aib,bd->aid', cores[k], env[k + 1])
            env[k] = torch.einsum('aid,cid->ac', work, probes[k])
        environments.append(env)
    left = [cores[0].new_full((1, 1), coefficient)
            for cores, coefficient in zip(terms, coefficients)]
    result, cut_bounds = [], []
    for k in range(d - 1):
        local = [torch.einsum('ab,bic->aic', projection, cores[k])
                 for projection, cores in zip(left, terms)]
        rows = local[0].shape[0] * shape[k]
        matrices = [g.reshape(rows, g.shape[2]) for g in local]
        sample = sum((matrix @ env[k + 1] for matrix, env in zip(matrices, environments)),
                     matrices[0].new_zeros((rows, sketch_ranks[k + 1])))
        if not bool(torch.isfinite(sample).all()):
            raise FloatingPointError('Random TT sketch is nonfinite.')
        q, _ = torch.linalg.qr(sample, mode='reduced')
        left = [q.T @ matrix for matrix in matrices]
        defects = [_core._stable_norm(matrix - q @ projection)
                   for matrix, projection in zip(matrices, left)]
        cut_bounds.append(_upward(math.fsum(defects)))
        result.append(q.reshape(local[0].shape[0], shape[k], q.shape[1]))
    last = sum((torch.einsum('ab,bic->aic', projection, cores[-1])
                for projection, cores in zip(left, terms)),
               terms[0][-1].new_zeros((left[0].shape[0], shape[-1], 1)))
    result.append(last)
    bound = _upward(math.hypot(*cut_bounds)) if cut_bounds else 0.0
    norm = _core._stable_norm(last)  # result is LEFT canonical, center at last core.
    if not math.isfinite(bound) or not math.isfinite(norm):
        raise FloatingPointError('Randomized candidate has nonfinite error/norm.')
    return _core.TTN(result), bound, norm


def ttn_combine_randomized(vectors, coefficients, eps, *, rank_start=32,
                           seed=0, max_attempts=2, budget_fraction=0.1,
                           fast=True, norm_cache=None, return_info=False):
    """Adaptive randomized projection, otherwise deterministic budgeted fallback.

    rank_start is an initial sketch width, not a hard solution-rank cap.
    The local RNG does not consume the caller's global Torch RNG state.
    Output may be LEFT canonical; never assume its first core gives the norm.
    """
    eps = _core._validate_eps(eps)
    rank_start = _integer(rank_start, 'rank_start', 1)
    seed = _integer(seed, 'seed', 0)
    if seed >= 2 ** 63:
        raise ValueError('seed must be below 2**63.')
    max_attempts = _integer(max_attempts, 'max_attempts', 1)
    if not isinstance(fast, bool):
        raise ValueError('fast must be a bool.')
    budget_fraction = float(budget_fraction)
    if not math.isfinite(budget_fraction) or not 0 < budget_fraction < 1:
        raise ValueError('budget_fraction must be between 0 and 1.')
    vectors, coefficients = list(vectors), list(coefficients)
    if not vectors or len(vectors) != len(coefficients):
        raise ValueError('Randomized sum needs equally sized nonempty inputs.')
    for vector in vectors:
        _core._validate_cores(vector.cores)
        _core._check_pair(vectors[0], vector, 'randomized combination')
    coefficients = [float(c) for c in coefficients]
    if any(not math.isfinite(c) for c in coefficients):
        raise FloatingPointError('Randomized coefficients must be finite.')
    active = [(v, c) for v, c in zip(vectors, coefficients) if c != 0]
    for vector, _ in active:
        if any(not bool(torch.isfinite(g).all()) for g in vector.cores):
            raise FloatingPointError('Randomized input cores must be finite.')
    info = dict(strategy='budgeted', compression='randomized', fallback=False,
                attempts=0, truncation_error_bound=None, truncation_certified=False,
                round_count=0, peak_rank=0, budget_fraction=budget_fraction,
                candidate_norm=None, fallback_reason=None, randomized_attempts=0,
                randomized_fallback=False, randomized_sketch_rank=None,
                randomized_projection_bound=None, randomized_peak_rank=0,
                randomized_input_copy_bytes=0)

    def finish(result):
        return (result, info) if return_info else result

    def fallback(reason):
        result, deterministic = ttn_combine_budgeted(
            vectors, coefficients, eps, budget_fraction=budget_fraction,
            fast=fast, norm_cache=norm_cache, return_info=True)
        peak = max(info['peak_rank'], deterministic['peak_rank'])
        info.update(deterministic)
        info['peak_rank'] = peak
        info.update(compression='randomized', randomized_fallback=True,
                    randomized_fallback_reason=reason)
        return finish(result)

    if eps == 0:
        return fallback('zero_tolerance')
    if not active:
        info.update(truncation_error_bound=0.0, truncation_certified=True,
                    candidate_norm=0.0)
        return finish(_core._ttn_zero(vectors[0].shape, device=vectors[0].device))
    try:
        terms = [_right_canonical_copy(v) for v, _ in active]
        info['randomized_input_copy_bytes'] = sum(g.numel() * g.element_size()
                                                 for cores in terms for g in cores)
        generator = torch.Generator(device=vectors[0].device)
        generator.manual_seed(seed)
        rank = rank_start
        for attempt in range(1, max_attempts + 1):
            info.update(attempts=attempt, randomized_attempts=attempt,
                        randomized_sketch_rank=rank)
            result, bound, norm = _sketch_attempt(
                terms, [c for _, c in active], vectors[0].shape, rank, generator)
            info['peak_rank'] = max(info['peak_rank'], max(result.ranks, default=1))
            info['randomized_peak_rank'] = info['peak_rank']
            info['randomized_projection_bound'] = bound
            if bound <= 0.99 * ((eps * norm) / (1 + eps)):
                info.update(truncation_error_bound=bound, truncation_certified=True,
                            candidate_norm=norm)
                return finish(result)
            rank *= 2
        del terms
    except (torch.linalg.LinAlgError, FloatingPointError, OverflowError):
        return fallback('unsafe_randomized_arithmetic')
    return fallback('projection_certificate_failed')
