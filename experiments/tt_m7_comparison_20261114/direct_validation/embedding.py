"""Fixed transformed-residual spaces and squared-norm distortion for Fig. 5.12.

Build Q once per problem, before sampling any map. KRP is the rank-one
Gaussian chain. The project's BTTS uses the row-Stiefel generator called
"otts" in the archived implementation, with capped suffix ranks and scale
1/sqrt(P). The Gaussian TTStack controls use iid N(0, 1/R) cores.
"""

import math

from engine import core, make_bounded_sketch, torch
from suite_models import _dense, build


_ROUND_EPS = 1e-13
_THEORY_ROWS = 5152
_THEORY_RANK = 8


def _unit(x):
    length = core.ttn_norm(x)
    if not math.isfinite(length) or length <= 1e-12:
        raise ArithmeticError(f"Dependent or nonfinite TT direction, norm={length}")
    return x.scaled(1.0 / length)


def _orthogonalize(x, basis):
    """Two full MGS passes with deterministic TT-SVD rounding."""
    x = _unit(core.ttn_round(x, _ROUND_EPS))
    for _ in range(2):
        for v in basis:
            h = core.ttn_inner(v, x)
            if abs(h) > 1e-15:
                x = core.ttn_axpy(x, v, -h, eps=_ROUND_EPS)
        x = _unit(x)
    return x


def _gram_error(basis):
    return math.sqrt(sum(
        (1 if i == j else 2) * (core.ttn_inner(x, y) - int(i == j)) ** 2
        for i, x in enumerate(basis) for j, y in enumerate(basis[:i + 1])
    ))


def _dense_columns(basis):
    return torch.stack([_dense(x) for x in basis], dim=1)


def _check_space(problem, vectors, basis):
    """Rebuild both spans with the independent full-vector stencil."""
    op, a = problem["A_operator"], problem["index"]

    def power(x, k):
        for _ in range(k):
            x = op @ x
        return x

    g = power(_dense(problem["b"]), a)
    v = [g / torch.linalg.vector_norm(g)]
    for _ in range(1, len(vectors)):
        w = op @ v[-1]
        for _ in range(2):
            for u in v:
                w = w - torch.dot(u, w) * u
        v.append(w / torch.linalg.vector_norm(w))
    images = [g] + [power(x, a + 1) for x in v]
    ref = torch.linalg.qr(torch.stack(images, dim=1), mode="reduced").Q
    errors = {}
    for key, dense, expected in (
        ("dense_V_error", _dense_columns(vectors), torch.stack(v, dim=1)),
        ("dense_Q_error", _dense_columns(basis), ref),
    ):
        # This projection test is invariant to column signs and basis rotations.
        error = float(torch.linalg.matrix_norm(expected - dense @ (dense.T @ expected)))
        if not math.isfinite(error) or error > 1e-9:
            raise ArithmeticError(f"{key}={error}")
        errors[key] = error
    return errors


@torch.inference_mode()
def make_space(case, n, d, q, device, smoke=False):
    """Return q orthonormal TT columns for span(A^a b, A^(a+1) V_{q-1})."""
    if case not in ("poisson", "jordan") or q < 2:
        raise ValueError("Expected poisson or jordan and q >= 2")
    if smoke and n**d * q > 2**20:
        raise ValueError("The explicit smoke check requires a small grid")
    problem = build(case, n, d, device)
    a, meta = problem["index"], problem["metadata"]
    g = _unit(problem["power"](problem["b"], a))
    vectors, basis = [g], [g]
    for j in range(q - 1):
        # Apply the actual MPO power before the independent image-space MGS.
        image = problem["power"](vectors[j], a + 1)
        basis.append(_orthogonalize(image, basis))
        if j + 1 < q - 1:
            vectors.append(_orthogonalize(problem["action"](vectors[j]), vectors))

    orth_v, orth_q = _gram_error(vectors), _gram_error(basis)
    if not math.isfinite(orth_v + orth_q) or max(orth_v, orth_q) > 1e-9:
        raise ArithmeticError(f"Gram errors for V and Q are {orth_v}, {orth_q}")
    audit = dict(case=case, n=n, d=d, N=n**d, index=a, dim=q, q=q, k=q - 1,
                 operator_hash=meta["operator_hash"], rhs_hash=meta["rhs_hash"],
                 round_eps=_ROUND_EPS, orth_V=orth_v, orth_Q=orth_q,
                 max_rank=max(max(x.ranks) for x in vectors + basis))
    if smoke:
        audit.update(_check_space(problem, vectors, basis))
    return basis, audit


def _check_prefix(sketch, s, dense, z, sv):
    """Expand just the requested complete blocks with their own normalization."""
    rank, p = sketch.block_rank, s // sketch.block_rank
    block = sketch.cores[0][:p]
    for factor in sketch.cores[1:]:
        block = torch.einsum("paxb,pbyc->paxyc", block, factor[:p]).flatten(2, 3)
    matrix = block.reshape(s, -1) / math.sqrt(p)
    if sketch.metadata.get("orthogonal_cores"):
        blocks = matrix.reshape(p, rank, -1)
        gram = blocks @ blocks.transpose(1, 2)
        identity = torch.eye(rank, device=z.device, dtype=z.dtype)
        torch.testing.assert_close(gram, (dense.shape[0] / s * identity).expand_as(gram),
                                   rtol=2e-10, atol=2e-11)
    torch.testing.assert_close(z, matrix @ dense, rtol=2e-10, atol=2e-11)
    expected = torch.linalg.svdvals(matrix @ torch.linalg.qr(dense, mode="reduced").Q)
    torch.testing.assert_close(sv, expected, rtol=2e-10, atol=2e-11)


def _groups(rows, ranks):
    regular = [s for s in rows if s != _THEORY_ROWS]
    if regular:
        yield "KRP", 1, 0, regular
        for r in ranks:
            yield "Gaussian TTStack", r, 2 * r - 1, regular
            yield "BTTS", r, 2 * r, regular
    if _THEORY_ROWS in rows:
        # Independent of the R=8 sweep, even when the same trial seed is used.
        yield "BTTS", _THEORY_RANK, 1, [_THEORY_ROWS]


@torch.inference_mode()
def trial(basis, seed, rows, ranks, smoke=False):
    """Return one paired sweep. Different s values in a group share blocks."""
    rows, ranks = list(rows), list(ranks)
    if not basis or not rows or len(set(rows)) != len(rows) or len(set(ranks)) != len(ranks):
        raise ValueError("Expected a nonempty basis and distinct sizes and ranks")
    if min(rows) < len(basis) or any(r < 2 for r in ranks):
        raise ValueError("Require s >= q and R >= 2 for the block methods")
    shape, device = basis[0].shape, basis[0].device
    if smoke and max(rows) * math.prod(shape) > 2**22:
        raise ValueError("The explicit smoke check requires a small sketch matrix")
    dense = _dense_columns(basis) if smoke else None
    records = []
    for method, rank, channel, sizes in _groups(rows, ranks):
        if any(s % rank for s in sizes):
            raise ValueError(f"Each row count must contain whole blocks of rank {rank}")
        kind = ("otts_r" if method == "BTTS" else "ttstack_r") + str(rank)
        map_seed = (int(seed) + 0x9E3779B9 * channel) % 2**32
        sketch = make_bounded_sketch(kind, shape, max(sizes), map_seed)
        sketch.cores = tuple(t.to(device) for t in sketch.cores)
        sketch.metadata["device"] = str(device)
        full = torch.stack([sketch.apply(x) for x in basis], dim=1)
        for s in sizes:
            p = s // rank
            # The kernel applied 1/sqrt(P_max) to every complete output block.
            z = full[:s] * math.sqrt(sketch.blocks / p)
            sv = torch.linalg.svdvals(z)
            if smoke:
                _check_prefix(sketch, s, dense, z, sv)
            lo, hi = float(sv[-1]), float(sv[0])
            delta = max(abs(lo * lo - 1), abs(hi * hi - 1))
            if not (0 <= lo <= hi and math.isfinite(delta)):
                raise ArithmeticError(f"Invalid restricted singular values {lo}, {hi}")
            records.append(dict(method=method, R=rank, P=p, s=s, seed=int(seed),
                                map_seed=map_seed, sigma_min=lo, sigma_max=hi, delta=delta))
    return records
