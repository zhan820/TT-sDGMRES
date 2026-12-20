"""Fixed BTTS and row-wise Gaussian Khatri–Rao sketches for TT vectors."""

import math

import torch


def make_sketch(shape, kind, rows, block_rank, seed, device):
    """Sample once, using the reference solver's private FP64 CPU stream.

    The BTTS cores use the same orthogonal-block sampling rule as TTStack
    (Cazeaux et al., arXiv:2603.11009, Definition 3.4). KRP uses independent
    Gaussian row factors, without QR.
    """
    if kind not in ("btts", "krp"):
        raise ValueError("sketch must be 'btts' or 'krp'")
    if not shape or min(shape) < 1 or rows < 1:
        raise ValueError("mode sizes and sketch row count must be positive")
    rank = block_rank if kind == "btts" else 1
    if rank < 1 or rank > math.prod(shape) or rows % rank:
        raise ValueError("block_rank must divide rows and lie in [1, prod(shape)]")
    blocks = rows // rank
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # A suffix of length one may have fewer entries than the block rank.
    ranks = [1] * (len(shape) + 1)
    for k in reversed(range(len(shape))):
        ranks[k] = min(rank, shape[k] * ranks[k + 1])

    factors = []
    for k, n in enumerate(shape):
        left, right = ranks[k], ranks[k + 1]
        g = torch.randn(blocks, n * right, left, dtype=torch.float64,
                        device="cpu", generator=rng)
        if kind == "btts":
            q, r = torch.linalg.qr(g, mode="reduced")
            diagonal = r.diagonal(dim1=-2, dim2=-1)
            signs = torch.where(diagonal < 0, -1., 1.)
            g = (q * signs.unsqueeze(1)) * math.sqrt(n * right / left)
        core = g.transpose(1, 2).reshape(blocks, left, n, right)
        factors.append(core.contiguous().to(device))
    return _Sketch(tuple(factors), blocks)


class _Sketch:
    def __init__(self, factors, blocks):
        self.factors = factors
        self.blocks = blocks
        self.scale = 1.0 / math.sqrt(blocks)

    def __call__(self, v):
        return self.apply_chain((), v)

    def apply_chain(self, operators, v):
        """Return S @ A1 @ ... @ Ap @ v, with MPOs in left-to-right order.

        Sweep from the last mode to the first, retaining one bond per layer.
        No product MPO, intermediate TT vector or global sketch is formed.
        """
        if len(v) != len(self.factors) or any(len(a) != len(v) for a in operators):
            raise ValueError("sketch, vector and MPOs must have the same order")
        env = v[0].new_ones((self.blocks, 1, 1))
        for k in reversed(range(len(v))):
            core, random = v[k], self.factors[k]
            layers = tuple(a[k] for a in operators)
            # Limit scratch for the permuted intermediate matrices to roughly
            # 64 MiB per batch, in addition to the incoming and outgoing bonds.
            bonds = math.prod(max(a.shape[0], a.shape[3]) for a in layers)
            width = (random.shape[1] * random.shape[2] * bonds * core.shape[2]
                     if layers else core.shape[0] * core.shape[1] * random.shape[3])
            batch = max(1, (64 * 1024**2) // (3 * width * core.element_size()))
            if batch >= self.blocks:
                env = _contract(random, layers, core, env)
            else:
                out = core.new_empty((self.blocks, random.shape[1],
                                      *(a.shape[0] for a in layers), core.shape[0]))
                for start in range(0, self.blocks, batch):
                    part = slice(start, start + batch)
                    out[part] = _contract(random[part], layers, core, env[part])
                env = out
        return env.reshape(-1) * self.scale


def _contract(random, layers, core, env):
    """Contract one mode, with random cores (blocks, left, mode, right)."""
    count, left, n, right = random.shape
    xl, nx, xr = core.shape
    if not layers:
        # Contract the vector bond first to keep the physical-mode buffer small.
        tmp = core.reshape(xl * nx, xr) @ env.reshape(count * right, xr).T
        tmp = tmp.reshape(xl, nx, count, right).permute(2, 1, 3, 0)
        return torch.bmm(random.reshape(count, left, n * right),
                         tmp.reshape(count, n * right, xl))

    # Layout: block, sketch bond, physical mode, MPO bonds, vector bond.
    tmp = torch.bmm(random.reshape(count, left * n, right),
                    env.reshape(count, right, -1))
    tmp = tmp.reshape(count, left, n, *(a.shape[3] for a in layers), xr)
    for mode, a in enumerate(layers, start=2):
        # Replace (output mode, right bond) by (left bond, input mode).
        tmp = torch.tensordot(tmp, a, dims=([mode, mode + 1], [1, 3]))
        tmp = tmp.movedim((-2, -1), (mode, mode + 1))
    return torch.tensordot(tmp, core, dims=([-2, -1], [1, 2]))
