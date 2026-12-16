"""Apply the archived TTStack map to full vectors, without converting x to TT.

Only the random map is split. For 12^7 with 60 blocks of rank 8, each
application uses (480 x 20736) @ (20736 x 1728) and 60 small block products.
The map takes 126.56 MiB and the large intermediate takes 6.33 MiB in FP64.
"""
import math

import torch


def _contract(cores):
    """Combine a nonempty contiguous group into (blocks, left, sites, right)."""
    part = cores[-1]
    p, _, _, end = part.shape
    for core in reversed(cores[:-1]):
        _, r, n, s = core.shape
        part = torch.bmm(core.reshape(p, r*n, s), part.reshape(p, s, -1))
        part = part.reshape(p, r, -1, end)
    return part


class FullStack:
    @torch.no_grad()
    def __init__(self, sketch, device=None):
        self.shape = tuple(sketch.shape)
        self.rows, self.blocks = int(sketch.rows), int(sketch.blocks)
        self.scale = float(sketch.scale)
        self.n = math.prod(self.shape)
        cores = tuple(c if device is None else c.to(device) for c in sketch.cores)
        if not cores or len(cores) != len(self.shape) or self.rows % self.blocks:
            raise ValueError('Expected one TTStack core for each input mode')
        r0 = prev = self.rows // self.blocks
        for c, n in zip(cores, self.shape):
            if (c.ndim != 4 or c.shape[:3] != (self.blocks, prev, n)
                    or c.dtype != torch.float64 or c.device != cores[0].device):
                raise ValueError('Incompatible TTStack dimensions, dtype or device')
            prev = c.shape[-1]
        if prev != 1:
            raise ValueError('Invalid TTStack boundary rank')
        if len(cores) == 1:
            self.split = 0
            self.left = None
            self.right = cores[0].reshape(self.rows, self.n).contiguous()
        else:
            # Minimize cached elements. A block stores r0 * left_size * r
            # entries on the left of the split and r * right_size on the right.
            def size(k):
                nl = math.prod(self.shape[:k])
                return cores[k].shape[1] * (r0 * nl + self.n // nl)
            self.split = k = min(range(1, len(cores)), key=size)
            self.nl = math.prod(self.shape[:k])
            self.nr = self.n // self.nl
            self.right = _contract(cores[k:]).reshape(-1, self.nr).contiguous()
            left = _contract(cores[:k]).transpose(2, 3)
            self.left = left.reshape(self.blocks, r0, -1).contiguous()
        self.storage_bytes = sum(t.numel()*t.element_size()
                                 for t in (self.right, self.left) if t is not None)

    @torch.no_grad()
    def apply(self, x):
        if x.shape != (self.n,) or x.dtype != torch.float64 or x.device != self.right.device:
            raise ValueError('Expected a matching FP64 full vector on the map device')
        if self.left is None:
            return torch.mv(self.right, x) * self.scale
        # Group each output block's internal TT index and left physical
        # indices in this order so the second stage is a view and one bmm.
        env = torch.mm(self.right, x.view(self.nl, self.nr).T)
        values = torch.bmm(self.left, env.view(self.blocks, -1, 1))
        return values.view(self.rows) * self.scale

    __call__ = apply


def make_full_stack(sketch, device=None):
    """Precontract one fixed map, preserving all its cores, row order and scale."""
    return FullStack(sketch, device)
