"""Small, self-contained real TT/MPO arithmetic for correctness experiments.

All cores and linear algebra remain on the input torch device.  TT-round is
deterministic left QR / right SVD with a relative Frobenius tolerance.
"""
import math
import torch


def _rank(s, delta):
    if delta <= 0:
        return len(s)
    tails = torch.cumsum(s.square().flip(0), 0).flip(0)
    # Retain the smallest positive rank whose discarded tail is <= delta.
    eligible = torch.nonzero(tails <= delta * delta).flatten()
    return max(1, int(eligible[0])) if len(eligible) else len(s)


def dense_to_tt(vector, dims, eps=0.0):
    dims = tuple(int(n) for n in dims)
    if vector.numel() != math.prod(dims):
        raise ValueError('Tensor dimensions do not match vector size.')
    if len(dims) == 1:
        return [vector.reshape(1, dims[0], 1).clone()]
    delta = float(eps) * float(torch.linalg.vector_norm(vector)) / math.sqrt(len(dims)-1)
    cores, work, rank = [], vector.reshape(dims), 1
    for n in dims[:-1]:
        u, s, vh = torch.linalg.svd(work.reshape(rank*n, -1), full_matrices=False)
        keep = _rank(s, delta)
        cores.append(u[:, :keep].reshape(rank, n, keep))
        work = s[:keep, None] * vh[:keep, :]
        rank = keep
    cores.append(work.reshape(rank, dims[-1], 1))
    return cores


def to_dense(cores):
    work = cores[0]
    for core in cores[1:]:
        work = torch.tensordot(work, core, dims=([-1], [0]))
    return work.reshape(-1)


def dense_to_mpo(matrix, dims, eps=0.0):
    dims = tuple(dims)
    d = len(dims)
    if tuple(matrix.shape) != (math.prod(dims), math.prod(dims)):
        raise ValueError('Matrix dimensions do not match mode sizes.')
    order = [axis for mu in range(d) for axis in (mu, d+mu)]
    interleaved = matrix.reshape(dims+dims).permute(order).contiguous()
    cores = dense_to_tt(interleaved, [n*n for n in dims], eps)
    return [core.reshape(core.shape[0], n, n, core.shape[-1])
            for core, n in zip(cores, dims)]


def mpo_to_dense(cores):
    d = len(cores)
    interleaved = to_dense(cores).reshape([n for c in cores for n in c.shape[1:3]])
    order = list(range(0, 2*d, 2)) + list(range(1, 2*d, 2))
    return interleaved.permute(order).reshape(math.prod(c.shape[1] for c in cores), -1)


def scale(cores, alpha):
    return [cores[0] * alpha] + list(cores[1:])


def add(left, right, alpha=1.0):
    right = scale(right, alpha)
    if len(left) == 1:
        return [left[0] + right[0]]
    result = [torch.cat((left[0], right[0]), dim=2)]
    for a, b in zip(left[1:-1], right[1:-1]):
        out = a.new_zeros((a.shape[0]+b.shape[0], a.shape[1], a.shape[2]+b.shape[2]))
        out[:a.shape[0], :, :a.shape[2]] = a
        out[a.shape[0]:, :, a.shape[2]:] = b
        result.append(out)
    result.append(torch.cat((left[-1], right[-1]), dim=0))
    return result


def dot(left, right):
    env = left[0].new_ones((1, 1))
    for a, b in zip(left, right):
        env = torch.einsum('ab,aic,bid->cd', env, a, b)
    return env.squeeze()


def left_canonical(cores):
    result = list(cores)
    for mu in range(len(result)-1):
        a = result[mu]
        q, r = torch.linalg.qr(a.reshape(-1, a.shape[-1]), mode='reduced')
        result[mu] = q.reshape(a.shape[0], a.shape[1], q.shape[1])
        result[mu+1] = torch.tensordot(r, result[mu+1], dims=([1], [0]))
    return result


def norm(cores):
    # QR avoids cancellation when the tensor is a difference of close tensors.
    return torch.linalg.vector_norm(left_canonical(cores)[-1])


def round_tt(cores, eps):
    if len(cores) == 1:
        return list(cores)
    result = left_canonical(cores)
    delta = float(eps) * float(torch.linalg.vector_norm(result[-1])) / math.sqrt(len(result)-1)
    for mu in range(len(result)-1, 0, -1):
        core = result[mu]
        mat=core.reshape(core.shape[0],-1)
        if mat.shape[0]>=64 and mat.shape[1]>=3*mat.shape[0]:
            q,r=torch.linalg.qr(mat.T,mode='reduced')
            u,s,vh=torch.linalg.svd(r.T,full_matrices=False)
            keep=_rank(s,delta)
            right=vh[:keep]@q.T
            del q,r
        else:
            u,s,vh=torch.linalg.svd(mat,full_matrices=False)
            keep=_rank(s,delta)
            right=vh[:keep].clone() if keep<vh.shape[0] else vh
        result[mu]=right.reshape(keep,core.shape[1],core.shape[2])
        transfer = u[:, :keep] * s[:keep]
        result[mu-1] = torch.tensordot(result[mu-1], transfer, dims=([-1], [0]))
    return result


def matvec(operator, vector):
    result = []
    for a, x in zip(operator, vector):
        core = torch.einsum('aijb,cjd->acibd', a, x)
        result.append(core.reshape(a.shape[0]*x.shape[0], a.shape[1], a.shape[-1]*x.shape[-1]))
    return result


def storage(cores):
    return sum(c.numel()*c.element_size() for c in cores)


def max_rank(cores):
    return max(c.shape[-1] for c in cores)


class OrthogonalTTStack:
    """Batched independent orthogonal TT blocks; S = stack(T_b)/sqrt(P)."""
    def __init__(self, dims, rows, rank, seed, like):
        dims = tuple(dims)
        if rank > math.prod(dims) or rows % rank or rank < 1:
            raise ValueError('Require 1 <= rank <= N and rows divisible by rank.')
        self.blocks = rows // rank
        self.rows, self.rank = rows, rank
        ranks = [0]*(len(dims)+1)
        ranks[-1] = 1
        for mu in range(len(dims)-1, -1, -1):
            ranks[mu] = min(rank, dims[mu]*ranks[mu+1])
        generator = torch.Generator(device=like.device)
        generator.manual_seed(int(seed))
        self.cores = []
        for mu, n in enumerate(dims):
            left, right = ranks[mu], ranks[mu+1]
            z = torch.randn(self.blocks, n*right, left, dtype=like.dtype,
                            device=like.device, generator=generator)
            q, r = torch.linalg.qr(z, mode='reduced')
            signs = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            q = q * signs[:, None, :]
            self.cores.append(q.transpose(1, 2).reshape(self.blocks, left, n, right)
                              * math.sqrt(n*right/left))

    def apply(self, vector):
        env = vector[0].new_ones((self.blocks, 1, 1))
        for g, x in zip(reversed(self.cores), reversed(vector)):
            env = torch.einsum('paib,cid,pbd->pac', g, x, env)
        return env.reshape(-1) / math.sqrt(self.blocks)
