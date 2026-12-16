"""Four FP64 Drazin test problems, in C-order, for the TT and dense workers.

All operators use a sum of local tridiagonals. In the fourth problem the
first factor gates the other terms to the regular block. The reference
stencil, optional CUDA kernel and MPO never materialize a global matrix.
"""
import functools
import hashlib
import math

from engine import core, stable_norm, np, torch


def apply_mpo(operator, x):
    out = []
    for a, v in zip(operator, x.cores):
        t = torch.einsum('aijb,cjd->acibd', a, v)
        out.append(t.reshape(a.shape[0]*v.shape[0], a.shape[1], a.shape[3]*v.shape[2]))
    return core.TTN(out)


def power_mpo(local, exponent, gate=None):
    """Exact MPO for A^k of bond dimension k+1, including projected modes.

    A = L1 (x) I + gate (x) (L2 (+) ... (+) Ld).  Here gate is an
    idempotent commuting with L1, or the identity when omitted. The state
    counts powers still to distribute to subsequent modes.
    """
    if not isinstance(exponent, int) or exponent < 0:
        raise ValueError("Expected a nonnegative integer exponent")
    out = []
    for j, h in enumerate(local):
        n = h.shape[0]
        powers = [torch.eye(n, device=h.device, dtype=h.dtype)]
        for k in range(exponent):
            powers.append(h if k == 0 else powers[-1] @ h)
        incoming = [exponent] if j == 0 else range(exponent, -1, -1)
        outgoing = [0] if j == len(local)-1 else range(exponent, -1, -1)
        w = h.new_zeros((len(incoming), n, n, len(outgoing)))
        for i, a in enumerate(incoming):
            for t, b in enumerate(outgoing):
                if b <= a:
                    m = powers[a-b]
                    if j == 0 and b and gate is not None:
                        m = m @ gate
                    w[i, :, :, t] = m if b == 0 or b == a else math.comb(a, b)*m
        out.append(w)
    return tuple(out)


class Stencil:
    """Independent action on a vector, using only tridiagonal entries."""
    def __init__(self, name, local):
        self.name = name
        self.local = local
        self.d, self.n, _ = local.shape
        self.dims = (self.n,)*self.d
        self.device, self.dtype = local.device, local.dtype
        self.shape = (self.n**self.d,)*2
        self.diag = local.diagonal(dim1=1, dim2=2).contiguous()
        self.up = torch.nn.functional.pad(local.diagonal(1, 1, 2), (0, 1))
        self.down = torch.nn.functional.pad(local.diagonal(-1, 1, 2), (1, 0))
        self.storage_bytes = sum(t.numel()*t.element_size() for t in
                                 (self.diag, self.up, self.down))

    def __matmul__(self, x):
        if x.shape != (self.shape[1],) or x.dtype != self.dtype or x.device != self.device:
            raise ValueError('Expected a matching float64 vector')
        t = x.reshape(self.dims)
        out = torch.zeros_like(t)
        mode = (-1,) + (1,)*(self.d-1)
        for j in range(self.d):
            active = slice(None, -3) if j and self.name == 'jordan' else slice(None)
            z = t[active].movedim(j, 0)
            v = out[active].movedim(j, 0)
            v.addcmul_(z, self.diag[j].view(mode))
            v[:-1].addcmul_(z[1:], self.up[j, :-1].view(mode))
            v[1:].addcmul_(z[:-1], self.down[j, 1:].view(mode))
        return out.reshape(-1)


@functools.lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def stencil(X, Y, Diag, Up, Down, N: tl.constexpr, D: tl.constexpr,
                SIDE: tl.constexpr, Strides: tl.constexpr,
                JORDAN: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < N
        center = tl.load(X + i, mask=valid, other=0.)
        total = tl.full((BLOCK,), 0., tl.float64)
        for j in tl.static_range(0, D):
            coord = (i // Strides[j]) % SIDE
            right = tl.load(X + i + Strides[j], mask=valid & (coord < SIDE-1), other=0.)
            left = tl.load(X + i - Strides[j], mask=valid & (coord > 0), other=0.)
            offset = j*SIDE + coord
            part = tl.load(Diag + offset)*center
            part += tl.load(Up + offset)*right + tl.load(Down + offset)*left
            if JORDAN:
                if j > 0:
                    part = tl.where(i // Strides[0] < SIDE-3, part, 0.)
            total += part
        tl.store(Y + i, total, mask=valid)
    return stencil


def make_matvec(op, like):
    """Return the optimized action. Compare with op @ x before timing."""
    if op.dtype != like.dtype or op.device != like.device:
        raise ValueError('Stencil and test vector do not match')
    if like.device.type == 'cpu':
        return op.__matmul__
    n = op.shape[0]
    if like.device.type != 'cuda' or not 0 < n < 2**30:
        raise ValueError('Expected CUDA with a grid fitting int32 offsets')
    strides = tuple(math.prod(op.dims[j+1:]) for j in range(op.d))
    kernel = _kernel()
    block = 256

    def matvec(x):
        if x.shape != (n,) or x.device != op.device or x.dtype != op.dtype:
            raise ValueError('Expected a matching float64 vector')
        x = x.contiguous()
        y = torch.empty_like(x)
        kernel[((n + block - 1)//block,)](
            x, y, op.diag, op.up, op.down, n, op.d, op.n, strides,
            op.name == 'jordan', block, num_warps=4, enable_fp_fusion=False)
        return y
    return matvec


def _digest(cores):
    return hashlib.sha256(b''.join(t.detach().cpu().contiguous().numpy().tobytes()
                                   for t in cores)).hexdigest()


def _laplace(n):
    d = np.diff(np.eye(n), axis=0)
    return d.T @ d


def _rates(n, up, down):
    """Minus the backward generator, blocked jumps at both endpoints."""
    m = -np.diag(np.full(n-1, up), 1) - np.diag(np.full(n-1, down), -1)
    return m - np.diag(m.sum(axis=1))


def _gauss(n, center):
    return np.exp(-10*((np.arange(n)+.5)/n-center)**2)


def _product(start):
    return core.TTN([v.reshape(1, -1, 1).contiguous() for v in start])


def build(name, n, d, device):
    """Build the same operator and RHS for every solver on a given grid."""
    if n < 3 or d < 2 or (name == 'jordan' and n < 4):
        raise ValueError('Require d >= 2, n >= 3, and n >= 4 for Jordan')
    core.configure_tt(device)
    a = 3 if name == 'jordan' else 1
    params = dict(n=n, d=d, index=a)
    gate = x_ref = None
    if name == 'poisson':
        # Identical to ch5_three_cases_time.models.Problem('poisson').
        matrices = [n*n*_laplace(n)]*d
        starts = [_gauss(n, .5)]*d
        params.update(diffusion=1., boundary='Neumann', rhs_center=.5)
    elif name == 'convection':
        # -nu Delta + sum_j beta_j D_j^-, with reflecting boundary rows.
        nu, beta = .1, np.linspace(.5, 1., d)
        matrices = [_rates(n, nu*n*n, nu*n*n + v*n) for v in beta]
        starts = [_gauss(n, .35)]*d
        params.update(diffusion=nu, drift=beta.tolist(), boundary='reflecting',
                      upwind='backward', rhs_center=.35)
    elif name == 'birth':
        lam = np.linspace(.5, 1.2, d)
        matrices = [_rates(n, rate, 1.) for rate in lam]
        starts = [np.eye(n)[-1]]*d
        params.update(birth_rates=lam.tolist(), death_rates=[1.]*d,
                      capacity=n-1, rhs='at_least_one_full')
    elif name == 'jordan':
        # A = diag(I + sum_j L_j, J3(0) (x) I) in the first-mode split.
        # The regular diagonal block is SPD. The nilpotent block has index 3.
        m = n-3
        first = np.zeros((n, n))
        first[:m, :m] = np.eye(m) + _laplace(m)
        first[m:, m:] = np.diag(np.ones(2), 1)
        gate = torch.diag(torch.arange(n, device=device).lt(m).double())
        matrices = [first] + [_laplace(n)]*(d-1)
        starts = [np.pad(_gauss(m, .35), (0, 3))] + [_gauss(n, .35)]*(d-1)
        starts = [v/np.linalg.norm(v) for v in starts]
        params.update(first_regular_size=m, nilpotent_size=3, shift=1.,
                      mesh_scaling='unscaled', center=.35, null_rhs_norm=1.)
    else:
        raise ValueError(name)
    local = torch.as_tensor(np.stack(matrices), dtype=torch.float64, device=device)
    start = torch.as_tensor(np.stack(starts), dtype=torch.float64, device=device)
    op = power_mpo(local, 1, gate)
    if name == 'birth':
        ones = torch.ones_like(start)
        b = core.ttn_axpy(_product(ones), _product(ones-start), -1., eps=None)
    elif name == 'jordan':
        x_ref = _product(start)
        # The final outgoing state of core 1 in A*x_ref is followed only
        # by identity factors. Add e_n (x) f2 (x) ... (x) fd on that path.
        b = apply_mpo(op, x_ref)
        b.cores[0][0, -1, 1] += 1.
    else:
        b = _product(start)

    powers = {1: op}

    def power(v, k):
        if k not in powers:
            powers[k] = power_mpo(local, k, gate)
        return apply_mpo(powers[k], v)

    def audit_only(v):
        r = core.ttn_axpy(b, power(v, 1), -1., eps=None)
        return dict(true_transformed_residual=stable_norm(power(r, a))/stable_norm(power(b, a)))

    meta = dict(family=name, shape=(n,)*d, index=a, N=n**d, problem_seed=20261121,
                ranks=[w.shape[-1] for w in op[:-1]], operator_hash=_digest(op),
                rhs_hash=_digest(b.cores), params=params)
    return dict(shape=meta['shape'], index=a, metadata=meta, b=b, operator_cores=op,
                A_operator=Stencil(name, local), action=lambda x: power(x, 1),
                _audit=audit_only, local=local, start=start, gate=gate, x_ref=x_ref,
                power=power)


def _dense(tt):
    t = tt.cores[0]
    for g in tt.cores[1:]:
        t = torch.tensordot(t, g, dims=([-1], [0]))
    return t.reshape(-1)


@torch.inference_mode()
def precheck(p):
    """Verify stencil, fused action, powers and kernel before any timed run."""
    op, b, a = p['A_operator'], p['b'], p['index']
    norm = torch.linalg.vector_norm
    fast = make_matvec(op, b.cores[0])
    checks = {}
    gen = torch.Generator(device='cpu').manual_seed(686)
    probe = core.TTN([torch.randn((1, n, 1), generator=gen, dtype=torch.float64).to(b.device)
                      for n in p['shape']])
    for key, x in [('rhs', b), ('random_product', probe)]:
        z = _dense(x)
        y = op @ z
        checks[key] = float(norm(y-_dense(p['action'](x)))/norm(y))
        checks['fused_'+key] = float(norm(fast(z)-y)/norm(y))
        if a > 1:
            for _ in range(a-1):
                y = op @ y
            checks['power_'+key] = float(norm(y-_dense(p['power'](x, a)))/norm(y))
        del z, y
    if a == 1:
        one = b.cores[0].new_ones(op.shape[0])
        checks['null_action'] = float(norm(op @ one)/norm(one))
    else:
        start = p['start'].clone()
        start[0].zero_()
        start[0, -1] = 1.
        g = _dense(_product(start))
        # Check the manufactured RHS before taking powers. This keeps the
        # amplified FP64 roundoff of b-A*x_ref out of the kernel test.
        checks['manufactured_rhs'] = float(norm(_dense(b) - op @ _dense(p['x_ref']) - g))
        for _ in range(a):
            if abs(float(norm(g))-1.) > 1.e-11:
                raise ArithmeticError('Invalid generalized nullspace component')
            g = op @ g
        checks['null_action'] = float(norm(g))
    if not all(e < 2.e-11 for e in checks.values()):
        raise ArithmeticError(checks)
    return checks
