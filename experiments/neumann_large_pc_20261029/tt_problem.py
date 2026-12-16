"""Matrix-free Neumann operators, fused TTStack images and TT-only metrics."""
from __future__ import annotations
import math
import time
from pathlib import Path
from experiments.five_case_comparison_20261023.backend import core, torch, np, canonicalize, sum_tt, make_rounder
from scipy.fft import idct
import psutil
from experiments.neumann_expsum_20261025.preconditioner import NeumannExponentialSum


def storage(x):
    return sum(g.numel()*g.element_size() for g in x.cores)


class MemoryBudgetExceeded(MemoryError):
    """A preventive allocation refusal, distinct from an operating-system OOM."""
    def __init__(self, evidence):
        self.evidence = dict(evidence)
        amount = evidence.get('requested_additional_bytes', evidence.get('estimated_additional_bytes', 0))
        limit = evidence.get('allocation_budget_bytes', evidence.get('limit_bytes', 0))
        limiter = evidence.get('limiting_budget', evidence.get('reason', 'configured_budget'))
        kind = 'stored basis' if limiter == 'stored_basis_budget' else 'estimated additional workspace'
        super().__init__(f"{evidence['phase']}: {kind} "
            f"{amount/1024**2:.1f} MiB exceeds {limit/1024**2:.1f} MiB; "
            f"RSS={evidence.get('rss_bytes', 0)/1024**2:.1f} MiB, "
            f"limiter={limiter}; preventive guard, not an observed OOM")


def _cgroup_limits(proc_file=Path('/proc/self/cgroup'), mount=Path('/sys/fs/cgroup')):
    """Read this process's cgroup-v2 ancestors; a parent may have the tight limit."""
    try:
        entry = next(line.split(':', 2)[2] for line in proc_file.read_text().splitlines()
                     if line.startswith('0::'))
        mount = mount.resolve()
        directory = (mount / entry.lstrip('/')).resolve()
        if directory != mount and mount not in directory.parents:
            return []
        limits = []
        while True:
            try:
                text = (directory / 'memory.max').read_text().strip()
                if text != 'max':
                    maximum = int(text)
                    current = int((directory / 'memory.current').read_text().strip())
                    limits.append(dict(path=str(directory), limit_bytes=maximum,
                                       current_bytes=current, headroom_bytes=max(0, maximum-current)))
            except (OSError, ValueError):
                pass
            if directory == mount:
                break
            directory = directory.parent
        return limits
    except (OSError, StopIteration, ValueError):
        return []


def memory_snapshot():
    vm = psutil.virtual_memory()
    return dict(rss_bytes=int(psutil.Process().memory_info().rss),
                host_available_bytes=int(vm.available), host_total_bytes=int(vm.total),
                cgroup_limits=_cgroup_limits())


def guard(config, phase, amount):
    """Check *new* peak allocations, excluding inputs already resident in RSS.

    Workspace estimates include conservative library buffers, not a certified
    bound on a particular BLAS/LAPACK allocator. Keep the old 65% host reserve,
    respect the configured workspace ceiling, and also check cgroup headroom.
    """
    amount = int(amount)
    if amount < 0:
        raise ValueError('Additional workspace must be nonnegative')
    snapshot = memory_snapshot()
    budgets = dict(configured_workspace=int(config.get('workspace_mib', 4096))*1024**2,
                   host_headroom=int(.65*snapshot['host_available_bytes']))
    for index, group in enumerate(snapshot['cgroup_limits']):
        reserve = max(64*1024**2, int(.05*group['limit_bytes']))
        budgets['cgroup_headroom_'+str(index)] = max(0, group['headroom_bytes']-reserve)
    limiter = min(budgets, key=budgets.get)
    evidence = dict(phase=phase, requested_additional_bytes=amount,
                    allocation_budget_bytes=budgets[limiter], limiting_budget=limiter,
                    budgets=budgets, estimate_kind='shape_based_protective_estimate_not_certificate',
                    **snapshot)
    stats = config.setdefault('_memory_stats', {})
    stats['checks'] = stats.get('checks', 0)+1
    stats['peak_requested_additional_bytes'] = max(amount, stats.get('peak_requested_additional_bytes', 0))
    stats['peak_observed_rss_bytes'] = max(snapshot['rss_bytes'], stats.get('peak_observed_rss_bytes', 0))
    stats['last_check'] = evidence
    if amount > budgets[limiter]:
        stats['refusals'] = stats.get('refusals', 0)+1
        records = stats.setdefault('recent_refusals', [])
        records.append(evidence)
        del records[:-16]
        raise MemoryBudgetExceeded(evidence)
    return evidence


def core_shapes(x_or_shapes):
    shapes = tuple(tuple(int(v) for v in g.shape) for g in x_or_shapes.cores) if hasattr(x_or_shapes, 'cores') else tuple(tuple(int(v) for v in g) for g in x_or_shapes)
    if not shapes or any(len(s) != 3 or min(s) < 1 for s in shapes):
        raise ValueError('Expected nonempty positive TT core shapes')
    if shapes[0][0] != 1 or shapes[-1][2] != 1 or any(a[2] != b[0] for a, b in zip(shapes, shapes[1:])):
        raise ValueError('Invalid TT boundary or adjacent ranks')
    return shapes


def _shape_bytes(shapes):
    return 8*sum(math.prod(s) for s in shapes)


def formal_sum_shapes(vectors, weights=None):
    """Shapes of ttn_linear_combination, including its always-present first term."""
    vectors = list(vectors)
    weights = [1.]*len(vectors) if weights is None else list(weights)
    if not vectors or len(vectors) != len(weights):
        raise ValueError('Matching nonempty summands and weights required')
    shapes = core_shapes(vectors[0])
    for vector, weight in zip(vectors[1:], weights[1:]):
        other = core_shapes(vector)
        if len(other) != len(shapes) or any(a[1] != b[1] for a, b in zip(shapes, other)):
            raise ValueError('TT sum physical shapes must match')
        if float(weight) == 0.:
            continue
        shapes = tuple((1 if i == 0 else a[0]+b[0], a[1],
                        1 if i == len(shapes)-1 else a[2]+b[2])
                       for i, (a, b) in enumerate(zip(shapes, other)))
    return shapes


def _qr_owned_peak(shapes, two_sided=False):
    """Peak owned buffers during reduced QR sweeps; input clone counted once."""
    shapes = list(core_shapes(shapes))
    peak = _shape_bytes(shapes)
    previous_r = 0
    for i in range(len(shapes)-1):
        left, n, right = shapes[i]
        m, k = left*n, min(left*n, right)
        a, q, r = 8*m*right, 8*m*k, 8*k*right
        # Two matrix-size library buffers plus small triangular work arrays.
        library = 2*a+16*k*k
        peak = max(peak, _shape_bytes(shapes)+previous_r+q+r+library)
        old_next = 8*math.prod(shapes[i+1])
        new_next = 8*k*shapes[i+1][1]*shapes[i+1][2]
        shapes[i] = (left, n, k)
        # matrix still aliases the replaced core; allow one contraction copy.
        peak = max(peak, _shape_bytes(shapes)+a+r+new_next+old_next)
        shapes[i+1] = (k, shapes[i+1][1], shapes[i+1][2])
        previous_r = r
    peak = max(peak, _shape_bytes(shapes)+16*math.prod(shapes[-1]))
    if two_sided:
        retained = 0
        for i in range(len(shapes)-1, 0, -1):
            left, n, right = shapes[i]
            m, k = n*right, min(n*right, left)
            a, q, r = 8*m*left, 8*m*k, 8*k*left
            peak = max(peak, _shape_bytes(shapes)+retained+q+r+2*a+16*k*k)
            old_prev = 8*math.prod(shapes[i-1])
            new_prev = 8*shapes[i-1][0]*shapes[i-1][1]*k
            shapes[i] = (k, n, right)
            peak = max(peak, _shape_bytes(shapes)+a+q+r+new_prev+old_prev)
            shapes[i-1] = (shapes[i-1][0], shapes[i-1][1], k)
            retained = q+r
    return peak, shapes


def qr_workspace_bytes(x_or_shapes, *, two_sided=False):
    """New workspace for canonicalize/norm (their private cloned cores included)."""
    return int(_qr_owned_peak(core_shapes(x_or_shapes), two_sided)[0])


def _round_owned_peak(shapes, rank_cap=None):
    peak, shapes = _qr_owned_peak(shapes)
    for i in range(len(shapes)-1, 0, -1):
        left, n, right = shapes[i]
        k = min(left, n*right)
        keep = k if rank_cap is None else min(k, int(rank_cap))
        if keep < 1:
            raise ValueError('rank_cap must be positive')
        a, u, v, singular = 8*left*n*right, 8*left*k, 8*k*n*right, 8*k
        # Reduced SVD outputs plus input/factor buffers and divide-and-conquer
        # work arrays. Exact vendor allocation may differ; this is a guard.
        library = 2*a+8*(8*k*k+8*k)
        peak = max(peak, _shape_bytes(shapes)+u+v+singular+library)
        new_core = 8*keep*n*right
        transfer = 8*left*keep
        old_prev = 8*math.prod(shapes[i-1])
        new_prev = 8*shapes[i-1][0]*shapes[i-1][1]*keep
        peak = max(peak, _shape_bytes(shapes)+u+v+singular+new_core,
                   _shape_bytes(shapes)-a+new_core+u+v+singular+transfer+old_prev+new_prev)
        shapes[i] = (keep, n, right)
        shapes[i-1] = (shapes[i-1][0], shapes[i-1][1], keep)
    return int(peak)


def round_workspace_bytes(x_or_shapes, *, owned=False, rank_cap=None):
    """New peak workspace; owned=True consumes an already-resident private TT."""
    shapes = core_shapes(x_or_shapes)
    peak = _round_owned_peak(shapes, rank_cap)
    return max(0, peak-(_shape_bytes(shapes) if owned else 0))


def _sum_assembly_peak(vectors, weights):
    shapes = core_shapes(vectors[0])
    peak = _shape_bytes(shapes)+8*math.prod(shapes[0])
    for vector, weight in zip(vectors[1:], weights[1:]):
        if float(weight) == 0.:
            continue
        other = core_shapes(vector)
        combined = formal_sum_shapes([shapes, other])
        # Scaled operand copies coexist with the newly allocated block sum.
        peak = max(peak, _shape_bytes(shapes)+_shape_bytes(other)+
                   max(_shape_bytes(combined), 8*math.prod(other[0])))
        shapes = combined
    return peak, shapes


def sum_round_workspace_bytes(vectors, weights=None, *, rank_cap=None):
    """Additional peak for block assembly then owned QR/SVD (no second clone)."""
    vectors = list(vectors)
    weights = [1.]*len(vectors) if weights is None else list(weights)
    formal_sum_shapes(vectors, weights)  # validate also zero-weight operands
    assembly, shapes = _sum_assembly_peak(vectors, weights)
    return int(max(assembly, _round_owned_peak(shapes, rank_cap)))


def _sum_qr_workspace_bytes(vectors, weights):
    assembly, shapes = _sum_assembly_peak(vectors, weights)
    # canonicalize currently clones a formal sum, unlike the owned rounder.
    return int(max(assembly, _shape_bytes(shapes)+qr_workspace_bytes(shapes, two_sided=True)))


def local_laplacian(g, scale):
    difference = (g[:, :-1, :]-g[:, 1:, :])*scale
    out = torch.zeros_like(g)
    out[:, :-1, :] += difference
    out[:, 1:, :] -= difference
    return out


def channels(d, exponent=1, cached=False):
    """Exact MPO channel plans; no physical matrices are allocated."""
    if exponent not in (1, 2):
        raise ValueError('This Neumann experiment has index one; only A and A^2 are needed')
    plans = []
    for mu in range(d):
        if cached or exponent == 1:
            p = exponent
            left = [0] if mu == 0 else list(range(p+1))
            right = [p] if mu == d-1 else list(range(p+1))
            entries = [(i, j, b-a, (math.factorial(p) if mu == 0 else 1)/math.factorial(b-a))
                       for i, a in enumerate(left) for j, b in enumerate(right) if b >= a]
            plans.append((len(left), len(right), entries))
        else:
            # Local tensor product of two A layers, keeping four bond states.
            base = channels(d, 1, False)[mu]
            hl, hr, entries = base
            plans.append((hl*hl, hr*hr,
                [(a*hl+c, b*hr+e, q+r, f*h)
                 for a,b,q,f in entries for c,e,r,h in entries]))
    return tuple(plans)


def action(x, scale, config, exponent=1, cached=False):
    plan = channels(x.d, exponent, cached)
    needed = sum(hl*g.shape[0]*g.shape[1]*hr*g.shape[2]*8 for g,(hl,hr,_) in zip(x.cores,plan))
    # Inputs already contribute to RSS/available. Allocate the output cores
    # plus local difference/heat-power buffers, not three full output copies.
    largest_core = max(g.numel()*g.element_size() for g in x.cores)
    guard(config, 'exact Neumann TT image', needed+(exponent+2)*largest_core)
    result = []
    for g, (hl, hr, entries) in zip(x.cores, plan):
        powers = [g]
        for _ in range(exponent):
            powers.append(local_laplacian(powers[-1], scale))
        out = g.new_zeros((hl, g.shape[0], g.shape[1], hr, g.shape[2]))
        for a,b,q,factor in entries:
            out[a,:,:,b,:] += factor*powers[q]
        result.append(out.reshape(hl*g.shape[0], g.shape[1], hr*g.shape[2]))
    return core.TTN(result)


def fused_image(sketch, x, scale, plan, config):
    """Contract S A^p x directly using banded physical kernels and TTStack blocks."""
    blocks = sketch.blocks
    environment = torch.ones(blocks, 1, 1, 1, dtype=torch.float64)
    for mu in range(x.d-1, -1, -1):
        g, c = x.cores[mu], sketch.cores[mu]
        hl, hr, entries = plan[mu]
        left, n, right = g.shape
        cl, cr = c.shape[1], c.shape[3]
        max_power = max(e[2] for e in entries)
        per_block = 8*(3*left*n*cr+2*cl*left+cr*right)
        batch = max(1, min(blocks, int(config.get('sketch_workspace_mib',64))*1024**2//max(1,per_block)))
        core_bytes = g.numel()*g.element_size()
        result_bytes = blocks*cl*hl*left*8
        # The old environment, sketch cores and x are already resident.
        # Check before creating even the first local derivative core.
        guard(config, 'fused sketch workspace', max(
            (max_power+2)*core_bytes,
            max_power*core_bytes+result_bytes+batch*per_block))
        powers = [g]
        for _ in range(max_power):
            powers.append(local_laplacian(powers[-1], scale))
        result = torch.zeros(blocks, cl, hl, left, dtype=torch.float64)
        for begin in range(0,blocks,batch):
            end = min(blocks,begin+batch)
            count = end-begin
            random = c[begin:end].reshape(count,cl,n*cr)
            for a,b,q,factor in entries:
                env = environment[begin:end,:,b,:].reshape(count*cr,right)
                partial = powers[q].reshape(left*n,right)@env.T
                partial = partial.reshape(left,n,count,cr).permute(2,1,3,0).reshape(count,n*cr,left)
                result[begin:end,:,a,:] += factor*torch.bmm(random,partial)
                del partial, env
        environment = result
        del powers, random
    return environment.reshape(sketch.rows)*sketch.scale


def build(n, d=6, seed=2026, reference_terms=3, null_component=.1, diffusion=1., config=None):
    config = dict(config or {})
    if isinstance(n,bool) or isinstance(d,bool) or int(n)!=n or int(d)!=d or n<3 or d<2:
        raise ValueError('Require integer n>=3 and d>=2')
    n,d=int(n),int(d)
    rng=np.random.default_rng(seed)
    terms, weights=[],[]
    for j in range(reference_terms):
        factors=[]
        for mu in range(d):
            coefficients=rng.normal(size=n)/np.sqrt(1.+np.arange(n))
            if mu==j%d: coefficients[0]=0.
            factor=idct(coefficients,type=2,norm='ortho',workers=1)
            if mu==j%d: factor-=factor.mean()
            factor/=np.linalg.norm(factor)
            factors.append(torch.from_numpy(factor.copy()).reshape(1,n,1))
        terms.append(core.TTN(factors)); weights.append(float(rng.normal()))
    reference=canonicalize(sum_tt(terms,weights))
    reference=reference.scaled(1/float(core.ttn_norm(reference)))
    q=core.TTN([torch.full((1,n,1),1/math.sqrt(n),dtype=torch.float64) for _ in range(d)])
    scale=diffusion/(4*d)
    b=canonicalize(sum_tt([action(reference,scale,config),q],[1.,null_component]))
    metadata=dict(family='neumann',symmetric=True,n=n,d=d,N=n**d,index=1,
        parameters=dict(diffusion=diffusion,seed=seed,reference_terms=reference_terms,null_component=null_component),
        operator_spectral_norm=diffusion*math.cos(math.pi/(2*n))**2,
        smallest_positive_eigenvalue=diffusion/d*math.sin(math.pi/(2*n))**2,
        dense_global_objects=False, dense_local_operator_matrices=False,
        rhs='A*x_star+0.1*q; broad-frequency normalized zero-mean product sum',
        physical_basis='Original physical coordinates; DCT used only for construction and preconditioning')
    return dict(shape=(n,)*d,b=b,q=q,scale=scale,index=1,metadata=metadata)


class Evaluator:
    """Original-system actual error via untruncated TT QR; no reference solution."""
    def __init__(self, problem, config):
        self.problem,self.config=problem,config
        self.b=problem['b']; self.scale=problem['scale']; self.q=problem['q']
        self.norm_A=problem['metadata']['operator_spectral_norm']
        self.norm_Ab=self._norm(action(self.b,self.scale,config))

    def _canonicalize(self,x):
        guard(self.config,'TT residual canonicalization',qr_workspace_bytes(x,two_sided=True))
        return canonicalize(x)

    def _norm(self,x):
        guard(self.config,'TT residual norm',qr_workspace_bytes(x))
        return float(core.ttn_norm(x))

    def residual(self,x):
        ax=self._canonicalize(action(x,self.scale,self.config))
        guard(self.config,'TT residual sum',_sum_qr_workspace_bytes([self.b,ax],[1.,-1.]))
        return self._canonicalize(sum_tt([self.b,ax],[1.,-1.]))

    def transformed_residual(self,x):
        return self._canonicalize(action(self.residual(x),self.scale,self.config))

    def __call__(self,x):
        r=self.transformed_residual(x)
        nr,nx=self._norm(r),self._norm(x)
        leak=abs(float(core.ttn_inner(self.q,x)))
        return dict(backward_error=nr/(self.norm_A**2*nx+self.norm_Ab),
            transformed_relative_residual=nr/self.norm_Ab, transformed_residual_norm=nr,
            solution_norm=nx,generalized_nullspace_component=leak,
            relative_generalized_nullspace_component=leak/max(nx,np.finfo(float).tiny),
            diagnostic_vectors_expanded=False,global_matrix_formed=False)


class CappedExponentialSum(NeumannExponentialSum):
    def __init__(self,problem,config):
        self.config=config
        self.cap_rounder=make_rounder('deterministic',0,dict(max_tt_rank=config['rank_cap']))
        super().__init__(problem,q=int(config.get('exponential_q',8)),summation='deterministic',
            round_tolerance=float(config.get('preconditioner_eps',1e-12)),
            guard=lambda phase,amount: guard(config,phase,amount))

    def _round(self,x,tolerance):
        self._check('preconditioner round',round_workspace_bytes(x,rank_cap=self.config['rank_cap']))
        begun=time.perf_counter()
        y=self.cap_rounder.round(core.TTN(x.cores),tolerance)
        self.round_seconds+=time.perf_counter()-begun; self.round_calls+=1
        return y

    def __call__(self,x,tol=None):
        result=core.TTN(super().__call__(x,tol).cores)
        # Explicit final cap after zero-mode projection, which can add a bond.
        begun=time.perf_counter()
        if max(result.ranks)>self.config['rank_cap']:
            result=self._round(result,self.round_tolerance if tol is None else tol)
        extra=time.perf_counter()-begun
        self.apply_seconds+=extra
        self.last['seconds']+=extra
        self.last['output_rank']=max(result.ranks)
        self.peak_output_rank=max(self.peak_output_rank,max(result.ranks))
        return result

    def statistics(self):
        info=super().statistics()
        info.update(compression='Ordered deterministic TT-round with explicit reported rank cap',
                    rank_cap=self.config['rank_cap'],rounding_stats=dict(self.cap_rounder.stats))
        return info
