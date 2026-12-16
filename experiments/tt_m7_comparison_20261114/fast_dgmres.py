"""FP64 restarted full-vector DGMRES for the index-one Neumann comparison.

The caller times neither the JIT warm-up nor the independent final cross-check.
All required residual evaluations are included in the solve timer.
"""
import time
import math
import numpy as np
import torch

from fast_givens import IncrementalQR
from fast_stencil import make_matvec


def _clock(b):
    if b.is_cuda:
        torch.cuda.synchronize(b.device)
    return time.perf_counter()


def warm_stencil(operator, b):
    t = _clock(b)
    apply = make_matvec(operator, b)
    expected = operator @ b
    got = apply(b)
    err = float(torch.linalg.vector_norm(got - expected) /
                torch.linalg.vector_norm(expected))
    if not err <= 5e-14:
        raise ArithmeticError(f'Neumann stencil mismatch on b: {err}')
    del got, expected
    # A broad-spectrum check also exercises boundary entries.
    gen = torch.Generator(device=b.device).manual_seed(154)
    u = torch.randn(b.shape, device=b.device, dtype=b.dtype, generator=gen)
    v = operator @ u
    random_err = float(torch.linalg.vector_norm(apply(u)-v) /
                       torch.linalg.vector_norm(v))
    if not random_err <= 5e-14:
        raise ArithmeticError(f'Neumann stencil mismatch on random vector: {random_err}')
    return dict(stencil_rhs_error=err, stencil_random_error=random_err,
                stencil_setup_seconds=_clock(b)-t)


@torch.inference_mode()
def solve(method, problem, config):
    assert method == 'fast_dgmres' and problem['index'] == 1
    b = problem['b_full']
    assert b.is_contiguous() and b.ndim == 1 and b.dtype == torch.float64
    m = config['m']
    eps = torch.finfo(b.dtype).eps
    tiny = torch.finfo(b.dtype).tiny
    norm = torch.linalg.vector_norm
    trace = []
    checks = extra_checks = steps = directions = projections = second_passes = 0
    repeated_projections = fallbacks = cycles = 0
    extra = 0.
    stage_events = []
    start = _clock(b)
    apply = make_matvec(problem['A_operator'], b)

    def elapsed():
        return _clock(b)-start-extra

    def transformed(candidate):
        return apply(b - apply(candidate))

    x = torch.zeros_like(b)
    ab = apply(b)
    denom = float(norm(ab))
    if not denom > 0:
        raise ValueError("This benchmark requires nonzero Ab")
    target = config['tol']*denom
    trace.append(dict(cycle=0,correction_dim=0,total_arnoldi_steps=0,seconds=elapsed(),
                      record_kind='initial',true_relative_residual=1.,
                      extra_residual_seconds=0.,logging_seconds=0.))
    # Contiguous rows are the transposed basis. Both GEMVs use the same storage.
    basis = b.new_empty((m+2, b.numel()))
    status = 'cycle_limit'
    for c in range(config['max_cycles']):
        g = ab if c == 0 else transformed(x)
        beta = float(norm(g))
        if beta <= target:
            status = 'converged'
            break
        cycles = c+1
        torch.mul(g, 1./beta, out=basis[0])
        del g
        h = np.zeros((m+2, m+1), dtype=np.float64)
        qr = IncrementalQR(beta,m)
        timed_out = False
        for j in range(1,m+2):
            if b.is_cuda:
                e0,e1,e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                e0.record()
            work = apply(basis[j-1])
            if b.is_cuda:
                e1.record()
            block = basis[:j]
            raw_norm = norm(work)
            coefs = torch.mv(block,work)
            work.addmv_(block.T,coefs,alpha=-1.)
            projections += j
            post = norm(work)
            # One small transfer for all entries of this column and both norms.
            col = torch.cat((coefs,raw_norm.view(1),post.view(1))).cpu().numpy()
            h[:j,j-1] = col[:j]
            gamma, hn = col[-2:]
            if hn <= math.sqrt(.5)*gamma:
                correction = torch.mv(block,work)
                work.addmv_(block.T,correction,alpha=-1.)
                fix = torch.cat((correction,norm(work).view(1))).cpu().numpy()
                h[:j,j-1] += fix[:j]
                hn = fix[-1]
                second_passes += 1
                repeated_projections += j
            if b.is_cuda:
                e2.record()
                stage_events.append((e0,e1,e2))
            h[j,j-1] = hn
            steps += 1
            if not math.isfinite(hn):
                raise ArithmeticError("Nonfinite Arnoldi norm")
            broken = hn <= 100*eps*max(gamma,tiny)
            if broken:
                k = min(j,m)
                model = (h[:j,:j] @ h[:j,:j])[:,:k]
                rhs = np.zeros(j)
                rhs[0] = beta
                y = np.linalg.lstsq(model,rhs,rcond=None)[0]
                residual_est = np.linalg.norm(rhs-model@y)
                fallbacks += 1
            else:
                torch.mul(work,1./float(hn),out=basis[j])
                if j == 1:
                    continue
                k = j-1
                residual_est = qr.append(h,k)
            timed_out = elapsed() >= config['time_limit_seconds']
            check = broken or residual_est <= target or k == m or timed_out
            if not check and k % 10 != 0:
                continue
            checkpoint = elapsed()
            start_check = _clock(b)
            if not broken:
                y = qr.solve()
            y_gpu = torch.as_tensor(y,device=b.device,dtype=b.dtype)
            candidate = torch.addmv(x,basis[:k].T,y_gpu)
            actual = float(norm(transformed(candidate)))
            if not math.isfinite(actual):
                raise ArithmeticError("Nonfinite residual")
            if check:
                checks += 1
                x = candidate
                directions += k
                checkpoint = elapsed()
            else:
                del candidate
                extra_checks += 1
                extra += _clock(b)-start_check
            trace.append(dict(cycle=cycles,correction_dim=k,total_arnoldi_steps=steps,
                seconds=checkpoint,record_kind='solver_check' if check else 'diagnostic',
                true_relative_residual=actual/denom, model_relative_residual=float(residual_est/denom),
                extra_residual_seconds=extra, logging_seconds=0.))
            if check:
                if actual <= target:
                    status = 'converged'
                break
        fallbacks += qr.fallbacks
        if status == 'converged':
            break
        if timed_out:
            status = 'time_limit'
            break
        if not bool(torch.isfinite(x).all()):
            raise ArithmeticError("Nonfinite iterate")
    final = float(norm(transformed(x)))/denom
    seconds = elapsed()
    matvec_time = .001*sum(u.elapsed_time(v) for u,v,_ in stage_events)
    orth_time = .001*sum(v.elapsed_time(w) for _,v,w in stage_events)
    perf = dict(orthogonalization='batched CGS with selective second pass',
        second_passes=second_passes, first_pass_projections=projections,
        repeated_projections=repeated_projections, svd_fallbacks=fallbacks,
        solver_checks=checks, matvec='fused Triton' if b.is_cuda and b.numel()==12**7 else 'reference',
        ls='incremental Givens QR',restart=m,
        arnoldi_matvec_seconds=matvec_time,projection_and_norm_seconds=orth_time)
    metrics = dict(max_tt_rank=0,peak_basis_bytes=basis.numel()*b.element_size(),
        projection_count=projections+repeated_projections, arnoldi_round_calls=0,
        extra_residual_count=extra_checks, diagnostic_seconds=extra,
        extra_residual_seconds=extra, logging_seconds=0., total_seconds=seconds+extra,
        total_correction_directions=directions,optimized=perf)
    return dict(solution=x,metrics=metrics,true_relative_residual=final,converged=status=='converged',
                true_residual_history=trace,status=status,iterations=steps,cycles=cycles,
                seconds=seconds)
