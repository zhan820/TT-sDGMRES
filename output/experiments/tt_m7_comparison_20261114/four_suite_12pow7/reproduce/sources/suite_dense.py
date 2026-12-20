"""Full-vector DGMRES, with an optional 40-direction restart, in FP64."""
import math
import time
import numpy as np
import scipy.linalg as la
import torch
from suite_models import make_matvec, _dense


def dense(p, cfg):
    # Each stored row is one full Arnoldi vector. Last blocks can spill to
    # host RAM. Transfers for the iterative solver stay inside the timer.
    b = _dense(p['b']).contiguous()
    a = p['index']
    norm = torch.linalg.vector_norm
    limit = cfg['maxit']
    m = cfg['restart'] or limit
    nbytes = b.element_size()*b.numel()
    def now():
        if b.is_cuda:
            torch.cuda.synchronize()
        return time.perf_counter()
    if b.is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        gpu_cap = max(0,int((torch.cuda.mem_get_info()[0]-6*2**30)//nbytes))
    else:
        gpu_cap = limit + a + 1
    def enough(n):
        if not b.is_cuda:
            return True
        import psutil
        return psutil.virtual_memory().available > n*nbytes + 4*2**30
    t0 = now()
    action = make_matvec(p['A_operator'], b)
    def transform(v):
        for _ in range(a):
            v = action(v)
        return v
    x = torch.zeros_like(b)
    g = transform(b)
    denom = float(norm(g))
    tau = cfg['tol']*denom
    trace = [dict(step=0,seconds=0.,residual=1.,sketch_residual=1.,kind='initial',basis_bytes=0)]
    blocks = []
    def add(v, i):
        nonlocal allocated
        if i == allocated:
            size = min(12, width+a+1-i)
            gpu = i<gpu_cap
            if gpu:
                size = min(size, gpu_cap-i)
            elif not enough(size):
                return False
            block = torch.empty((size,v.numel()),device=b.device if gpu else 'cpu',dtype=b.dtype)
            blocks.append((i,block))
            allocated+=size
        blocks[-1][1][i-blocks[-1][0]].copy_(v)
        return True
    def basis(k):
        for start,blk in blocks:
            if start>=k:
                break
            yield start,blk[:k-start].to(b.device)
    def orthogonalize(w,j):
        h = b.new_empty(j)
        for i,V in basis(j):
            h[i:i+len(V)] = torch.mv(V,w)
            del V
        for i,V in basis(j):
            w.addmv_(V.T,h[i:i+len(V)],alpha=-1.)
            del V
        return h
    steps=cycles=products=peak=storage=0
    status='iteration_limit'
    extra=0.
    def elapsed():
        return now()-t0-extra
    while steps < limit:
        cycles+=1
        width=min(m,limit-steps)
        allocated=0
        blocks.clear()
        beta = float(norm(g))
        if beta<=tau:
            status='converged'
            break
        v = g/beta
        H = np.zeros((width+a+1,width+a))
        for j in range(1,width+a+1):
            if not add(v,j-1):
                status='memory_limit'
                break
            peak=max(peak,j)
            storage=max(storage,allocated)
            w = action(v)
            products+=1
            gamma = norm(w)
            h = orthogonalize(w,j)
            hn = norm(w)
            if hn <= math.sqrt(.5)*gamma:
                h.add_(orthogonalize(w,j))
                hn = norm(w)
            H[:j,j-1] = h.cpu().numpy()
            H[j,j-1] = float(hn)
            if not math.isfinite(H[j,j-1]):
                raise FloatingPointError('Nonfinite Arnoldi norm')
            broken = H[j,j-1]<=100*np.finfo(float).eps*float(gamma)
            if broken:
                k=min(j,width)
                model=np.linalg.matrix_power(H[:j,:j],a+1)[:,:k]
            else:
                v=w/hn
                if j<=a:
                    continue
                k=j-a
                model=H[:k+1,:k]
                for z in range(k+1,j+1):
                    model=H[:z+1,:z]@model
            rhs=np.zeros(model.shape[0])
            rhs[0]=beta
            y=la.lstsq(model,rhs,check_finite=False,lapack_driver='gelsd')[0]
            small=float(la.norm(rhs-model@y))
            timeout = elapsed()>=cfg['seconds']
            if k<width and (steps+k)%cfg['period'] and small>tau and not broken and not timeout:
                continue
            y=torch.as_tensor(y,dtype=b.dtype,device=b.device)
            z=x.clone()
            for i,V in basis(k):
                z.addmv_(V.T,y[i:i+len(V)])
                del V
            r=transform(b-action(z))
            res=float(norm(r))/denom
            trace.append(dict(step=steps+k,seconds=elapsed(),residual=res,
                              sketch_residual=small/denom,kind='solver_check',
                              cycle=cycles,basis_bytes=j*nbytes))
            if res<=cfg['tol'] or broken or k==width or elapsed()>=cfg['seconds']:
                x=z
                g=r
                steps+=k
                if res<=cfg['tol']:
                    status='converged'
                elif broken:
                    status='basis_breakdown'
                elif elapsed()>=cfg['seconds']:
                    status='time_limit'
                break
            checked_y=y
            del r,z
        if status!='iteration_limit':
            if status=='memory_limit':
                # Preserve the last verified iterate when the host is full.
                if trace[-1]['step']>steps:
                    y=torch.as_tensor(checked_y,dtype=b.dtype,device=b.device)
                    for i,V in basis(len(y)):
                        x.addmv_(V.T,y[i:i+len(V)])
                    steps=trace[-1]['step']
            break
    online=elapsed()
    trace[-1]['seconds']=online
    return dict(status=status,steps=steps,online=online,extra=extra,wall=online+extra,
                residual=trace[-1]['residual'],trace=trace,cycles=cycles,arnoldi_steps=products,
                peak_basis_bytes=peak*nbytes,allocated_basis_bytes=storage*nbytes,
                host_basis_bytes=max(0,peak-gpu_cap)*nbytes,
                peak_rank=None,basis_ranks=[],n_checks=len(trace)-1,
                sketch_residual=trace[-1]['sketch_residual'],_solution=x)
