"""Nearest additive Kronecker-sum projection, using MPO cores only.

Real CPU float64 operators with a fixed tensorization; no symmetry assumption.
Normalized Frobenius norms avoid overflow from the enormous global dimension.
Residual norms are computed from an explicit *TT block difference*, never by
subtracting two nearly equal squared norms. No SVD/truncation is used.
"""
from __future__ import annotations
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'experiments/sketch_comparison_20261018'))
import problem_solver as common  # Windows runtime setup before NumPy/PyTorch.
torch, core = common.torch, common.core


def checked_cores(cores):
    values = tuple(getattr(cores, 'cores', cores))
    if not values:
        raise ValueError('An MPO must have at least one core')
    previous = 1
    for g in values:
        if not isinstance(g, torch.Tensor) or g.ndim != 4:
            raise ValueError('MPO cores must have shape (left, output, input, right)')
        if g.dtype != torch.float64 or g.device.type != 'cpu':
            raise ValueError('Require CPU float64 cores')
        if g.shape[0] != previous or g.shape[1] != g.shape[2] or min(g.shape) < 1:
            raise ValueError('Invalid connected square-mode MPO cores')
        if not bool(torch.isfinite(g).all()):
            raise ValueError('MPO cores must be finite')
        previous = g.shape[3]
    if previous != 1:
        raise ValueError('MPO boundary ranks must be one')
    return values


def kron_sum_mpo(local_matrices, scalar=0.0):
    matrices = [m.clone() for m in local_matrices]
    if not matrices:
        raise ValueError('Need local matrices')
    for m in matrices:
        if m.ndim != 2 or m.shape[0] != m.shape[1]:
            raise ValueError('Local matrices must be square')
    matrices[0] += float(scalar)*torch.eye(matrices[0].shape[0], dtype=torch.float64)
    if len(matrices) == 1:
        return (matrices[0][None, :, :, None].clone(),)
    result = []
    for mu,m in enumerate(matrices):
        eye = torch.eye(m.shape[0], dtype=torch.float64)
        if mu == 0:
            g = torch.stack((m,eye), dim=-1)[None]
        elif mu == len(matrices)-1:
            g = torch.stack((eye,m), dim=0)[...,None]
        else:
            g = torch.zeros((2,m.shape[0],m.shape[0],2), dtype=torch.float64)
            g[0,:,:,0], g[1,:,:,0], g[1,:,:,1] = eye,m,eye
        result.append(g)
    return tuple(result)


def scaled_mpo(cores, alpha):
    result = [g.clone() for g in cores]
    result[0] *= float(alpha)
    return tuple(result)


def add_mpo(cores_a, cores_b, alpha=1.0):
    a,b = checked_cores(cores_a),checked_cores(cores_b)
    if len(a) != len(b) or any(x.shape[1:3] != y.shape[1:3] for x,y in zip(a,b)):
        raise ValueError('MPO sums require identical physical shapes')
    if len(a) == 1:
        return (a[0]+float(alpha)*b[0],)
    result = [torch.cat((a[0],float(alpha)*b[0]),dim=3)]
    for x,y in zip(a[1:-1],b[1:-1]):
        g = torch.zeros((x.shape[0]+y.shape[0],x.shape[1],x.shape[2],x.shape[3]+y.shape[3]),dtype=torch.float64)
        g[:x.shape[0],:,:,:x.shape[3]] = x
        g[x.shape[0]:,:,:,x.shape[3]:] = y
        result.append(g)
    result.append(torch.cat((a[-1],b[-1]),dim=0))
    return tuple(result)


def flatten_mpo(cores):
    return core.TTN([g.reshape(g.shape[0],g.shape[1]*g.shape[2],g.shape[3])
                     /math.sqrt(g.shape[1]) for g in checked_cores(cores)])


def mpo_norm_normalized(cores):
    return float(core.ttn_norm(flatten_mpo(cores)))


def project_kronecker_sum(cores):
    started = time.perf_counter()
    values = checked_cores(cores)
    shape = [g.shape[1] for g in values]
    # Trace out one physical pair at a time. Normalization by n_mu makes
    # alpha = trace(A)/N and every environment independent of the size N.
    traces = [g.diagonal(dim1=1,dim2=2).sum(dim=-1)/g.shape[1] for g in values]
    left = [torch.ones(1,dtype=torch.float64)]
    for t in traces:
        left.append(left[-1] @ t)
    right = [None]*(len(values)+1)
    right[-1] = torch.ones(1,dtype=torch.float64)
    for mu in reversed(range(len(values))):
        right[mu] = traces[mu] @ right[mu+1]
    scalar = float(left[-1][0])
    partials,local = [],[]
    for mu,g in enumerate(values):
        work = torch.einsum('a,aijb->ijb',left[mu],g)
        p = torch.einsum('ijb,b->ij',work,right[mu+1])
        partials.append(p)
        local.append(p-scalar*torch.eye(shape[mu],dtype=torch.float64))
    projected = kron_sum_mpo(local,scalar)
    residual = add_mpo(values,projected,alpha=-1.0)
    projection_seconds = time.perf_counter()-started
    diagnostics_started = time.perf_counter()
    input_norm = mpo_norm_normalized(values)
    residual_norm = mpo_norm_normalized(residual)
    relative = residual_norm/input_norm if input_norm > 0 else (0.0 if residual_norm==0 else math.inf)
    return dict(scalar=scalar,local_traceless=local,partials=partials,
                mpo=projected,residual_mpo=residual,relative_error=relative,
                input_norm_normalized=input_norm,residual_norm_normalized=residual_norm,
                projection_seconds=projection_seconds,
                diagnostic_seconds=time.perf_counter()-diagnostics_started,
                metadata=dict(global_dense_operator=False,svd_truncation=False,
                              residual_norm_policy='direct TT block difference + QR norm',
                              norm_scaling='Frobenius/sqrt(N)',shape=shape))
