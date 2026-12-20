"""Genuine high-bond MPO, PSD with exactly one constant null mode."""
from pathlib import Path
import sys,math
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/sketch_comparison_20261018'))
import problem_solver as common
core=common.core


def tt_to_dense(x):
    """Explicit short vector for independent validation only; never an NxN matrix."""
    z=x.cores[0][0]
    for g in x.cores[1:]:
        z=torch.tensordot(z,g,dims=([-1],[0]))
    return z.detach().numpy().reshape(-1)


def rank_one(factors):
    return core.TTN([torch.as_tensor(v,dtype=torch.float64).reshape(1,-1,1) for v in factors])


def apply_mpo(hs,x):
    result=[]
    for h,g in zip(hs,x.cores):
        y=torch.einsum('aijb,cjd->acibd',h,g)
        result.append(y.reshape(h.shape[0]*g.shape[0],h.shape[1],h.shape[3]*g.shape[2]))
    return core.TTN(result)


def sum_product_mpo(components,weights):
    count,d=len(components),len(components[0])
    n=components[0][0].shape[0]
    result=[]
    for j in range(d):
        if j==0:
            h=np.stack([w*term[j] for w,term in zip(weights,components)],axis=-1)[None]
        elif j==d-1:
            h=np.stack([term[j] for term in components],axis=0)[...,None]
        else:
            h=np.zeros((count,n,n,count))
            for k,term in enumerate(components):h[k,:,:,k]=term[j]
        result.append(torch.as_tensor(h,dtype=torch.float64))
    return tuple(result)


def operator_rank_audit(components,weights):
    """Interface singular values via small QR factors of Khatri-Rao columns."""
    count,d=len(components),len(components[0])
    factors=[np.column_stack([term[j].reshape(-1) for term in components]) for j in range(d)]
    left=[np.ones((1,count))]
    for f in factors:
        expanded=(left[-1][:,None,:]*f[None,:,:]).reshape(-1,count)
        left.append(np.linalg.qr(expanded,mode='reduced')[1])
    right=[None]*(d+1);right[d]=np.ones((1,count))
    for j in range(d-1,-1,-1):
        expanded=(factors[j][:,None,:]*right[j+1][None,:,:]).reshape(-1,count)
        right[j]=np.linalg.qr(expanded,mode='reduced')[1]
    spectra=[np.linalg.svd((left[j]*weights[None,:])@right[j].T,compute_uv=False) for j in range(1,d)]
    return dict(relative_rank_threshold=1e-11,
                numerical_operator_ranks=[int(np.count_nonzero(s>1e-11*s[0])) for s in spectra],
                relative_smallest_singular_values=[float(s[-1]/s[0]) for s in spectra],
                interface_singular_values=[s.tolist() for s in spectra],
                method='QR of CP local-factor columns followed by small interface SVD; no full operator')


def setup_problem(n=6,d=5,terms=15,seed=102):
    n,d,terms=int(n),int(d),int(terms)
    if n<3 or d<2 or terms<1:raise ValueError('n>=3,d>=2,terms>=1 required')
    core.configure_tt('cpu')
    rng=np.random.default_rng(seed)
    q=np.ones(n)/math.sqrt(n)
    components=[[np.eye(n) for _ in range(d)]]
    max_constant_defect=0.
    for k in range(terms):
        local=[]
        for j in range(d):
            Q=np.linalg.qr(np.column_stack((q,rng.normal(size=(n,n-1)))))[0]
            B=Q[:,1:]
            lam=rng.uniform(.8,.98,size=n-1)
            P=np.outer(q,q)+(B*lam[None,:])@B.T
            max_constant_defect=max(max_constant_defect,float(np.linalg.norm(P@q-q)))
            local.append(P)
        components.append(local)
    weights=np.r_[1.,np.full(terms,-1./terms)]
    operator=sum_product_mpo(components,weights)
    def action(x):return apply_mpo(operator,x)
    def dense_action(vector):
        original=np.asarray(vector,dtype=np.float64).reshape((n,)*d)
        result=original.copy()
        for local in components[1:]:
            z=original
            for j,P in enumerate(local):
                z=np.moveaxis(np.tensordot(P,z,axes=([1],[j])),0,j)
            result-=z/terms
        return result.reshape(-1)
    # A separate seed keeps the reference fixed when the number of terms changes.
    reference_rng=np.random.default_rng(seed+100000)
    ref=None
    for k in range(3):
        factors=[]
        for j in range(d):
            v=reference_rng.normal(size=n)
            if j==k%d:v-=q*(q@v)
            v/=np.linalg.norm(v)
            factors.append(v)
        term=rank_one(factors).scaled(float(reference_rng.normal()))
        ref=term if ref is None else core.ttn_add(ref,term)
    ref=ref.scaled(1/core.ttn_norm(ref))
    constant=rank_one([q]*d)
    b=core.ttn_axpy(action(ref),constant,.1,eps=None)
    rank_audit=operator_rank_audit(components,weights)
    metadata=dict(family='high_mpo_psd_product_sum',n=n,d=d,N=n**d,terms=terms,
        problem_seed=seed,index=1,operator_ranks=[terms+1]*(d-1),
        operator='I - average of K tensor products of symmetric positive definite constant-preserving local factors',
        local_complement_spectrum_bounds=[.8,.98],
        positive_operator_spectrum_bounds=[.02,1-.8**d],
        max_local_constant_defect=max_constant_defect,
        reference_terms=3,reference_max_rank=max(ref.ranks),
        rhs='A*x_star + 0.1*unit_constant',dense_global_matrix=False,
        independent_validation='Short vector plus separate Kronecker term mode-products',
        rank_audit=rank_audit)
    return dict(shape=(n,)*d,b=b,reference=ref,constant=constant,null_basis=[constant],
                action=action,dense_action=dense_action,operator_cores=operator,index=1,
                metadata=metadata)
