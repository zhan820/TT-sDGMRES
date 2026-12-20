"""Three index-one singular models matching the chapter-five definitions."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import sys
from pathlib import Path
import math
import numpy as np
import scipy.sparse.linalg as sla
import torch

SOURCE = Path(__file__).resolve().parent / 'vendor'
sys.path.insert(0, str(SOURCE))
from engine import core as tt
torch.set_num_threads(1)


def apply_mpo(operator, x):
    cs = []
    for a, v in zip(operator, x.cores):
        z = torch.einsum('aijb,cjd->acibd', a, v)
        cs.append(z.reshape(a.shape[0]*v.shape[0], a.shape[1], a.shape[3]*v.shape[2]))
    return tt.TTN(cs)


def dense_tt(x):
    out = x.cores[0][0]
    for g in x.cores[1:]:
        out = torch.tensordot(out, g, dims=([-1], [0]))
    return out[..., 0].numpy()


def rank_one(factors):
    return tt.TTN([torch.as_tensor(v, dtype=torch.float64).reshape(1, -1, 1) for v in factors])


def local_sum(terms):
    """Exact rank-two MPO for a sum of local matrices."""
    n, d = terms[0].shape[0], len(terms)
    eye = torch.eye(n, dtype=torch.float64)
    ans = []
    for j, local in enumerate(terms):
        w = torch.zeros((2, n, n, 2), dtype=torch.float64)
        w[0,:,:,0], w[0,:,:,1], w[1,:,:,1] = eye, local, eye
        if j == 0:
            w = w[0:1]
        if j == d-1:
            w = w[:,:,:,1:2]
        ans.append(w.contiguous())
    return ans


class Problem:
    def __init__(self, name, n=12, d=6, seed=20261121):
        self.name, self.n, self.d = name, n, d
        self.shape, self.N = (n,)*d, n**d
        eye = torch.eye(n, dtype=torch.float64)
        self.params = {'n':n, 'd':d, 'model_seed':seed, 'index':1}
        if name == 'poisson':
            D = np.diff(np.eye(n), axis=0)*n
            L = torch.tensor(D.T@D, dtype=torch.float64)
            self.locals = [L.numpy()]*d
            self.op = local_sum([L]*d)
            g = np.exp(-10*((np.arange(n)+.5)/n-.5)**2)
            self.b = rank_one([g]*d)
            self.norm_a2_exact = (d*4*n*n*math.cos(math.pi/(2*n))**2)**2
        elif name == 'markov':
            rng = np.random.default_rng(seed)
            self.locals = []
            for j in range(d):
                up, down = rng.uniform(1,2,n-1), rng.uniform(1,2,n-1)
                L = np.diag(up,1)+np.diag(down,-1)
                L -= np.diag(L.sum(axis=1))
                self.locals.append(L)
            self.gamma = .1
            C, F = torch.zeros_like(eye), torch.zeros_like(eye)
            C[n-2,n-1], F[n-2,n-2] = 1., 1.
            self.op = []
            for j, L in enumerate(self.locals):
                w = torch.zeros((4,n,n,4), dtype=torch.float64)
                w[0,:,:,0], w[0,:,:,1] = eye, self.gamma*C
                w[0,:,:,2], w[0,:,:,3] = -self.gamma*F, torch.tensor(L)
                w[1,:,:,3], w[2,:,:,3], w[3,:,:,3] = C, F, eye
                if j == 0: w = w[0:1]
                if j == d-1: w = w[:,:,:,3:4]
                self.op.append(w.contiguous())
            self.op[0] = -self.op[0]
            one, fail = np.ones(n), np.eye(n)[-1]
            cs=[]
            for j in range(d):
                w=torch.zeros((2,n,2), dtype=torch.float64)
                w[0,:,0],w[0,:,1],w[1,:,1]=torch.tensor(one),torch.tensor(fail/d),torch.tensor(one)
                if j==0: w=w[0:1]
                if j==d-1: w=w[:,:,1:2]
                cs.append(w.contiguous())
            self.b=tt.TTN(cs)
            self.params.update(gamma=.1, local_generators=[L.tolist() for L in self.locals])
        elif name == 'overflow':
            B=np.diag(np.ones(n-1),1)-np.diag(np.r_[np.ones(n-1),0.])
            H=np.diag(np.ones(n-1),-1)-np.diag(np.r_[0.,np.ones(n-1)])
            F=torch.zeros_like(eye); F[-1,-1]=1.
            self.arrivals=np.linspace(1.2,.7,d)
            self.locals=[r*B+H for r in self.arrivals]
            self.birth=B
            self.op=[]
            for j,L in enumerate(self.locals):
                w=torch.zeros((3,n,n,3), dtype=torch.float64)
                w[0,:,:,0],w[0,:,:,1],w[0,:,:,2]=eye,float(self.arrivals[j])*F,torch.tensor(L)
                w[1,:,:,1],w[1,:,:,2],w[2,:,:,2]=F,torch.tensor(B),eye
                if j==0:w=w[0:1]
                if j==d-1:w=w[:,:,:,2:3]
                self.op.append(w.contiguous())
            self.op[0]=-self.op[0]
            self.b=rank_one([np.ones(n)]*(d-1)+[np.eye(n)[-1]])
            self.params.update(arrival_rates=self.arrivals.tolist(), service_rates=[1.]*d, theta=1., capacity=n-1)
        else:
            raise ValueError(name)

    def action(self,x):
        return apply_mpo(self.op,x)

    def dense_action(self, vector, transpose=False):
        """Matrix-free stencil for independent validation/norm estimation only."""
        x=np.asarray(vector).reshape(self.shape)
        out=np.zeros_like(x)
        for j,L in enumerate(self.locals):
            M=L.T if transpose else L
            z=np.moveaxis(x,j,0)
            v=np.moveaxis(out,j,0)
            v += M.diagonal().reshape((-1,)+(1,)*(self.d-1))*z
            v[:-1] += M.diagonal(1).reshape((-1,)+(1,)*(self.d-1))*z[1:]
            v[1:] += M.diagonal(-1).reshape((-1,)+(1,)*(self.d-1))*z[:-1]
        if self.name=='markov':
            for j in range(self.d-1):
                target=[slice(None)]*self.d; target[j]=target[j+1]=self.n-2
                source=[slice(None)]*self.d; source[j]=source[j+1]=self.n-1
                t,s=tuple(target),tuple(source)
                if transpose:
                    out[s]+=self.gamma*x[t];out[t]-=self.gamma*x[t]
                else: out[t]+=self.gamma*(x[s]-x[t])
        elif self.name=='overflow':
            for i in range(self.d-1):
                for j in range(i+1,self.d):
                    a=[slice(None)]*self.d;b=list(a)
                    for k in range(i,j):a[k]=b[k]=self.n-1
                    a[j]=slice(0,-1);b[j]=slice(1,None)
                    aa,bb=tuple(a),tuple(b)
                    if transpose:
                        out[bb]+=self.arrivals[i]*x[aa];out[aa]-=self.arrivals[i]*x[aa]
                    else:out[aa]+=self.arrivals[i]*(x[bb]-x[aa])
        return (out if self.name=='poisson' else -out).ravel()

    def norm_a2(self):
        if self.name=='poisson':
            return self.norm_a2_exact, {'method':'exact Neumann spectrum','relative_eigen_residual':0.}
        def gram(x):
            z=self.dense_action(self.dense_action(x))
            return self.dense_action(self.dense_action(z,True),True)
        op=sla.LinearOperator((self.N,self.N),matvec=gram,dtype=np.float64)
        rng=np.random.default_rng(91371)
        val,vec=sla.eigsh(op,k=1,which='LA',tol=1e-7,ncv=14,maxiter=500,v0=rng.normal(size=self.N))
        rr=float(np.linalg.norm(gram(vec[:,0])-val[0]*vec[:,0])/val[0])
        if rr>1e-6:raise RuntimeError(f'Unresolved operator norm: {rr}')
        return math.sqrt(float(val[0])), {'method':'matrix-free Lanczos of (A^2)^T A^2','relative_eigen_residual':rr,'tolerance':1e-7,'norm_is_estimated':True}
