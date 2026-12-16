"""Reproducible small-system checks for Sec. 4.5. Run as documented in final_projection.md."""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import argparse, csv, json, hashlib, platform, sys
from pathlib import Path
from functools import reduce
import numpy as np
import scipy
from scipy.linalg import signm
from scipy.optimize import nnls
from numpy.linalg import norm, solve
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve()
for _ in range(4):   # Also safe for standalone copies with shallow parent paths.
    ROOT = ROOT.parent
DEST = ROOT/'output/experiments/tt_m7_comparison_20261114/paper_checks/final_projection'
n=4
d=4
N=n**d
I=np.eye(n)
one=np.ones(N)
kron=lambda matrices: reduce(np.kron, matrices)


def qr_plus(Z):
    Q,R=np.linalg.qr(Z,mode='reduced')
    return Q*np.where(np.diag(R)<0,-1.,1.)


def sketch(seed):
    """Explicit small BTTS. 16 independent blocks of rank 8, QR from right."""
    rng=np.random.default_rng(seed)
    blocks=[]
    for _ in range(16):
        B=np.ones((1,1))
        for _ in range(d):
            D=n*B.shape[0]
            r=min(D,8)
            Q=qr_plus(rng.normal(size=(D,r)))
            B=np.sqrt(D/r)*Q.T@np.kron(I,B)
        blocks.append(B)
    return np.vstack(blocks)/4


def tt(v):
    """Exact TT of an explicitly assembled small vector; central core stores its entries."""
    return [I.reshape(1,4,4).copy(),np.eye(16).reshape(4,4,16),
            v.reshape(16,4,4).copy(),I.reshape(4,4,1).copy()]


def full(X):
    u=X[0]
    for g in X[1:]:
        u=u.reshape(-1,g.shape[0])@g.reshape(g.shape[0],-1)
    return u.ravel()


def add(X,Y,c):
    """Exact TT concatenation for X + c Y."""
    out=[np.concatenate([X[0],c*Y[0]],axis=2)]
    for g,h in zip(X[1:-1],Y[1:-1]):
        a,b=g.shape[0],g.shape[2]
        G=np.zeros((a+h.shape[0],n,b+h.shape[2]))
        G[:a,:,:b],G[a:,:,b:]=g,h
        out.append(G)
    return out+[np.concatenate([X[-1],Y[-1]],axis=0)]


def tr(X,eps):
    """Deterministic TT-round (right QR, left truncated SVD); no prescribed rank cap."""
    G=[x.copy() for x in X]
    for i in range(d-1,0,-1):
        a,_,b=G[i].shape
        Q,R=np.linalg.qr(G[i].reshape(a,-1).T,mode='reduced')
        G[i]=Q.T.reshape(-1,n,b)
        G[i-1]=G[i-1]@R.T
    target2=(eps*norm(G[0]))**2/(d-1)
    for i in range(d-1):
        a,_,b=G[i].shape
        U,s,V=np.linalg.svd(G[i].reshape(-1,b),full_matrices=False)
        keep=max(1,int((np.cumsum(s[::-1]**2)>target2).sum()))
        G[i]=U[:,:keep].reshape(a,n,keep)
        G[i+1]=((s[:keep,None]*V[:keep])@G[i+1].reshape(b,-1)).reshape(keep,n,-1)
    return G


def m7_action(A, X, sigma, max_dim=24, eps=1e-11):
    """Single shifted sign action. Dense contractions are feasible only on this tiny grid."""
    if sigma <= 0 or max_dim < 1:
        raise ValueError('M7 requires a positive shift and a positive dimension')
    x = full(X)
    beta = norm(x)
    if beta == 0:
        return x.copy(), dict(dimension=0, ritz_margin=None, left_ritz=0)
    basis = [x / beta]
    H = np.zeros((max_dim+1, max_dim))
    for j in range(max_dim):
        U = np.column_stack(basis)
        av = A @ basis[j]
        w = av
        for _ in range(2):
            c = U.T @ w
            H[:j+1, j] += c
            w = full(tr(tt(w - U @ c), eps))
        h = H[j+1, j] = norm(w)
        q = j + 1
        if h <= 1e-13 * max(norm(av), 1e-30) or q == max_dim:
            break
        basis.append(w / h)
    B = H[:q, :q] - sigma * np.eye(q)
    re = np.linalg.eigvals(B).real
    margin = min(abs(re))
    if margin <= 100*np.finfo(float).eps*max(1., norm(B, 2)):
        raise ArithmeticError('A Ritz value lies on the M7 separation line')
    S = np.real_if_close(signm(B), tol=1000)
    if np.iscomplexobj(S) or not np.isfinite(S).all() or norm(S @ S - np.eye(q)) > 1e-8:
        raise ArithmeticError('Invalid matrix sign on the reduced space')
    weights = .5*beta*(np.eye(q)[:, 0] + S[:, 0])
    out = full(tr(tt(U @ weights), eps))
    return out, dict(dimension=q, ritz_margin=margin, left_ritz=int(np.sum(re < 0)))


def m7_check(name, model, Aa, X, eps, seed, step):
    """Apply M7 once, then measure its error independently using the reference bases."""
    A, b, ref, Z, L, _, _ = model
    if name == 'jordan':
        sigma = .5
    elif name == 'markov':
        spectrum = np.linalg.eigvals(A)
        nz = spectrum[abs(spectrum) > 1e-10]
        if len(nz) != len(A)-1 or nz.real.min() <= 0:
            raise ArithmeticError('Expected one zero eigenvalue and a positive gap')
        sigma = .5*nz.real.min()
    else:
        raise ValueError(name)
    y, info = m7_action(A, X, sigma)
    x = full(X)
    M = L.T @ Z
    exact = x - Z @ solve(M, L.T @ x)
    g = Aa @ b
    r = Aa @ (b - A @ y)
    dr = r - Aa @ (b - A @ x)
    np.testing.assert_allclose(dr, -Aa @ (A @ (y - exact)), atol=2.e-13, rtol=1.e-10)
    return dict(case=name, seed=seed, eps=eps, step=step, sigma=sigma, **info,
                true_rel=norm(r)/norm(g), solution_rel=norm(y-ref)/norm(ref),
                null_rel=norm(Z @ solve(M, L.T @ y))/norm(ref),
                action_rel=norm(y-exact)/norm(ref), change_rel=norm(dr)/norm(g))


def jordan():
    """Orthogonal mixing of an invariant subspace and 16 nilpotent chains."""
    Q=qr_plus(np.random.default_rng(20261216).normal(size=(N,N)))
    r=N-48
    Z=Q[:,r:]
    D=np.diag(np.r_[np.linspace(1.,2.,r), np.zeros(48)])
    D[r:r+32,r+16:]=np.eye(32)
    A=Q@D@Q.T
    ref=Q[:,:r].sum(axis=1)/np.sqrt(r)
    b=A@ref+Q[:,-1]
    return A,b,ref,Z,Z,None,None


def markov():
    """Coupled row-generator test. Enumerate the 4^4 states and form the independent model."""
    rates=np.random.default_rng(20261121).uniform(1.,2.,(d,2,n-1))
    M=np.zeros((N,N))
    p=[]
    for i,(up,down) in enumerate(rates):
        B=-np.diag(up,1)-np.diag(down,-1)
        B-=np.diag(B.sum(axis=1))
        M+=kron([I]*i+[B]+[I]*(d-i-1))
        pi=np.r_[1,np.cumprod(up/down)]
        p.append(pi/pi.sum())
    p0=kron(p)
    A=M.copy()
    for i in range(d-1):
        B=np.zeros((16,16))
        B[10,10],B[10,15]=.1,-.1
        A+=kron([I]*i+[B]+[I]*(d-i-2))
    b=(np.indices((n,)*d).reshape(d,N)==3).mean(axis=0)
    pi=solve(A.T+np.ones((N,N))/N,one/N)
    assert norm(pi@A)<1e-11 and abs(pi.sum()-1)<1e-12 and min(pi)>0
    ref=solve(A+np.outer(one,pi), b-one*(pi@b))
    assert norm(A@ref-(b-one*(pi@b))) < 1e-11 and abs(pi@ref)<1e-12
    # Dense realization of Sec. 5.10(c)'s exponential sum for this smaller chain.
    sqrtpi=np.sqrt(p0)
    l,U=np.linalg.eigh(M*sqrtpi[:,None]/sqrtpi[None,:])
    l[0]=0.
    t=np.geomspace(.13/l[-1],16./l[1],28)
    grid=np.geomspace(l[1],l[-1],1025)
    D=grid[:,None]*t
    weights=nnls(D*np.exp(-D),np.ones_like(grid))[0]*t
    vals=np.exp(-l[:,None]*t)@weights
    P=(U*vals)@U.T*sqrtpi[None,:]/sqrtpi[:,None]
    P-=np.outer(one,p0@P)
    return A,b,ref,one[:,None],pi[:,None],P,p0

def run_case(name, model, a, eps, m, seed, m7_rows):
    A,b,ref,Z,L,P,p0=model
    Aa=np.linalg.matrix_power(A,a)
    if norm(Aa@Z)>1e-10 or norm(L.T@Aa)>1e-10 or norm(L.T@ref)>1e-10:
        raise ArithmeticError("Invalid reference subspaces")
    g=Aa@b
    assert norm(g-Aa@(A@ref))/norm(g)<1e-11
    S=sketch(seed)
    f=S@g
    initial=g if P is None else P@(A@(P@b))
    basis=[tt(initial/norm(initial))]
    W=[]
    errors=[]
    def rounded(X):
        G=tr(X,eps)
        rho=norm(full(X)-full(G))/max(norm(full(X)),np.finfo(float).tiny)
        if rho>eps+1.e-12:
            raise ArithmeticError('TT rounding tolerance exceeded')
        errors.append(rho)
        return G
    for i in range(m):
        Av=A@full(basis[i])
        W.append(S@(Aa@Av))
        if i+1==m: break
        w=rounded(tt(Av if P is None else P@Av))
        for v in basis[-2:]:
            w=rounded(add(w,v,-float(full(v)@full(w))))
        h=norm(full(w))
        if h<1e-13: raise ArithmeticError('Arnoldi breakdown')
        w[0]/=h
        basis.append(w)
    W=np.column_stack(W)
    y,_,rank,_=np.linalg.lstsq(W,f,rcond=None)
    V=np.column_stack([full(v) for v in basis])
    X=rounded(tt(V@y))
    m7_rows.append(m7_check(name, model, Aa, X, eps, seed, m))
    x=full(X)
    before=Aa@(b-A@x)
    M=L.T@Z
    def record(v,method,j=0):
        err=norm(v-ref)/norm(ref)
        null=norm(Z@solve(M,L.T@v))/norm(ref)
        r=Aa@(b-A@v)
        dres=norm(r-before)/norm(g)
        if dres>1e-10 or (method=='exact' and null>1e-10):
            raise ArithmeticError('Projection check failed')
        return dict(case=name,seed=seed,eps=eps,step=m,method=method,ls_rank=rank,
                    true_rel=norm(r)/norm(g),solution_rel=err,null_rel=null,
                    change_rel=dres,sketch_rel=norm(f-W@y)/norm(f),iterations=j,
                    largest_basis_round=max(errors[:-1]),reconstruction_round=errors[-1],
                    largest_basis_null=norm(Z@solve(M,L.T@V),axis=0).max(),
                    cond_W=np.linalg.cond(W),coefficient_norm=norm(y))
    # Independent controls applied to the original X offline. Neither control
    # enters the solver or modifies the M7 result.
    c=solve(M,L.T@x)
    xc=full(add(X,tt(Z@c),-1.))
    if name=='jordan':
        np.testing.assert_allclose(norm(x-ref)**2,norm(xc-ref)**2+norm(Z@c)**2,
                                   rtol=3.e-11,atol=1.e-20)
    rows=[record(x,'raw'),record(xc,'exact')]
    if P is not None:
        z=x.copy()
        shift=0.
        for j in range(12):
            delta=p0@z
            shift+=delta
            z-=delta*one
            if norm(z)<1.e-8*norm(x) or j==11: break
            z-=A@(P@z)
        rows.append(record(x-shift*one,'iterative',j+1))
    return rows


def save_checks(dest, records, summary, metadata, m7_rows):
    """Verify the historical offline controls without replacing their files."""
    dest.mkdir(parents=True, exist_ok=True)
    for filename, data in [('records.csv', records), ('summary.csv', summary), ('m7.csv', m7_rows)]:
        path = dest / filename
        if path.exists() and filename != 'm7.csv':
            with path.open('r', encoding='utf-8-sig', newline='') as f:
                old = list(csv.DictReader(f))
            if old != [{k: str(v) for k, v in row.items()} for row in data]:
                raise ArithmeticError(f'Offline controls differ from {path}; results not replaced')
            continue
        with path.open('w', encoding='utf8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=data[0].keys())
            w.writeheader()
            w.writerows(data)
    if not (dest/'metadata.json').exists():
        (dest/'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
    fields = ['true_rel', 'solution_rel', 'null_rel', 'action_rel']
    if 'm7_bound_443_rel' in m7_rows[0]:
        fields.append('m7_bound_443_rel')
    for key in sorted({(v['case'], v.get('rows',128), v['eps']) for v in m7_rows}):
        trials = [v for v in m7_rows if (v['case'], v.get('rows',128), v['eps']) == key]
        med = {f: np.median([r[f] for r in trials]) for f in fields}
        print('M7', key, med, 'max_change', max(r['change_rel'] for r in trials))


def main(dest):
    results=[]
    m7_rows=[]
    for problem,a,model,m,tolerances in [('jordan',3,jordan(),16,(1e-2,1e-3)),
                                         ('markov',1,markov(),4,(1e-8,))]:
        for eps in tolerances:
            for seed in range(20261217,20261222):
                results.extend(run_case(problem,model,a,eps,m,seed,m7_rows))
    assert len(m7_rows) == len({(r['case'], r['eps'], r['seed']) for r in m7_rows}) == 15
    summary=[]
    for key in sorted({(v['case'],v['eps'],v['method']) for v in results}):
        rows=[v for v in results if (v['case'],v['eps'],v['method'])==key]
        row=dict(case=key[0],eps=key[1],method=key[2],n=len(rows))
        for field in ['true_rel','solution_rel','null_rel','iterations']:
            row[field]=float(np.median([z[field] for z in rows]))
        row['max_res_change']=max(z['change_rel'] for z in rows)
        summary.append(row)
    info=dict(cpu=platform.processor(),system=platform.platform(),python=sys.version,
              numpy=np.__version__,scipy=scipy.__version__,precision='float64',
              sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save_checks(dest, results, summary, info, m7_rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEST)
    with threadpool_limits(limits=1):
        main(parser.parse_args().output)
