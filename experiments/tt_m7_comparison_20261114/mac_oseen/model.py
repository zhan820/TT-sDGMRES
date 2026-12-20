"""MAC Oseen matrix: exact TT-matrix for a staggered two-dimensional grid.

Index order: three x digits, [field,y_high,x_high], three y digits.
Each half-axis is counted from its least significant digit at the outer end.
No dense system matrix. Independent grid differences are in audit.py.
"""
import numpy as np
import torch
from engine import core, stable_norm, make_bounded_sketch, apply_operator_chain
from suite_models import apply_mpo
import audit

# Low-digit operators I, upper/lower shifts, and six boundary entries.
# (row, column) indices for the last six are shared across all digit depths.
EDGES=((-1,0),(0,-1),(-1,-1),(0,0),(-2,-1),(-1,-2))
I,U,D,LO,OL,LL,OO,ML,LM=range(9)

def unit(n,i,j):
    m=np.zeros((n,n))
    m[i,j]=1
    return m

def digit_cores(b):
    eye=np.eye(b)
    u=np.eye(b,k=1)
    first=np.stack([eye,u,u.T]+[unit(b,i,j) for i,j in EDGES],axis=2)[None]
    step=np.zeros((9,b,b,9))
    for i in [I,U,D]:
        step[i,:,:,i]=eye
    step[LO,:,:,U]=u
    step[OL,:,:,D]=u.T
    for k,(i,j) in enumerate(EDGES,3):
        step[k,:,:,k]=unit(b,0 if i==0 else -1,0 if j==0 else -1)
    return [first,step,step]

def center(n,nu):
    # Each list describes a one-dimensional matrix acting on a high bit
    # and three low digits. Full+/- include the carry across half-axes.
    id2=np.eye(2)
    last=unit(2,1,1)
    eye=[(I,id2)]
    plus=[(U,id2),(LO,unit(2,0,1))]
    minus=[(D,id2),(OL,unit(2,1,0))]
    active=eye+[(LL,-last)]
    normal_plus=plus+[(ML,-last)]
    normal_minus=minus+[(LM,-last)]
    walls=[(OO,unit(2,0,0)),(LL,last)]
    mid=np.zeros((9,12,12,9))
    def put(o,i,x,y,scale):
        for a,xa in x:
            for b,yb in y:
                mid[a,4*o:4*o+4,4*i:4*i+4,b]+=scale*np.kron(yb,xa)
    diff=nu*n*n
    for f in [0,1]:
        put(f,f,eye,eye,4*diff)
        for t,normal,sign in [(plus,normal_plus,1),(minus,normal_minus,-1)]:
            put(f,f,normal if f==0 else t,eye if f==0 else active,-diff+sign*n/2)
            put(f,f,active if f==0 else eye,t if f==0 else normal,-diff+sign*n)
        put(f,f,active if f==0 else walls,walls if f==0 else active,diff)
        for o,i,t in [(f,2,plus),(2,f,minus)]:
            put(o,i,t if f==0 else eye,eye if f==0 else t,n)
            put(o,i,active if f==0 else eye,eye if f==0 else active,-n)
    return mid

def halves(q):
    """Contract only the three outer cores at each end, never all seven."""
    def side(gs):
        x=gs[0][0]
        for g in gs[1:]:
            x=(x @ g.reshape(g.shape[0],-1)).reshape(-1,g.shape[2])
        b=gs[0].shape[1]
        return x.reshape(b,b,b,-1).permute(2,1,0,3).reshape(b**3,-1)
    return side(q.cores[:3]),q.cores[3],side([g.permute(2,1,0) for g in q.cores[:3:-1]])

def grid(q):
    """Full grid, only for independent off-clock verification."""
    x,c,y=halves(q)
    d=x.shape[0]
    u=torch.einsum('ia,acb,jb->cji',x,c,y)
    return u.reshape(3,2,2,d,d).transpose(2,3).reshape(3,2*d,2*d)

def side_basis(X):
    # The nine actions span the original columns, two shifts and three
    # coordinate vectors. No tolerance or numerical rank decision is used.
    l,r=X.shape
    extra=X.new_zeros((l,3))
    extra[0,0]=extra[-1,1]=extra[-2,2]=1.
    z=X.new_zeros((1,r))
    T=torch.cat([X,torch.cat([X[1:],z]),torch.cat([z,X[:-1]]),extra],dim=1)
    spans=[(slice(i*r,(i+1)*r),None) for i in range(3)]
    for i,j in EDGES:
        k=3*r+{0:0,-1:1,-2:2}[i]
        spans.append((slice(k,k+1),X[j:j+1] if j>=0 else X[l+j:l+j+1]))
    return T,spans

def split_side(F,b,ids):
    # Physical low-digit order -> outermost first (little-endian).
    r=F.shape[1]
    g=F.reshape(b,b,b,r).permute(2,1,0,3).reshape(b*b,b,r).contiguous()
    return [*ids,g]

class MAC:
    def __init__(self,b,nu,device):
        self.b=b
        self.n=2*b**3
        self.nu=nu
        self.device=device
        self.shape=(b,b,b,12,b,b,b)
        def put(t):
            return torch.as_tensor(np.ascontiguousarray(t),device=device,dtype=torch.float64)
        left=[put(g) for g in digit_cores(b)]
        W=center(self.n,nu)
        self.couplings=[(i,j,put(W[i,:,:,j])) for i in range(9) for j in range(9)
                        if np.any(W[i,:,:,j])]
        self.mpo=tuple(left+[put(W)]+[g.permute(3,1,2,0).contiguous() for g in left[::-1]])
        self.ids=[put(np.eye(b).reshape(1,b,b)),put(np.eye(b*b).reshape(b,b,b*b))]
        self.identity=put(np.eye(b**3)) if b<=4 else None

    def action(self,q):
        # Repack the sides exactly before TT-round. This avoids the padded
        # zero blocks of the rank-9 MPO times an untruncated restart basis.
        X,G,Y=halves(q)
        L,l=side_basis(X)
        R,r=side_basis(Y)
        d=self.b**3
        # Saturated half-axis: directly accumulate in the coordinate basis.
        # In particular no rank can exceed the mode product on that side.
        ll=L.shape[1]>d
        rr=R.shape[1]>d
        if (ll or rr) and self.identity is None:
            self.identity=torch.eye(d,device=self.device,dtype=G.dtype)
        Z=G.new_zeros((min(d,L.shape[1]),12,min(d,R.shape[1])))
        for a,b,M in self.couplings:
            i,u=l[a]
            j,v=r[b]
            t=G
            if u is not None:
                t=(u@t.flatten(1)).reshape(1,12,-1)
            if v is not None:
                t=t@v.T
            t=M@t
            if ll:
                t=(L[:,i]@t.flatten(1)).reshape(d,12,-1)
                i=slice(None)
            if rr:
                t=t@R[:,j].T
                j=slice(None)
            Z[i,:,j].add_(t)
        A=split_side(self.identity if ll else L,self.b,self.ids)
        B=split_side(self.identity if rr else R,self.b,self.ids)
        return core.TTN(A+[Z]+[g.permute(2,1,0).contiguous() for g in B[::-1]])

    def spike(self,f,y,x):
        b=self.b
        side=b**3
        digits=[(x//(b**k))%b for k in range(3)]
        digits += [f*4+2*(y//side)+x//side]
        digits += [(y//(b**k))%b for k in [2,1,0]]
        cores=[]
        for i,m in zip(digits,self.shape):
            g=torch.zeros(1,m,1,device=self.device,dtype=torch.float64)
            g[0,i,0]=1.
            cores.append(g)
        return core.TTN(cores)

    def problem(self):
        n=self.n
        exact=core.ttn_add(self.spike(0,n-1,n-2),self.spike(1,n-2,n-1))
        z=[torch.ones(1,m,1,device=self.device,dtype=torch.float64) for m in self.shape]
        z[3][:,:8]=0.
        z=core.TTN(z).scaled(1./n)
        # A applied to just two point sources, using the independent MPO path.
        b1=apply_mpo(self.mpo,exact)
        rhs=core.ttn_axpy(b1,z,0.01*stable_norm(b1),eps=None)
        return dict(shape=self.shape,index=1,b=rhs,operator_cores=self.mpo,nu=self.nu,
                    action=self.action,power=self.power,model=self,
                    metadata=dict(model='MAC-Oseen',physical=3*n*n-2*n,padding=2*n,wind=[1,2],
                                  h=1/n,nu=self.nu,index=1,perturbation=0.01,mpo_rank=9))

    def power(self,q,k):
        for _ in range(k): q=self.action(q)
        return q

def small_checks(device,b=3):
    # Include digit carries, padding values, all fields and both sketch paths.
    mac=MAC(b,1.,device)
    p=mac.problem()
    exact,rhs,z=audit.target(mac.n,device,mac.nu)
    def rel(x,y):
        return float(torch.linalg.vector_norm(x-y)/torch.linalg.vector_norm(y))
    errs={'rhs':rel(grid(p['b']),rhs),'transformed':rel(grid(mac.power(p['b'],1)),audit.stencil(rhs))}
    random=torch.Generator(device=device).manual_seed(114)
    ranks=[1,2,3,5,6,3,2,1]
    q=core.TTN([torch.randn(ranks[j],m,ranks[j+1],generator=random,device=device)
                for j,m in enumerate(mac.shape)])
    dense=grid(q)
    d1=audit.stencil(dense)
    d2=audit.stencil(d1)
    errs['action']=rel(grid(mac.action(q)),d1)
    errs['mpo']=rel(grid(apply_mpo(mac.mpo,q)),d1)
    errs['square']=rel(grid(mac.power(q,2)),d2)
    S=make_bounded_sketch('otts_r8',mac.shape,480,711,max_workspace_bytes=64*1024**2)
    S.cores=tuple(t.to(device) for t in S.cores)
    errs['direct']=rel(apply_operator_chain(S,mac.mpo,q,2),S.apply(mac.power(q,2)))
    if max(errs.values())>3.e-12 or not np.isfinite(list(errs.values())).all():
        raise ArithmeticError(errs)
    return errs
