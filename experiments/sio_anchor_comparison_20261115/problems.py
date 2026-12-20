"""Core-only fixtures; nullspace/reference information is for offline audit."""
from imports import common, core, torch, np, stable_norm


def apply_mpo(mpo, x):
    out = []
    for w,g in zip(mpo,x.cores):
        z=torch.einsum('aijb,cjd->acibd',w,g)
        out.append(z.reshape(w.shape[0]*g.shape[0],w.shape[1],w.shape[3]*g.shape[2]))
    return core.TTN(out)


def sum_mpo(matrices):
    ans=[]
    for j,m in enumerate(matrices):
        eye=torch.eye(m.shape[0],dtype=torch.float64)
        if j==0: w=torch.stack((m,eye),dim=-1).unsqueeze(0)
        elif j==len(matrices)-1: w=torch.stack((eye,m),dim=0).unsqueeze(-1)
        else:
            w=torch.zeros((2,m.shape[0],m.shape[1],2),dtype=torch.float64)
            w[0,:,:,0]=eye; w[1,:,:,0]=m; w[1,:,:,1]=eye
        ans.append(w)
    return tuple(ans)


def mpo_frobenius(mpo, power=1):
    cores=[]
    for w in mpo:
        if power==1: z=w
        elif power==2:
            z=torch.einsum('aikb,ckjd->acijbd',w,w)
            z=z.reshape(w.shape[0]**2,w.shape[1],w.shape[2],w.shape[3]**2)
        else: raise ValueError('Only powers one and two are needed')
        cores.append(z.reshape(z.shape[0],z.shape[1]*z.shape[2],z.shape[-1]))
    return stable_norm(core.TTN(cores))


def product_transform(x, matrices):
    return core.TTN([torch.einsum('ij,ajb->aib',m,g) for m,g in zip(matrices,x.cores)])


def make_problem(name='neumann',n=12,d=6,seed=102):
    if name=='neumann':
        p=common.setup_problem(n,d,seed,family='neumann')
        p['left']=p['constant']
        eig=(2-2*np.cos(np.pi*np.arange(n)/n))/(4*d)
        p['operator_norm_upper']=float(d*eig[-1])
        p['metadata'].update(case=name,spectral_min=0.,spectral_max=float(d*eig[-1]),
            nonzero_gap=float(eig[1]),zero_multiplicity=1,nonsymmetric=False,
            index_argument='Connected path Laplacian Kronecker sum: exactly one semisimple zero.')
    elif name=='nonsymmetric_mixed':
        if n<4 or d<2: raise ValueError('n>=4,d>=2 required')
        core.configure_tt('cpu')
        rng=np.random.default_rng(seed)
        transforms=[np.eye(n)+.04*rng.normal(size=(n,n))/np.sqrt(n) for _ in range(d)]
        inverses=[np.linalg.inv(t) for t in transforms]
        negative=(n-1)//2+1
        positive=n-1-negative
        other=np.r_[0.,np.linspace(1.,1.1,n-1)]
        # Negative branches remain strictly negative after adding all other modes.
        offset=(d-1)*1.1+2.5
        first=np.r_[0.,-np.linspace(offset+1.,offset,negative),
                    np.linspace(offset,offset+1.2,positive)]
        scale=float(first.max()+(d-1)*other.max())
        values=[first]+[other]*(d-1)
        local=[torch.as_tensor(t@np.diag(v/scale)@ti,dtype=torch.float64)
               for t,ti,v in zip(transforms,inverses,values)]
        mpo=sum_mpo(local)
        tm=[torch.as_tensor(t,dtype=torch.float64) for t in transforms]
        q=common._rank_one([t[:,0] for t in transforms])
        qn=stable_norm(q); q=q.scaled(1/qn)
        left=common._rank_one([ti[0,:] for ti in inverses]).scaled(qn)
        terms=[]
        for j in range(3):
            factors=[]
            for mu in range(d):
                v=rng.normal(size=n)
                if mu==j%d: v[0]=0.
                v/=np.linalg.norm(v); factors.append(v)
            terms.append(product_transform(common._rank_one(factors),tm).scaled(float(rng.normal())))
        ref=core.ttn_linear_combination(terms,[1.]*len(terms))
        ref=ref.scaled(1/stable_norm(ref))
        action=lambda x:apply_mpo(mpo,x)
        rhs=core.ttn_axpy(action(ref),q,.1,eps=None)
        kappa=float(np.prod([np.linalg.cond(t) for t in transforms]))
        p=dict(shape=(n,)*d,b=rhs,reference=ref,constant=q,left=left,
            action=action,operator_cores=mpo,index=1,operator_norm_upper=kappa,
            metadata=dict(case=name,family=name,n=n,d=d,N=n**d,problem_seed=seed,index=1,
                operator='Product similarity of a diagonal Kronecker sum; rank-two MPO',
                local_eigenvalues_before_scale=[v.tolist() for v in values],scale=scale,
                spectral_min=float(first.min()/scale),spectral_max=1.,nonzero_gap=1/scale,
                zero_multiplicity=1,nonsymmetric=True,positive_and_negative_spectrum=True,
                similarity_condition_upper=kappa,reference_terms=3,rhs='A*x_D+0.1*q',
                reference_max_rank=max(ref.ranks),dense_global_objects=False,
                index_argument='Diagonal similarity; only all-zero local indices give eigenvalue zero; all negative first-mode branches stay negative. Thus one semisimple zero, index=1.'))
    else: raise ValueError(name)
    p['operator_frobenius']=mpo_frobenius(p['operator_cores'])
    p['transformed_operator_frobenius']=mpo_frobenius(p['operator_cores'],2)
    p['operator_norm']=p['operator_norm_upper']
    return p


def operator_audit(p):
    a=p['action']; q=p['constant']; left=p['left']; ref=p['reference']
    rng=np.random.default_rng(19)
    probe=common._rank_one([rng.normal(size=n) for n in p['shape']])
    probe=probe.scaled(1/stable_norm(probe))
    return dict(**p['metadata'],null_action_norm=stable_norm(a(q)),
        left_null_probe_defect=abs(core.ttn_inner(left,a(probe))),
        duality_error=abs(core.ttn_inner(left,q)-1.),
        reference_null_coefficient=core.ttn_inner(left,ref),
        projector_norm=stable_norm(left),operator_frobenius=p['operator_frobenius'],
        transformed_operator_frobenius=p['transformed_operator_frobenius'],
        backward_error_definition='||A(b-Ax)||F/(||A^2||F ||x||F+||Ab||F)',
        oracle_use='Fixture generation and offline diagnostics only',global_dense_allocations=False)


def audit(p,x):
    a=p['action']; ref=p['reference']; q=p['constant']; left=p['left']
    err=core.ttn_axpy(x,ref,-1.,eps=None)
    nc=core.ttn_inner(left,x)
    correct=core.ttn_axpy(err,q,-nc,eps=None)
    residual=core.ttn_axpy(p['b'],a(x),-1.,eps=None)
    transformed=a(residual)
    nt=stable_norm(transformed); ng=stable_norm(a(p['b'])); nx=stable_norm(x)
    refn=stable_norm(ref)
    return dict(drazin_relative_error=stable_norm(err)/refn,
        null_relative_error=abs(nc)/refn,null_coefficient=float(nc),
        correct_space_relative_error=stable_norm(correct)/refn,
        true_transformed_residual=nt/ng,
        transformed_backward_error=nt/(p['transformed_operator_frobenius']*nx+ng),
        ordinary_backward_error=stable_norm(residual)/(p['operator_frobenius']*nx+stable_norm(p['b'])),
        max_solution_rank=max(x.ranks),solution_norm=nx)
