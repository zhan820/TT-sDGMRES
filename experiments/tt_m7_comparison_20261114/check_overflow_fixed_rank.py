"""Fixed-rank CPU diagnostic only. Run python -B check_overflow_fixed_rank.py.
Use a 4**7 overflow grid. At each checkpoint compare reconstructions using the
same basis and coefficients. Two further model-specific controls change only
the least-squares objective, keeping the basis and reconstruction rule fixed.
The dense reference and unrounded vector are diagnostic only. No GPU solve.
"""
from pathlib import Path
import sys,subprocess,os,tempfile

def check():
    import numpy as np
    import scipy.linalg as la
    from scipy.sparse.linalg import LinearOperator,gmres
    import inspect,csv
    import chain_runner as cr
    from engine import torch,core,make_preconditioner,common,rounder,RecentTTOrthogonalizer
    from engine import make_bounded_sketch,stable_norm,apply_operator_chain,exact_sum
    from toy import problem,n,d,shape,N,lam
    assert (n,d,N)==(4,7,16384)
    A,b,_=problem()
    one=np.ones(N)
    pi=one/N
    for _ in range(4000):
        z=A.T@pi
        if la.norm(z,1)<2.e-14: break
        pi-=z/sum(1+lam)
    pi/=pi.sum()
    assert min(pi)>0. and la.norm(A.T@pi,1)<5.e-14
    aug=LinearOperator(A.shape,matvec=lambda u:A@u+one*(pi@u),dtype=float)
    key='rtol' if 'rtol' in inspect.signature(gmres).parameters else 'tol'
    ref,info=gmres(aug,b-one*(pi@b),restart=80,**{key:1.e-12})
    assert info==0 and la.norm(A@(b-A@ref))/la.norm(A@b)<1.e-11 and abs(pi@ref)<1.e-10
    p=cr.build('overflow',n,d,'cpu')
    cr.precheck(p)
    act=p['action']
    alpha,parts=make_preconditioner(p)
    g=act(p['b'])
    def dense(v):return cr.tt.to_dense(v.cores).numpy()
    assert la.norm(dense(g)-A@b)<1.e-12
    first=exact_sum([act(t) for t in parts(p['b'])],alpha)
    bc,xc=24,40
    eps=1.e-6
    data=[]
    for seed in (20261114,20261115,20261116):
        S=make_bounded_sketch('ttstack_r1',shape,480,seed+31,max_workspace_bytes=64*1024**2)
        sg=common._as_numpy(S.apply(g))
        ones=core.TTN([torch.ones((1,n,1),dtype=torch.float64) for _ in shape])
        s1=common._as_numpy(S.apply(ones))
        def project(u):
            # Eliminate the fitted scalar multiplying the all-ones tensor.
            return u-s1*((s1@u)/(s1@s1))
        sb=project(common._as_numpy(S.apply(p['b'])))
        for refine in (False,True):
            local=rounder(seed,bc)
            local.refine_capped_basis=refine
            sol={}
            for kind in ('two','one','two_svd','one_svd','mixed','projected'):
                sol[kind]=rounder(seed+1000003,xc)
                sol[kind].refine_capped_basis=kind.endswith('svd')
            timer=common._Timer()
            orth=RecentTTOrthogonalizer()
            v=first.scaled(1./stable_norm(first))
            V=[];W=[];Z=[];B=[]
            for k in range(1,41):
                assert max(v.ranks)<=bc
                V.append(v)
                terms=parts(v)
                Z.extend(terms)
                av=[act(t) for t in terms]
                B.append(project(sum(w*common._as_numpy(S.apply(t)) for t,w in zip(av,alpha))))
                W.append(sum(w*common._as_numpy(apply_operator_chain(S,p['operator_cores'],t,1)) for t,w in zip(av,alpha)))
                if k%10==0:
                    mat=np.column_stack(W)
                    first_mat=np.column_stack(B)
                    y=la.lstsq(mat,sg,lapack_driver='gelsd')[0]
                    projected=la.lstsq(first_mat,sb,lapack_driver='gelsd')[0]
                    mixed=la.lstsq(np.vstack([mat/la.norm(sg),first_mat/la.norm(sb)]),
                        np.r_[sg/la.norm(sg),sb/la.norm(sb)],lapack_driver='gelsd')[0]
                    coeff=(y[:,None]*np.array(alpha)[None,:]).ravel().tolist()
                    pre=sum(a*dense(vj) for vj,a in zip(Z,coeff))
                    def assess(name,x,coefs=y,unrounded=pre):
                        u=x-(pi@x)*one
                        data.append(dict(seed=seed,k=k,basis=bc,solution_before_center=xc,
                            refine_basis=refine,method=name,
                            sketch=la.norm(sg-mat@coefs)/la.norm(sg),
                            true=la.norm(A@(b-A@u))/la.norm(A@b),
                            error=la.norm(u-ref)/la.norm(ref),
                            reconstruction=la.norm(A@(A@(x-unrounded)))/la.norm(A@b)))
                    assess('before_round',pre)
                    for kind,rr in sol.items():
                        coeffs={'mixed':mixed,'projected':projected}.get(kind,y)
                        if kind.startswith('two') or kind in ('mixed','projected'):
                            q=rr.sum_round(V,coeffs.tolist(),eps)
                            x=rr.sum_round(parts(q),alpha,eps)
                        else:
                            x=rr.sum_round(Z,coeff,eps)
                        assert max(x.ranks)<=xc
                        exact=pre if coeffs is y else sum(a*dense(vj) for a,vj in zip((coeffs[:,None]*alpha).ravel(),Z))
                        assess(kind,dense(x),coeffs,exact)
                if k<40:
                    v,_=orth(av,V,local,eps,'pure_rr',timer,alpha)
                    assert v is not None
    with open('fixed.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    for refine in (False,True):
        for k in (20,40):
            for kind in ['before_round',*sol]:
                group=[t for t in data if t['refine_basis']==refine and t['k']==k and t['method']==kind]
                assert len(group)==3
                print('basis+',refine,k,kind,'true %.5g error %.5g rec %.5g'%tuple(
                    np.median([t[key] for t in group]) for key in ('true','error','reconstruction')))

if __name__=='__main__':
    if '--worker' in sys.argv:
        import chain_runner
        with chain_runner.torch.inference_mode():check()
    else:
        import overflow_kr_prec as prec
        from check_overflow_reconstruction import improve_forced_basis
        f=prec.build(True)['files']
        eng,=[k for k in f if k.endswith('/engine.py')]
        improve_forced_basis(f,eng)
        here=Path(__file__).resolve()
        f['toy.py']=here.with_name('check_overflow_preconditioning.py').read_text(encoding='utf8')
        f['check.py']=here.read_text(encoding='utf8')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,src in f.items():
                file=root/name
                assert root.resolve() in file.resolve().parents
                file.parent.mkdir(exist_ok=True,parents=True)
                file.write_text(src,encoding='utf8')
            subprocess.run([sys.executable,'-B','-u','check.py','--worker'],cwd=tmp,check=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
            out=prec.OUT.parent/'overflow_preconditioner_check'
            out.mkdir(exist_ok=True,parents=True)
            (out/'fixed_rank.csv').write_bytes((root/'fixed.csv').read_bytes())
