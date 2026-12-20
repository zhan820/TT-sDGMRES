"""Small CPU correctness check only: python -B check_overflow_tt_preconditioning.py
4**7 states, 20 directions, one-vector orthogonalization, 480 Gaussian KR rows.
No GPU jobs. Dense independent stationary vector and reference are for the tiny
grid only. All TT trials use the project's KR, history-based KRP rounder and
last-direction orthogonalizer. Time and rank cost must be tested separately.
"""
from pathlib import Path
import tempfile, sys, os, subprocess, csv


def run():
    import numpy as np
    import scipy.linalg as la
    from scipy.sparse.linalg import gmres,LinearOperator
    import chain_runner as cr
    from engine import (torch, core, rounder, common, make_bounded_sketch,
                        RecentTTOrthogonalizer, apply_operator_chain, stable_norm)
    from toy import problem,n,d,shape,N,lam
    assert (n,d,N)==(4,7,16384)
    A,b,sites=problem()
    one=np.ones(N)
    pi=one/N
    for _ in range(4000):
        step=A.T@pi
        if la.norm(step,1)<2.e-14: break
        pi-=step/sum(1+lam)
    pi/=pi.sum()
    assert la.norm(A.T@pi,1)<5.e-14 and min(pi)>0
    aug=LinearOperator(A.shape,matvec=lambda u:A@u+one*(pi@u),dtype=float)
    import inspect
    key='rtol' if 'rtol' in inspect.signature(gmres).parameters else 'tol'
    ref,info=gmres(aug,b-one*(pi@b),restart=80,**{key:1.e-12})
    assert info==0 and abs(pi@ref)<1.e-10 and la.norm(A@(b-A@ref))/la.norm(A@b)<1.e-11
    p=cr.build('overflow',n,d,'cpu')
    cr.precheck(p)
    act=p['action']
    def dense(v): return cr.tt.to_dense(v.cores).numpy()
    assert np.array_equal(b,dense(p['b']))
    g=act(p['b'])
    assert la.norm(A@b-dense(g))<1.e-11
    ones=core.TTN([torch.ones((1,n,1),dtype=torch.float64) for _ in shape])
    out=[]
    for seed in (20261114,20261115,20261116):
        S=make_bounded_sketch('ttstack_r1',shape,480,seed+31,max_workspace_bytes=64*1024**2)
        sg=common._as_numpy(S.apply(g))
        for terms in (0,3):
            mats=[(float(t*np.exp(-.05*t)),[torch.tensor(la.expm(-t*h)) for h in sites])
                  for t in np.geomspace(.045,6,terms)]
            def pre(v):
                if not terms: return v
                pieces=[core.TTN([torch.einsum('ij,ajb->aib',mat,x)
                         for mat,x in zip(ops,v.cores)]) for w,ops in mats]
                return core.ttn_linear_combination(pieces,[w for w,ops in mats])
            for cap in (32,64):
                local,final=rounder(seed,cap),rounder(seed+1000003,64)
                ortho,timer=RecentTTOrthogonalizer(),common._Timer()
                f=act(pre(p['b']))
                v=f.scaled(1./stable_norm(f))
                V,Z,W=[],[],[]
                for k in range(1,21):
                    V.append(v)
                    z=pre(v)
                    Z.append(z)
                    w=act(z)
                    W.append(common._as_numpy(apply_operator_chain(S,p['operator_cores'],w,1)))
                    if k in (10,20):
                        mat=np.column_stack(W)
                        y=la.lstsq(mat,sg,lapack_driver='gelsd')[0]
                        xt=final.sum_round(Z,y.tolist(),1.e-6)
                        x=dense(xt)
                        xc=core.ttn_axpy(xt,ones,-float(pi@x),eps=None)
                        fixed=dense(xc)
                        rho=la.norm(A@(b-A@fixed))/la.norm(A@b)
                        raw=la.norm(A@(b-A@x))/la.norm(A@b)
                        assert abs(rho-raw)<1.e-10 and abs(pi@fixed)<1.e-10
                        rel=la.norm(fixed-ref)/la.norm(ref)
                        row=dict(seed=seed,terms=terms,cap=cap,solution_cap=64,k=k,
                             true=rho,sketch=la.norm(sg-mat@y)/la.norm(sg),
                             rel_error=rel,uncorrected_error=la.norm(x-ref)/la.norm(ref),
                             constant=float(pi@x),forced_basis=local.stats['forced_calls'],
                             forced_solution=final.stats['forced_calls'],
                             peak_v=max(max(t.ranks) for t in V),peak_z=max(max(t.ranks) for t in Z),
                             solution_rank=max(xt.ranks))
                        out.append(row)
                        print('check',seed,terms,cap,k,'res %.5g err %.5g before %.5g'%(rho,rel,row['uncorrected_error']),
                              'forced',row['forced_basis'],row['forced_solution'],flush=True)
                    if k!=20:
                        v,_=ortho(w,V,local,1.e-6,'pure_rr',timer)
                        assert v is not None
    with open('tt.csv','w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--tiny-worker':
        import chain_runner
        with chain_runner.torch.inference_mode(): run()
    else:
        import overflow_kr
        files=overflow_kr.build(True)['files']
        here=Path(__file__).resolve()
        files['toy.py']=here.with_name('check_overflow_preconditioning.py').read_text(encoding='utf8')
        files['check.py']=here.read_text(encoding='utf8')
        with tempfile.TemporaryDirectory() as tmp:
            for name,src in files.items():
                path=Path(tmp)/name
                assert Path(tmp).resolve() in path.resolve().parents
                path.parent.mkdir(exist_ok=True,parents=True)
                path.write_text(src,encoding='utf8')
            subprocess.run([sys.executable,'-B','-u','check.py','--tiny-worker'],cwd=tmp,check=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            folder=overflow_kr.OUT.parent/'overflow_preconditioner_check'
            folder.mkdir(exist_ok=True,parents=True)
            (folder/'tt.csv').write_bytes((Path(tmp)/'tt.csv').read_bytes())
