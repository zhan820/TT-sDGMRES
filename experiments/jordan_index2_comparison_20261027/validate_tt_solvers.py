"""Small dense-reference checks for the generalized TT solvers (never formal data)."""
from pathlib import Path
import json
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neumann_papertruncation_20261024.shared import core, torch, np
from experiments.neumann_papertruncation_20261024.problem import apply_mpo
from experiments.neumann_dense_pair_20261026.dense_problem import tt_to_dense
from experiments.sketch_scaling_20261018.bounded_sketches import make_bounded_sketch
from experiments.jordan_index2_comparison_20261027 import full_solver, sketched_solver


def tt_from_dense(values, shape):
    work = np.asarray(values).reshape(shape)
    rank, cores = 1, []
    for n in shape[:-1]:
        u, s, vt = np.linalg.svd(work.reshape(rank*n, -1), full_matrices=False)
        rank_next = len(s)
        cores.append(torch.tensor(u.reshape(rank,n,rank_next), dtype=torch.float64))
        work = s[:,None]*vt
        rank = rank_next
    cores.append(torch.tensor(work.reshape(rank,shape[-1],1), dtype=torch.float64))
    return core.TTN(cores)


def fixture(index):
    n, d = 4, 3
    B = np.diag([0.]*index + [.4]*(n-index))
    for i in range(index-1):
        B[i,i+1] = .1
    L = np.diag([1.,2.,2.,1.])-np.diag(np.ones(n-1),1)-np.diag(np.ones(n-1),-1)
    L /= 8
    local = [B,L,L]
    mpo=[]
    for k,M in enumerate(local):
        h=torch.zeros(2,n,n,2,dtype=torch.float64)
        h[0,:,:,0]=torch.eye(n,dtype=torch.float64)
        h[1,:,:,1]=torch.eye(n,dtype=torch.float64)
        h[0,:,:,1]=torch.tensor(M)
        if k==0: h=h[:1]
        if k==d-1: h=h[:,:,:,-1:]
        mpo.append(h)
    A = np.kron(B,np.eye(n*n))+np.kron(np.eye(n),np.kron(L,np.eye(n))+np.kron(np.eye(n),L))
    rng=np.random.default_rng(36)
    reference=rng.normal(size=(n,n,n))
    # Zero mean over spatial modes removes every generalized-zero component.
    reference-=reference.mean(axis=(1,2))[:,None,None]
    reference=reference.reshape(-1)
    reference/=np.linalg.norm(reference)
    q=np.kron(np.eye(n)[index-1],np.ones(n*n)/n)
    b=A@reference+.1*q
    problem=dict(b=tt_from_dense(b,(n,)*d), operator_cores=tuple(mpo),
                 index=index, action=lambda x:apply_mpo(mpo,x))
    return problem,A,b,reference


def main():
    results=[]
    # Independent Arnoldi relation checks the rectangular chain order.
    rng=np.random.default_rng(14)
    A=rng.normal(size=(24,24))/6
    Q=np.zeros((24,10));H=np.zeros((10,9))
    Q[:,0]=rng.normal(size=24);Q[:,0]/=np.linalg.norm(Q[:,0])
    for j in range(9):
        w=A@Q[:,j]
        for i in range(j+1):
            H[i,j]=Q[:,i]@w;w-=H[i,j]*Q[:,i]
        H[j+1,j]=np.linalg.norm(w);Q[:,j+1]=w/H[j+1,j]
    for a in (1,2,3):
        k=5
        product=full_solver.hessenberg_product(H,k,a)
        error=np.linalg.norm(np.linalg.matrix_power(A,a+1)@Q[:,:k]-Q[:,:k+a+1]@product)
        assert error<2e-12,(a,error)
        results.append(dict(check='Hessenberg_power_relation',index=a,error=float(error)))
    for a in (1,2):
        p,A,b,reference=fixture(a)
        Ab=np.linalg.matrix_power(A,a)@b
        normA=np.linalg.norm(A,2)
        def error_of(x):
            v=tt_to_dense(x)
            return float(np.linalg.norm(np.linalg.matrix_power(A,a)@(b-A@v))/(normA**(a+1)*np.linalg.norm(v)+np.linalg.norm(Ab)))
        cfg=dict(maxit=40,round_eps=1e-14,update_round_eps=1e-14,rank_cap=16,basis_cap=16,
                 stop_tol=1e-13,rows=96,block_rank=4,seed=3,max_seconds=60,
                 checkpoints=list(range(1,41)),workspace_mib=256, max_basis_bytes=256*1024**2)
        sketch=make_bounded_sketch('otts',(4,)*3,96,4,block_rank=4,max_workspace_bytes=64*1024**2)
        for exponent in (1,2,3,4):
            exact=p['b']
            for _ in range(exponent):exact=p['action'](exact)
            expected=sketch.apply(exact)
            actual=sketched_solver.fused_operator_chain(sketch,p['operator_cores'],p['b'],exponent)
            relative=float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected))
            assert relative<2e-12,(exponent,relative)
            results.append(dict(check='fused_chain_vs_explicit_TT_chain',index=a,exponent=exponent,error=relative))
        for name,solver in [('full',full_solver),('sketched',sketched_solver)]:
            monitored=[]
            def monitor(x,row):
                eta=error_of(x);monitored.append(eta)
                return eta<=1e-10
            if name=='sketched':
                with tempfile.TemporaryDirectory(prefix='jordan_tt_validate_') as cache:
                    x,h,s=solver.solve(p,cfg,str(Path(cache)/'samples'),monitor=monitor)
            else:x,h,s=solver.solve(p,cfg,monitor=monitor)
            assert x is not None,s
            eta=error_of(x)
            err=float(np.linalg.norm(tt_to_dense(x)-reference))
            assert eta<=1e-10,(name,a,eta,s)
            assert err<2e-6,(name,a,err)
            assert s['transformed_index']==a
            results.append(dict(check='solver_dense_reference',method=name,index=a,eta=eta,
                                solution_error=err,status=s['status'],steps=s['iterations']))
    # An invariant one-dimensional search space can terminate before the
    # ordinary a-column warmup; H_j^(a+1) must handle this branch.
    p,A,b,_=fixture(2)
    target=np.kron(np.eye(4)[2],np.ones(16)/4)
    q=np.kron(np.eye(4)[1],np.ones(16)/4)
    b=A@target+.1*q
    p['b']=tt_from_dense(b,(4,4,4))
    x,h,s=full_solver.solve(p,dict(maxit=5,round_eps=1e-14,update_round_eps=1e-14,
        rank_cap=16,stop_tol=1e-12,max_seconds=10,workspace_mib=128,
        breakdown_relative_tolerance=1e-12))
    err=float(np.linalg.norm(tt_to_dense(x)-target))
    assert s['completed_arnoldi_steps']==1 and err<1e-11,(s,err)
    results.append(dict(check='early_invariant_breakdown_index2',steps=s['iterations'],solution_error=err))
    report=dict(passed=True,tests=results)
    (Path(__file__).parent/'tt_solver_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
