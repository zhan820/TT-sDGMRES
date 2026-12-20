"""Small CPU rank diagnostic, not a full size benchmark.

Run python -B overflow_rank_design.py from this directory.  With seven queues
and only 4 states per queue, compare the reference serial network, rerouting
probabilities, and a common-input network with parallel upstream service.
Use the project's deterministic TT-DGMRES, 20 correction directions, no restart.
Add --long to repeat at up to 50 directions on the same small grid.
Use --report for both small runs and the rank figure and CSV.
Every run measures the last-queue-full indicator.  Results are printed as JSON.
No stationary distribution, precomputed solution or aggregate basis is used.
"""
import sys
from pathlib import Path
from unittest.mock import patch
import json
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.drazin_correctness import solvers, tt_ops as tt
from experiments.overflow_queue_sketch_20261028.problem import operator_cores

DT = torch.float64


def rates(n, pooled, theta):
    external = torch.linspace(1.2, .7, 7, dtype=DT).tolist()
    if pooled:
        external = [sum(external[:-1])] + [0.] * 5 + external[-1:]
    service = torch.ones((7, n), dtype=DT)
    service[:, 0] = 0.
    if pooled:
        service[:-1] = torch.arange(n, dtype=DT) / (n-1)
    return external, service, [theta]*6 + [0.]


def network(n, pooled, theta):
    """MPO for A=-Q. Only local service diagonals differ from the base constructor."""
    ext, mu, transfer = rates(n, pooled, theta)
    cores = list(operator_cores(n, ext, [1.]*7, transfer))
    if pooled:
        # First core has the overall minus sign. The last queue has unit service.
        h = torch.diag(torch.ones(n-1, dtype=DT), -1)-torch.diag(
            torch.tensor([0.]+[1.]*(n-1),dtype=DT))
        for i in range(6):
            cores[i][0,:,:,2].add_((mu[i]-1.)[:,None]*h,alpha=-1. if i==0 else 1.)
    b = [torch.ones((1,n,1),dtype=DT) for _ in range(7)]
    b[-1][0,:-1,0] = 0.
    return cores,b


class Stencil:
    """Independent vector action from transition rates. Small diagnostic only."""
    dtype = DT
    def __init__(self,n,pooled,theta):
        self.n=n
        self.params = rates(n,pooled,theta)

    def __matmul__(self,x):
        n=self.n
        ext,mu,transfer=self.params
        X=x.reshape([n]*7)
        y=torch.zeros_like(X)
        incoming=torch.zeros_like(X)
        for i in range(7):
            incoming.add_(ext[i])
            z,v,r=[u.movedim(i,0) for u in (X,y,incoming)]
            diff=z[:-1]-z[1:]
            v[:-1]+=r[:-1]*diff
            v[1:]-=mu[i,1:].reshape([-1]+[1]*6)*diff
            r[:-1].zero_()
            r[-1]*=transfer[i]
        return y.reshape(-1)


def check_aggregation(op):
    n=op.n
    c=n-1
    lam,_,_=op.params
    table=torch.randn(6*c+1,n,dtype=DT)
    s=torch.zeros([n]*6,dtype=torch.long)
    for j in range(6):
        s+=torch.arange(n).view([1]*j+[n]+[1]*(5-j))
    t=table
    out=torch.zeros_like(t)
    out[:-1]+=lam[0]*(t[:-1]-t[1:])
    out[1:]+=torch.arange(1,6*c+1,dtype=DT)[:,None]/c*(t[1:]-t[:-1])
    out[:,:-1]+=lam[-1]*(t[:,:-1]-t[:,1:])
    out[-1,:-1]+=lam[0]*(t[-1,:-1]-t[-1,1:])
    out[:,1:]+=t[:,1:]-t[:,:-1]
    assert torch.allclose(op@t[s].flatten(),out[s].flatten(),atol=1.e-12,rtol=1.e-12)


@torch.inference_mode()
def diagnose(theta=1.,pooled=False,eps=1.e-6,m=20):
    n=4
    if m not in (20,50):
        raise ValueError('Small diagnostic supports only 20 or 50 corrections')
    op=Stencil(n,pooled,theta)
    mpo,bt=network(n,pooled,theta)
    test=[torch.randn(1,n,1,dtype=DT) for _ in range(7)]
    reference=op@tt.to_dense(test)
    error=float(torch.linalg.vector_norm(reference-tt.to_dense(tt.matvec(mpo,test)))/torch.linalg.vector_norm(reference))
    assert error < 1.e-12 and not (op@torch.ones(n**7,dtype=DT)).any()
    if pooled: check_aggregation(op)
    ranks=[]
    multiply=tt.matvec
    def observe(A,v):
        ranks.append([int(g.shape[-1]) for g in v[:-1]])
        return multiply(A,v)
    b=tt.to_dense(bt)
    settings=dict(m=m,max_cycles=1,tol=1.e-8,eps_initial=1.e-13,eps_basis=eps,eps_solution=eps)
    with patch.object(tt,'matvec',observe):
        result=solvers.solve('tt_dgmres',op,mpo,b,bt,1,settings)
    k=result['metrics']['total_correction_directions']
    assert len(ranks)==result['iterations'] and k<=m
    ranks=ranks[:k]
    rv=[max(v) for v in ranks]
    x=result['solution_dense']
    residual=float(torch.linalg.vector_norm(op@(b-op@x))/torch.linalg.vector_norm(op@b))
    assert abs(residual-result['true_relative_residual'])<1.e-12
    return dict(case='pooled' if pooled else 'serial',theta=theta,n=n,d=7,k=k,eps=eps,
                peak=max(rv),mean=sum(rv)/len(rv),peak_by_bond=list(map(max,zip(*ranks))),
                final_iterate_rank=tt.max_rank(result['solution_tt']),
                true_transformed_residual=residual,mpo_error=error,vector_ranks=rv,
                model_residual=result['history'][-1]['model_relative_residual'],
                breakdown=result['history'][-1]['breakdown'],status=result['status'])


def run(limit):
    torch.manual_seed(404)
    return [diagnose(prob,m=limit) for prob in (1.,.5,.2,.05,0.)]+[diagnose(pooled=True,m=limit)]


def report(short,long):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=Path(__file__).resolve().parents[2]/'output/experiments/tt_m7_comparison_20261114/overflow_rank_check'
    folder.mkdir(exist_ok=True,parents=True)
    assert len(short)==len(long)==6
    for a,b in zip(short,long):
        assert a['vector_ranks']==b['vector_ranks'][:a['k']]
        assert (a['case'],a['theta'])==(b['case'],b['theta'])
    cols=['case','theta','n','d','eps','k','mean','peak','final_iterate_rank','true_transformed_residual','mpo_error']
    with (folder/'summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['budget']+cols+['v'+str(i) for i in range(1,51)])
        for steps,records in [(20,short),(50,long)]:
            for r in records:
                w.writerow([steps]+[r[c] for c in cols]+r['vector_ranks']+['']*(50-r['k']))
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(8,4.1))
    fig.subplots_adjust(left=.106,right=.97,top=.79,bottom=.16)
    styles=[('#222222','-','o'),('#757575','--','v'),('#a74e00','-.','s'),
            ('#3169a1','--','D'),('#728095',':','x'),('#006757','-','^')]
    for i,r in enumerate(long):
        if r['theta']==0: continue  # independent reference stops at k=3
        v=r['vector_ranks']
        color,ls,marker=styles[i]
        label=('原模型' if i==0 else '逐站转移 '+str(int(100*r['theta']))+'%') if i<5 else '共用到达流、并行服务'
        ax.plot(range(1,len(v)+1),v,color=color,lw=1.8,ls=ls,marker=marker,ms=4,
                mfc='white',markevery=(i,7),label=label)
    ax.set(xlim=(0,51),ylim=(0,69),xticks=[1,10,20,30,40,50],yticks=[0,16,32,48,64],
           xlabel='修正方向序号',ylabel='基向量的最大内部 TT 秩')
    ax.grid(axis='y',color='.86',lw=.6)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=3,frameon=False,columnspacing=1.5)
    for ext in ['png','pdf']:
        fig.savefig(folder/('rank.'+ext),dpi=185,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    torch.set_num_threads(1)
    if '--report' in sys.argv:
        report(run(20),run(50))
    else:
        for record in run(50 if '--long' in sys.argv else 20):
            print(json.dumps(record),flush=True)
