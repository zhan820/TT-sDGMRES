"""One right-preconditioned overflow run, verified independently by uniformization.
python -B overflow_kr_prec.py --check --prepare
Run the notebook's single code cell on Colab. To validate/export the executed
notebook: python -B overflow_kr_prec.py --export path/to/Overflow_KR_prec.ipynb
"""
from pathlib import Path
import argparse, inspect, json
import overflow_kr as base
from overflow_kr import change

OUT=base.OUT.parent/'overflow_kr_preconditioned_12pow7'
NB=OUT/'Overflow_KR_prec.ipynb'
HEADER=r"""## 溢出排队模型 $12^7$ · 三项指数和右预条件 TT-sDGMRES
运行下方唯一的代码单元，先核对 GPU、算子和 KR 草图。求解阶段只运行此版本。

* 双精度，零初值，不重启，固定 480 行按行高斯 KR，窗口 $\ell=1$，种子 20261114。最多 300 步或 1000 秒。每 10 步、草图残差达标或终止时重构，两种相对变换残差均达到 $10^{-8}$ 才判为收敛。
* 用独立队列的局部算子 $L_i$ 构造 $M=\sum_{t\in\{0.045,\sqrt{0.27},6\}}t e^{-0.05t}\bigotimes_i e^{-tL_i}$。初始方向为 $AMb/\|AMb\|$，用 $AMv_j$ 生成基，最小二乘列为 $SA^2Mv_j$，右端项为 $SAb$。
* 仅保存 $v_j$，利用线性性先合并基向量，再施加 $M$。历史秩预测随机截断，容差 $10^{-6}$，基秩上限 200。解重构预留一阶秩给常数校正，总秩不超过 384。
* 求解结束后，独立用转移算子 $P=I-A/13.65$ 计算平稳均值并校正常数分量。另从 $b$ 出发用均匀化级数构造数值参考解。稠密复核不参与建基、系数选择或停机判断，单列校正时间和参考解时间。
"""

def make_preconditioner(p):
    sites=[]
    n=p['shape'][0]
    for rate in p['A_operator'].arrivals:
        a=-np.diag(np.full(n-1,rate),1)-np.diag(np.ones(n-1),-1)
        sites.append(a-np.diag(a.sum(axis=1)))
    nodes=np.geomspace(.045,6.,3)
    alpha=[float(t*np.exp(-.05*t)) for t in nodes]
    matrices=[[torch.as_tensor(la.expm(-t*a),device=p['b'].device) for a in sites] for t in nodes]
    def parts(v):
        return [core.TTN([torch.einsum('ij,ajb->aib',a,g).contiguous()
                           for a,g in zip(mats,v.cores)]) for mats in matrices]
    return alpha,parts


def normsq_sum(terms,weights):
    return math.fsum((2 if j!=i else 1)*weights[i]*weights[j]*core.ttn_inner(x,terms[j])
                     for i,x in enumerate(terms) for j in range(i+1))


def precision_audit(p,x):
    from fast_stencil import make_matvec
    op=p['A_operator']
    norm=torch.linalg.vector_norm
    b=tt.to_dense(p['b'].cores).contiguous()
    rate=sum(op.arrivals)+op.d
    mv=make_matvec(op,b)
    y=tt.to_dense(x.cores).contiguous()
    f=op@b
    den=norm(f)
    err=float(norm(mv(y)-(op@y))/norm(op@y))
    assert err<1.e-10,err
    del f
    def project(v,acc=None):
        z=v.clone()
        for j in range(1,16001):
            if acc is not None: acc.add_(z,alpha=1./rate)
            z.add_(mv(z),alpha=-1./rate)
            if j%128==0:
                lo,hi=map(float,torch.aminmax(z))
                if j%1024==0 or hi-lo<=1.e-12:
                    print('CHECK_MEAN' if acc is None else 'CHECK_REF',j,'spread',hi-lo,flush=True)
                if hi-lo<=1.e-12: break
        return (hi+lo)/2,j,hi-lo
    tic=_stamp()
    shift,k,dy=project(y)
    one=core.TTN([torch.ones((1,n,1),dtype=b.dtype,device=b.device) for n in p['shape']])
    fixed=core.ttn_axpy(x,one,-shift,eps=None)
    elapsed=_stamp()-tic
    tic=_stamp()
    yc=tt.to_dense(fixed.cores)
    centered=float(norm(op@(b-op@yc))/den)
    ref=torch.zeros_like(b)
    mean,m,db=project(b,ref)
    ref.sub_(m*mean/rate)
    res=b-op@ref
    ref_rho=float(norm(op@res)/den)
    ref_eq=float(norm(res-mean)/norm(b-mean))
    eq=float(norm(b-mean-op@yc)/norm(b-mean))
    raw=float(norm(y-ref)/norm(ref))
    rel=float(norm(yc-ref)/norm(ref))
    data=dict(rate=rate,mean_rhs=mean,rhs_spread=db,reference_steps=m,
        ref_residual=ref_rho,ref_projected_residual=ref_eq,relative_error_raw=raw,
        relative_error_centered=rel,centered_residual=centered,projected_residual=eq,
        constant_subtracted=shift,shift_spread=dy,shift_steps=k,rank_centered=max(fixed.ranks),
        stencil_check=err,center_seconds=elapsed,reference_seconds=_stamp()-tic,
        reference_accepted=bool(max(db,dy)<1.e-10 and max(ref_rho,ref_eq)<1.e-8))
    if b.numel()<=1024:
        # Independent bordered solve of the tiny grid, without the uniformization series.
        I=torch.eye(b.numel(),device=b.device,dtype=b.dtype)
        A=torch.stack([op@row for row in I],dim=1)
        pi=torch.linalg.solve(A.T+torch.ones_like(A),torch.ones_like(b))
        direct=torch.linalg.solve(A+pi[None,:],b-pi@b)
        data['tiny_ref_check']=float(norm(ref-direct)/norm(direct))
        data['tiny_shift_check']=abs(float(pi@y)-shift)
        assert max(data['tiny_ref_check'],data['tiny_shift_check'])<1.e-9,data
    print('PREC_AUDIT',data,flush=True)
    return data


def build(small):
    obj=original_build(small)
    if small: obj['config']['rank_cap']=12
    f=obj['files']
    eng,=[k for k in f if k.endswith('/engine.py')]
    def edit(a,b): change(f,eng,a,b)
    edit('class RecentTTOrthogonalizer:', inspect.getsource(make_preconditioner)+'\n'+inspect.getsource(normsq_sum)+'\nclass RecentTTOrthogonalizer:')
    edit('def __call__(self, av, basis, rounder, eps, style, timer):','def __call__(self, av, basis, rounder, eps, style, timer, alpha):')
    edit("h = timer.call('inner', core.ttn_inner, v, av) / v_sq","h = math.fsum(w*timer.call('inner',core.ttn_inner,v,t) for t,w in zip(av,alpha))/v_sq")
    edit("av_sq = timer.call('inner', core.ttn_inner, av, av)","av_sq = timer.call('inner',normsq_sum,av,alpha)")
    edit("rounder.sum_round, [av, v], [1., -h], eps","rounder.sum_round, av+[v], alpha+[-h], eps")
    edit("    final=rounder(seed+1000003,cfg['solution_cap'])","""    final=rounder(seed+1000003,cfg['solution_cap']-1)
    def reconstruct(vs,weights):
        q=final.sum_round(vs,weights,cfg['solution_eps'])
        return final.sum_round(parts(q),alpha,cfg['solution_eps'])""")
    edit("        orth=RecentTTOrthogonalizer()","        alpha,parts=make_preconditioner(p)\n        orth=RecentTTOrthogonalizer()")
    edit("        basis=[g.scaled(1./gn)]","        first=exact_sum([action(t) for t in parts(p['b'])],alpha)\n        basis=[first.scaled(1./stable_norm(first))]")
    edit("""            columns.append(common._as_numpy(apply_operator_chain(S,p['operator_cores'],basis[j],2)))
            fused_layers+=2""","""            av=[action(t) for t in parts(basis[j])]
            columns.append(sum(w*common._as_numpy(apply_operator_chain(S,p['operator_cores'],t,1))
                               for t,w in zip(av,alpha)))
            fused_layers+=len(av)""")
    edit("x=final.sum_round(xs,weights,cfg['solution_eps'])","x=reconstruct(xs,weights)")
    edit("x=final.sum_round(used,weights,cfg['solution_eps'])","x=reconstruct(used,weights)")
    edit("""            av=action(basis[j])
            vi,wn=orth(av,basis,local,cfg['round_eps'],'pure_rr',timer)""","""            vi,wn=orth(av,basis,local,cfg['round_eps'],'pure_rr',timer,alpha)""")
    edit("""                f=exact_sum([av]+[basis[i] for i in info['selected_indices']]+[vi],
                            [1.]+[-v for v in info['selected_coefficients']]+[-wn])
                defect=stable_norm(f)/max(stable_norm(av),1e-300)""","""                f=av+[basis[j],vi]
                coeffs=alpha+[-info['selected_coefficients'][0],-wn]
                defect=math.sqrt(max(normsq_sum(f,coeffs),0.)/max(normsq_sum(av,alpha),1.e-300))""")
    w="chain_runner.py"
    change(f,w,"def tensor(p,cfg):",inspect.getsource(precision_audit)+"\ndef tensor(p,cfg):")
    change(f,w,"    return dict(method='tt_sdgmres',status=status,steps=trace[-1]['step'],online=s['online_seconds'],","""    result=dict(method='tt_sdgmres',status=status,steps=trace[-1]['step'],online=s['online_seconds'],""")
    change(f,w,"                stats=s,sketch_residual=trace[-1]['sketch_residual'])","""                stats=s,sketch_residual=trace[-1]['sketch_residual'])
    if cfg['d']>3:
        del b,y
        print('TT_END',status,'step',result['steps'],'residual',dense,'seconds',result['online'],flush=True)
        diagnostic=precision_audit(p,x)
        result.update(precision=diagnostic,preconditioner='three_term_right_exp_sum',
            rel_error=diagnostic['relative_error_centered'] if diagnostic['reference_accepted'] else None,
            seconds_with_center=result['online']+diagnostic['center_seconds'])
        assert diagnostic['rank_centered']<=cfg['solution_cap']
        assert abs(dense-diagnostic['centered_residual'])<5.e-10
    return result""")
    for k,s in f.items(): compile(s,k,'exec')
    return obj


# Reuse the baseline's packaging, GPU check, output integrity checks and data export.
original_build=base.build
base.OUT,base.NB,base.HEADER,base.build=OUT,NB,HEADER,build
def export(path):
    base.export(path)
    r=json.loads((OUT/'record.json').read_text(encoding='utf8'))
    assert r['preconditioner']=='three_term_right_exp_sum'
    print(r['precision'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--export',type=Path)
    args=parser.parse_args()
    if args.check: exec(base.code(True),{})
    if args.prepare: base.prepare()
    if args.export: export(args.export)
