"""Single augmented overflow TT-sDGMRES test with a rank-preserving basis refinement.
python -B overflow_kr_augmented.py --check --prepare
Run the notebook's only code cell in Colab, then validate and extract results
with python -B overflow_kr_augmented.py --export path/to/Overflow_KR_augmented.ipynb.
"""
from pathlib import Path
import argparse,inspect,json
import overflow_kr_prec as prec
from overflow_kr_prec import base,change
from check_overflow_reconstruction import improve_forced_basis

OUT=prec.OUT.parent/'overflow_kr_augmented_12pow7'
NB=OUT/'Overflow_KR_augmented.ipynb'
HEADER=r"""## 溢出排队模型 $12^7$ · 零空间增广与构基截断优化
运行下方唯一单元。核对 GPU，检查 KR 草图、算子和投影，再运行一组双精度实验。

* 三项指数和右预条件 $M$，零初值，不重启，480 行固定高斯 KR 草图，窗口 $\ell=1$，种子 20261114。初始方向为 $AMb/\|AMb\|$，以 $AMv_j$ 生成新方向。
* 令 $s=S\mathbf 1$，将 $Sb$ 和每列 $SAMv_j$ 在 $s$ 的正交补上投影后求最小二乘解，等价于联合拟合 $y,c$ 使 $\|Sb-SAMV_ky-cs\|_2$ 最小。保留 $SA^2MV_k$ 检查原有草图残差。
* 历史秩预测随机截断，容差 $10^{-6}$。仅构基时，在秩达上限且检验失败的切口额外采样至多 40 列，用小 SVD 选取 200 个方向。与此前相同，先合并基向量，再施加预条件。重构秩至多 383，常数校正后至多 384。
* 每 10 步或触发停机检查时计算真实相对变换残差。原有草图相对变换残差和真实值都不超过 $10^{-8}$ 才判收敛。最多 300 步或 1000 秒求解时间。
* 求解后均匀化求平稳分布 $\pi$，用 $x-\mathbf 1(\pi^\top x)$ 校正。正向均匀化级数独立求 Drazin 数值参考解，复核每个检查点。平稳分布计算和校正、参考解及额外复核分别计时，不用参考解选择系数或决定停机。
"""

def audit_trajectory(p,x,trace):
    from fast_stencil import make_matvec
    op=p['A_operator']
    norm=torch.linalg.vector_norm
    b=tt.to_dense(p['b'].cores).contiguous()
    rate=sum(op.arrivals)+op.d
    mv=make_matvec(op,b)
    y=tt.to_dense(x.cores).contiguous()
    den=norm(op@b)
    err=float(norm(mv(y)-(op@y))/norm(op@y))
    assert err<1.e-10,err
    if b.numel()<=1024:
        eye=torch.eye(b.numel(),device=b.device,dtype=b.dtype)
        A=torch.stack([op@row for row in eye],dim=1)
        adj=lambda u:A.T@u
    else:
        adj=make_matvec(op,b,adjoint=True)
    # Stencil cross-check at the boundaries. The reference does not use the TT MPO.
    u=torch.zeros_like(b)
    u[::max(1,b.numel()//2917)]=1.
    u[-1]=2.
    tmp=adj(u)
    dual=abs(float(tmp@y-u@(op@y)))/max(float(norm(tmp)*norm(y)),1.e-16)
    assert dual<1.e-11 and abs(float(tmp.sum()))<1.e-8,dual
    del u,tmp
    tic=_stamp()
    pi=torch.full_like(b,1./b.numel())
    for k in range(1,16001):
        d=adj(pi)
        if k%128==0:
            stationarity=float(norm(d,ord=1))
            if k%1024==0 or stationarity<=2.e-14:
                print('CHECK_PI',k,'l1',stationarity,flush=True)
            if stationarity<=2.e-14:break
        pi.add_(d,alpha=-1./rate)
    del d
    pi.div_(pi.sum())
    stationarity=float(norm(adj(pi),ord=1))
    shift=float(pi@y)
    one=core.TTN([torch.ones((1,n,1),dtype=b.dtype,device=b.device) for n in p['shape']])
    fixed=core.ttn_axpy(x,one,-shift,eps=None)
    elapsed=_stamp()-tic
    tic=_stamp()
    yc=tt.to_dense(fixed.cores)
    centered=float(norm(op@(b-op@yc))/den)
    ref=torch.zeros_like(b)
    z=b.clone()
    for m in range(1,16001):
        ref.add_(z,alpha=1./rate)
        z.add_(mv(z),alpha=-1./rate)
        if m%128==0:
            lo,hi=map(float,torch.aminmax(z))
            if m%1024==0 or hi-lo<=1.e-12:
                print('CHECK_REF',m,'spread',hi-lo,flush=True)
            if hi-lo<=1.e-12:break
    mean=(lo+hi)/2
    ref.sub_(m*mean/rate)
    del z
    res=b-op@ref
    ref_rho=float(norm(op@res)/den)
    ref_eq=float(norm(res-mean)/norm(b-mean))
    eq=float(norm(b-mean-op@yc)/norm(b-mean))
    refnorm=norm(ref)
    raw=float(norm(y-ref)/refnorm)
    rel=float(norm(yc-ref)/refnorm)
    data=dict(rate=rate,mean_rhs=mean,rhs_spread=hi-lo,reference_steps=m,
        ref_residual=ref_rho,ref_projected_residual=ref_eq,relative_error_raw=raw,
        relative_error_centered=rel,centered_residual=centered,projected_residual=eq,
        constant_subtracted=shift,shift_steps=k,rank_centered=max(fixed.ranks),
        pi_defect_l1=stationarity,pi_min=float(pi.min()),ref_pi_mean=float(pi@ref),
        rhs_mean_difference=abs(float(pi@b)-mean),fixed_pi_mean=float(pi@yc),
        stencil_check=err,adjoint_check=dual,center_seconds=elapsed,reference_seconds=_stamp()-tic)
    data['reference_accepted']=bool(hi-lo<1.e-10 and stationarity<1.e-11 and data['pi_min']>=0
        and max(ref_rho,ref_eq,abs(data['ref_pi_mean']),data['rhs_mean_difference'],abs(data['fixed_pi_mean']))<1.e-8)
    if b.numel()<=1024:
        direct_pi=torch.linalg.solve(A.T+torch.ones_like(A),torch.ones_like(b))
        direct=torch.linalg.solve(A+direct_pi[None,:],b-direct_pi@b)
        data['tiny_ref_check']=float(norm(ref-direct)/norm(direct))
        data['tiny_pi_check']=float(norm(pi-direct_pi,ord=1))
        assert max(data['tiny_ref_check'],data['tiny_pi_check'])<1.e-9,data
    del res,y,yc
    print('PREC_AUDIT',data,flush=True)
    tic=_stamp()
    assert len(trace)==len(p['candidates'])
    for row,(j,_,gs) in zip(trace,p['candidates']):
        assert j==row['step']
        val=tt.to_dense([torch.as_tensor(t,device=b.device) for t in gs]).contiguous()
        bias=float(pi@val)
        rr=float(norm(mv(b-mv(val)))/den)
        assert abs(rr-row['residual'])<5.e-10,(j,rr,row['residual'])
        row.update(dense_check=rr,relative_error_raw=float(norm(val-ref)/refnorm),
            relative_error_centered=float(norm((val-bias)-ref)/refnorm),constant_subtracted=bias)
        del val
    data['trajectory_seconds']=_stamp()-tic
    assert abs(trace[-1]['relative_error_centered']-rel)<1.e-10
    best=min(trace,key=lambda r:r['relative_error_centered'])
    print('ACCURACY_FINAL',rel,'BEST_STEP',best['step'],'BEST_ERROR',best['relative_error_centered'],
          'VERIFIED',data['reference_accepted'],flush=True)
    return data


def build(small):
    obj=prec.build(small)
    f=obj['files']
    eng,=[k for k in f if k.endswith('/engine.py')]
    improve_forced_basis(f,eng)
    rr,=[k for k in f if k.endswith('/random_round.py')]
    change(f,rr,'extra = min(16, z.shape[0]-cap','extra = min(40, z.shape[0]-cap')
    change(f,rr,"                            train2 = torch.cat((sample, fresh[:, :extra]), dim=1)","""                            train2 = torch.cat((sample, fresh[:, :extra]), dim=1)
                            assert train2.shape[1]==cap+extra
                            st=self.stats
                            st['largest_trial']=max(st.get('largest_trial',0),train2.shape[1])
                            cts=st.setdefault('refined_by_split',{})
                            cts[str(k+1)]=cts.get(str(k+1),0)+1""")
    def edit(a,b):change(f,eng,a,b)
    edit("        saved[:]=[(k,event,[g.detach().cpu().numpy().copy() for g in xx.cores])]",
         "        saved.append((k,event,[g.detach().cpu().numpy().copy() for g in xx.cores]))")
    edit("    summary['_solution']=x","    p['candidates']=saved\n    summary['_solution']=x")
    edit("        x=p['b'].scaled(0.)","""        ones=core.TTN([torch.ones((1,n,1),device=p['b'].device,dtype=p['b'].dtype) for n in p['shape']])
        s1=common._as_numpy(S.apply(ones))
        sb=common._as_numpy(S.apply(p['b']))
        def project(z):
            return z-s1*((s1@z)/(s1@s1))
        rhs=project(sb)
        denom=la.norm(rhs)
        assert denom>0.
        aug_columns=[]; raw_columns=[]
        aug_residual=1.
        fit_c=float(s1@sb/(s1@s1))
        x=p['b'].scaled(0.)""")
    edit("        metrics = dict(true_transformed_residual=rel)","""        metrics = dict(true_transformed_residual=rel,augmented_sketch=aug_residual,
                       fitted_constant=fit_c,refinements=local.stats.get('refinements',0))""")
    edit("            y,_,ls_rank,svs=la.lstsq(W,sg,cond=None,check_finite=False,lapack_driver='gelsd')","""            raw=sum(w*common._as_numpy(S.apply(t)) for t,w in zip(av,alpha))
            raw_columns.append(raw)
            aug_columns.append(project(raw))
            projected=np.column_stack(aug_columns)
            y,_,ls_rank,svs=la.lstsq(projected,rhs,cond=None,check_finite=False,lapack_driver='gelsd')
            aug_residual=float(la.norm(projected@y-rhs)/denom)
            raw_mat=np.column_stack(raw_columns)
            fit_c=float(s1@(sb-raw_mat@y)/(s1@s1))
            if cfg['N']<=1024:
                direct=np.column_stack([raw_mat,s1])
                full=la.lstsq(direct,sb,lapack_driver='gelsd')[0]
                diff=abs(la.norm(direct@full-sb)-la.norm(raw_mat@y+fit_c*s1-sb))/la.norm(sb)
                assert diff<1.e-10,diff
                if k==cfg['maxit']:print('AUG_CHECK',diff,flush=True)""")
    edit("'rank',row['basis_rank'],'sec'", "'aug',format(aug_residual,'.4g'),'svd',row['refinements'],'rank',row['basis_rank'],'sec'")
    w='chain_runner.py'
    change(f,w,"    precheck(warm)","""    precheck(warm)
    if not small:
        from fast_stencil import make_matvec
        probe=tt.to_dense(warm['b'].cores)
        eye=torch.eye(64,dtype=probe.dtype,device=probe.device)
        op=warm['A_operator']
        dense=torch.stack([op@row for row in eye],dim=1)
        adj=make_matvec(op,probe,adjoint=True)
        err=float((torch.stack([adj(row) for row in eye],dim=1)-dense.T).abs().max())
        assert err<1.e-12,err
        print('ADJOINT_CHECK',err,flush=True)""")
    change(f,w,inspect.getsource(prec.precision_audit),inspect.getsource(audit_trajectory))
    change(f,w,"        diagnostic=precision_audit(p,x)","""        diagnostic=audit_trajectory(p,x,trace)
        result.update(objective='projected_constant',oversampling_cap=40,
                      terminal_stationary_correction='uniformized transpose',solution_rounds_per_check=2)""")
    change(f,w,"    residual=trace[-1]['residual']","""    for row,sample in zip(trace,hist):
        for key in ('fitted_constant','augmented_sketch','refinements'):
            row[key]=sample[key]
    residual=trace[-1]['residual']""")
    a='fast_stencil.py'
    change(f,a,"OVERFLOW: tl.constexpr, BLOCK: tl.constexpr","OVERFLOW: tl.constexpr, ADJOINT: tl.constexpr, BLOCK: tl.constexpr")
    change(f,a,"                total += rate * (center - right) + tl.load(Down + j*SIDE + 1) * (center - left)","""                service = tl.load(Down + j*SIDE + 1)
                if ADJOINT:
                    total += tl.where(coord < SIDE-1, rate*center-service*right, 0.0)
                    total += tl.where(coord > 0, service*center-rate*left, 0.0)
                else:
                    total += rate*(center-right)+service*(center-left)""")
    change(f,a,"def make_matvec(operator, like):","""def make_matvec(operator, like, adjoint=False):
    if adjoint: assert operator.name=='overflow' and like.device.type=='cuda'""")
    change(f,a,"operator.name == 'overflow', block,","operator.name == 'overflow', adjoint, block,")
    for k,s in f.items():compile(s,k,'exec')
    return obj

base.OUT,base.NB,base.HEADER,base.build=OUT,NB,HEADER,build

def export(path):
    base.export(path)
    r=json.loads((OUT/'record.json').read_text(encoding='utf8'))
    assert r['objective']=='projected_constant' and r['oversampling_cap']==40
    assert r['precision']['reference_accepted']
    assert r['stats']['local_round_stats']['largest_trial']<=240 and r['stats']['local_round_stats']['refinements']>0
    assert r['precision']['rank_centered']<=384
    print('Best solution',min(r['trace'],key=lambda t:t['relative_error_centered']))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--export',type=Path)
    args=parser.parse_args()
    if args.check:exec(base.code(True),{})
    if args.prepare:base.prepare()
    if args.export:export(args.export)
