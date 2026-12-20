"""Chan free-queue group inverse as a right map for the existing TT-sDGMRES.

python -B overflow_chan.py --check --prepare
Upload Overflow_Chan_L4.ipynb to Colab, select L4 and run its only code cell.
python -B overflow_chan.py --export <executed.ipynb>
The source hashes, original model and device are checked before export.
"""
import argparse
import inspect
import json
from pathlib import Path
import overflow_kr_prec as prev
from overflow_kr import change

base = prev.base
OUT = prev.OUT.parent / 'overflow_chan_12pow7'
NB = OUT / 'Overflow_Chan_L4.ipynb'
HEADER = r"""## 溢出排队系统 $12^7$ · Chan 自由队列预条件与 TT-sDGMRES
[Chan, Iterative Methods for Overflow Queueing Models II，第 2 节](https://raymondhonfu.github.io/paper/queue2.pdf#page=3) 的独立队列算子按行生成矩阵约定转置，记为 $M$。完整的溢出算子 $A$ 与无预条件版本相同。

* 右预条件方向 $z_j=\mathrm{Round}(M^D v_j)$，初始方向 $A M^D b$ 归一化。以 $Az_j$ 构基，用实际存储的 $z_j$ 计算 $SA^2z_j$，右端 $SAb$。只对最近一个基向量正交化。重构直接用 $z_j$。
* 以 20 项指数和逼近 $M$ 非零谱上的 $1/\lambda$，扣除独立链常数模。先在小网格核对群逆，再核对实际谱区间上的标量近似误差。原文的稳态问题在此改为非齐次 Drazin 问题。
* L4、FP64、零初值、不重启、固定 480 行高斯 KR，种子 20261114。历史秩预测 TT 截断容差 $10^{-6}$。基与预条件方向秩上限 200。解预留一阶给常数校正，总秩上限 384。每 10 步及候选停止处核查真实变换残差，目标 $10^{-8}$，最多 300 步或 1000 秒净求解时间。
* 净时间含预条件器构造和应用。另列额外检查、均匀化常数校正和参考解计算，报告含校正总耗时。常数校正采用完整溢出链的平稳均值，仅在迭代结束后使用。运行说明见首行命令。
"""

def chan_map(p,cap,seed):
    # Positive least-squares exponential fit to 1/x on [0.066,27].
    # The nodes are fixed before either the CPU check or the L4 run.
    t=np.array([0.009887072118119707,0.01457206964919771,0.052590303357322954,0.07179219826324394,0.13716564566447478,0.2335627190908465,0.4125711228836637,0.6977945769155385,1.133252577712493,1.799846351364843,2.8290926959608838,4.427702107829478,6.917473324793112,10.798311363711859,16.84707095731259,26.276040532837563,41.006348433366426,64.2262701077717,101.957864405303,171.32632328197028])
    weights=[0.013587079263656154,0.017662776034902582,0.025550442520884974,0.045185937852090255,0.07265024006330657,0.13277035574851487,0.22750011656008917,0.3502245149464171,0.5339448726097779,0.8207644226970149,1.2715329073382589,1.9782969902206422,3.0829664147387024,4.805653449355067,7.489662164208597,11.680280018669936,18.29134757359686,29.076079388444068,48.60012796005908,103.49012421230336]
    n=p['shape'][0]
    dev=p['b'].device
    factors=[]; pi=[]; spectra=[]; matrices=[]
    def tensor(x): return torch.as_tensor(x,dtype=torch.float64,device=dev)
    for rate in p['A_operator'].arrivals:
        a=-np.diag(np.full(n-1,rate),1)-np.diag(np.ones(n-1),-1)
        a-=np.diag(a.sum(axis=1))
        prob=rate**np.arange(n,dtype=float)
        prob/=prob.sum()
        root=np.sqrt(prob)
        lam,u=la.eigh(root[:,None]*a/root[None,:])
        assert abs(lam[0])<1e-12 and lam[1]>0 and la.norm(prob@a)<1e-12
        lam[0]=0.
        matrices.append(a)
        pi.append(prob)
        spectra.append(lam)
        exps=((u/root[:,None])[None,:,:]*np.exp(-t[:,None]*lam)[:,None,:])@(u.T*root)
        assert np.max(abs(exps.sum(axis=2)-1))<1.e-11
        factors.append(tensor(exps))
    lo=min(z[1] for z in spectra);hi=sum(z[-1] for z in spectra)
    grid=np.geomspace(lo,hi,8193)
    err=float(np.max(np.abs(grid*(np.exp(-grid[:,None]*t)@weights)-1.)))
    assert lo>=.066 and hi<=27 and err<5.e-9,(lo,hi,err)
    stationary=core.TTN([tensor(z).reshape(1,n,1) for z in pi])
    one=core.TTN([torch.ones_like(g) for g in stationary.cores])
    rr=rounder(seed+73771,cap)
    stats=dict(terms=len(weights),spectral_interval=[float(lo),float(hi)],sampled_multiplier_error=err,
               seconds=0.,peak_rank=0,rank_cap=cap)
    def apply(v):
        tm=_stamp()
        # Every term is a product of seven local maps. Batch the TT core actions.
        cores=[torch.einsum('tij,ajb->taib',a,g).contiguous() for a,g in zip(factors,v.cores)]
        xs=[core.TTN([g[k] for g in cores]) for k in range(len(weights))]
        coeff=-math.fsum(weights)*float(core.ttn_inner(stationary,v))
        z=rr.sum_round(xs+[one],weights+[coeff],1.e-6)
        stats['seconds']+=_stamp()-tm
        stats['peak_rank']=max(stats['peak_rank'],max(z.ranks))
        return z
    if n==4 and len(matrices)==3:
        from compare_baselines import tt
        M=np.zeros((1,1));prob=np.ones(1)
        for a,mass in zip(matrices,pi):
            M=np.kron(M,np.eye(n))+np.kron(np.eye(len(M)),a)
            prob=np.kron(prob,mass)
        b=tt.to_dense(p['b'].cores).cpu().numpy().reshape(-1)
        rhs=b-prob@b
        exact=la.solve(M+prob[None,:],rhs)
        approx=tt.to_dense(apply(p['b']).cores).cpu().numpy().reshape(-1)
        error=la.norm(exact-approx)/la.norm(exact)
        assert error<2e-6,error
        print('CHAN_SMALL_GROUP_CHECK',float(error),flush=True)
    print('CHAN_FREE_MODEL',n,len(pi),lo,hi,err,flush=True)
    return apply,rr,stats

def build(small):
    obj=prev.original_build(small)
    if small: obj['config']['rank_cap']=12
    f=obj['files']
    eng,=[k for k in f if k.endswith('/engine.py')]
    def edit(a,b): change(f,eng,a,b)
    edit('class RecentTTOrthogonalizer:',inspect.getsource(chan_map)+'\nclass RecentTTOrthogonalizer:')
    edit("    final=rounder(seed+1000003,cfg['solution_cap'])","    final=rounder(seed+1000003,cfg['solution_cap']-1)\n    Z=[]")
    edit('        orth=RecentTTOrthogonalizer()',"""        pt=_stamp()
        chan,prr,ps=chan_map(p,cfg['rank_cap'],seed)
        ps['setup_seconds']=_stamp()-pt
        orth=RecentTTOrthogonalizer()""")
    edit('        basis=[g.scaled(1./gn)]',"""        first=action(chan(p['b']))
        basis=[first.scaled(1./stable_norm(first))]""")
    edit("columns.append(common._as_numpy(apply_operator_chain(S,p['operator_cores'],basis[j],2)))",
         """Z.append(chan(basis[j]))
            columns.append(common._as_numpy(apply_operator_chain(S,p['operator_cores'],Z[j],2)))""")
    edit('            av=action(basis[j])','            av=action(Z[j])')
    edit('xs=basis[:k]+','xs=Z[:k]+')
    edit('used=basis[:len(columns)]+','used=Z[:len(columns)]+')
    edit("row['basis_bytes']=sum(v.storage*8 for v in basis)","""row['basis_bytes']=sum(v.storage*8 for v in basis+Z)
        row['chan_seconds']=ps['seconds']+ps['setup_seconds']
        row['chan_rank']=ps['peak_rank']
        row['chan_forced']=prr.stats['forced_calls']""")
    edit("    summary=dict(arm=arm", """    ps['round_stats']=dict(prr.stats)
    ps['z_bytes']=sum(v.storage*8 for v in Z)
    ps['v_bytes']=sum(v.storage*8 for v in basis)
    summary=dict(chan=ps,arm=arm""")
    edit('basis_storage_bytes=sum(v.storage*8 for v in basis),',"basis_storage_bytes=ps['v_bytes']+ps['z_bytes'],")
    edit('local.stats[\'calls\']+final.stats[\'calls\']+sum(z[\'tt_rounds\'] for z in m7.logs),',
         "local.stats['calls']+final.stats['calls']+prr.stats['calls']+sum(z['tt_rounds'] for z in m7.logs),")
    w='chain_runner.py'
    change(f,w,"def tensor(p,cfg):",inspect.getsource(prev.precision_audit)+"\ndef tensor(p,cfg):")
    change(f,w,"'at_limit_calls','last_basis_rank'","'chan_seconds','chan_rank','chan_forced','at_limit_calls','last_basis_rank'")
    change(f,w,"    return dict(method='tt_sdgmres',status=status,steps=trace[-1]['step'],online=s['online_seconds'],",
           "    result=dict(method='tt_sdgmres',status=status,steps=trace[-1]['step'],online=s['online_seconds'],")
    change(f,w,"                stats=s,sketch_residual=trace[-1]['sketch_residual'])","""                stats=s,sketch_residual=trace[-1]['sketch_residual'])
    if cfg['d']>3:
        del b,y
        print('TT_END',status,result['steps'],'rho',dense,'net',result['online'],'chan',s['chan']['seconds'],flush=True)
        diag=precision_audit(p,x)
        result.update(precision=diag,preconditioner='Chan_II_free_generator_group_inverse',
            rel_error=diag['relative_error_centered'] if diag['reference_accepted'] else None,
            seconds_with_center=result['online']+diag['center_seconds'])
        assert diag['rank_centered']<=cfg['solution_cap']
        assert abs(dense-diag['centered_residual'])<5.e-10
    return result""")
    change(f,w,"assert gpu==torch.cuda.get_device_name() and cfg['rank_cap']==200","assert gpu==torch.cuda.get_device_name() and 'L4' in gpu and cfg['rank_cap']==200")
    for key,src in f.items(): compile(src,key,'exec')
    return obj

def code(small):
    import hashlib,base64,zlib
    raw=json.dumps(build(small),ensure_ascii=False,separators=(',',':')).encode()
    packed=base64.b64encode(zlib.compress(raw,9)).decode()
    src=inspect.getsource(base.run_kr).replace("any(model in gpu for model in ('A100','L4','T4'))","'L4' in gpu")
    return src+"\nrun_kr("+repr(packed)+","+repr(hashlib.sha256(raw).hexdigest())+")\n"

base.OUT,base.NB,base.HEADER,base.code=OUT,NB,HEADER,code

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--export',type=Path)
    args=parser.parse_args()
    if args.check: exec(code(True),{})
    if args.prepare:
        base.prepare()
        doc=json.loads(NB.read_text(encoding='utf8'))
        doc['metadata']['colab']['gpuType']='L4'
        NB.write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding='utf8')
    if args.export:
        base.export(args.export)
        result=json.loads((OUT/'record.json').read_text(encoding='utf8'))
        assert 'L4' in result['env']['gpu'] and result['preconditioner']=='Chan_II_free_generator_group_inverse'
        print(result['precision'])
