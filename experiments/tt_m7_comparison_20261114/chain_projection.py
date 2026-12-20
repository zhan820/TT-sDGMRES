"""Compare full and tensor Krylov projected TT-sDGMRES for two coupled generators.

Use --check locally. --prepare appends the run cell to the shared notebook.
Run just that cell in Colab. --export [notebook] verifies and extracts the results.
"""
import base64
import inspect
import json
from pathlib import Path
import zlib
import chain_rows as rows
from chain_rows import NB, change, digest, packed, save

CELL='chains-project-12pow7'
OUT=rows.OUT.parent/'chains_projection_12pow7'
ARMS=('base','p5','p8','p11','x5','x11')
HEADER=r"""## 七维马尔可夫链与溢出排队的张量积投影

只运行下方单元。比较原 TT-sDGMRES、普通张量 Krylov 投影（p5、p8、p11）及扩展投影（x5、x11）。数字是每维保留的方向数。依据 Kressner 和 Tobler 的 *Krylov subspace methods for linear systems with tensor product structure*，算法 2 和第 6 节（报告页 11、19–20），将局部空间用于含耦合项的奇异算子。

各维从常数向量和满状态向量 $e_{12}$ 出发。普通投影用局部负生成矩阵 $-L_i$ 的幂。扩展投影宽度 $2h+1$，保留常数及 $e_{12},\ldots,(-L_i)^{h-1}e_{12}$，另加 $h$ 个逆方向。仅为构造逆方向，将局部矩阵改为 $-L_i+\mathbf 1\mathbf 1^T/12$。令 $U=\bigotimes_i U_i$，对含耦合项的完整 MPO 逐核计算 $H=U^TAU$ 和 $c=U^Tb$。使用固定投影空间，在压缩坐标中用 TT-sDGMRES 最小化 $\|SHc-SH^2 V_k y\|_2$。重构 $x_k=U z_k$ 后，始终按原问题计算 $\|A(b-Ax_k)\|_2/\|Ab\|_2$。

同一 GPU、FP64、零初值、不重启。主、辅助 TTStack 各 480 行，块秩参数为 8，q=4，历史秩预测随机 KRP 截断，秩上限 200，超限继续。马尔可夫链与排队的 TT 容差依次为 $10^{-8}$ 和 $10^{-6}$。固定问题种子 20261121 和算法种子 20261114。草图按各自维度从相同种子生成。每 10 步、草图达标或到达上限时检验原残差。草图和原残差均不超过 $10^{-8}$ 才判定收敛。每组至多 300 步或净时间 1000 秒。计入建基、投影、求解、提升和检验，独立终值复算、预热及附加诊断单列。"""


def payload(small=False):
    obj=rows.payload(small)
    if small:
        obj['config'].update(maxit=15)
    f=obj['files']
    f['chain_projection_space.py']=Path(__file__).with_name('chain_projection_space.py').read_text(encoding='utf8')
    eng,=[k for k in f if k.endswith('/engine.py')]
    def engine(a,b):
        change(f,eng,a,b)
    engine("    timer=common._Timer(); hist=[]; steps=[]; saved=[]; x=None", """    timer=common._Timer(); hist=[]; steps=[]; saved=[]; x=None
    original=p
    U=None
    lift_s=0.
    last_full=None
    proj=dict(width=p['shape'][0],reduced_dims=list(p['shape']),reduced_N=math.prod(p['shape']),
              projection_bytes=0,orth_error=0.,rhs_error=0.,setup_s=0.)
    if cfg['strategy']!='base':
        from chain_projection_space import build_projection
        from product_space import lift
        project_start=_stamp()
        U,p,proj=build_projection(original,cfg['strategy'])
        original_gn=stable_norm(original['action'](original['b']))
        proj['setup_s']=_stamp()-project_start
        print('PROJ_SETUP',proj['width'],proj['reduced_N'],proj['orth_error'],proj['rhs_error'],flush=True)""")
    engine("""        nonlocal check_s,n_checks
        if k:
            tcheck=_stamp()
            residual=core.ttn_axpy(p['b'],action(xx),-1.,eps=None)
            metrics=dict(true_transformed_residual=stable_norm(action(residual))/gn)
            check_s+=_stamp()-tcheck
            n_checks+=1
        else:
            metrics=dict(true_transformed_residual=1.)""","""        nonlocal check_s,n_checks,lift_s,last_full,offline
        if k:
            if U is None:
                last_full=xx
            else:
                ta=_stamp()
                last_full=lift(U,xx)
                lift_s+=_stamp()-ta
            tcheck=_stamp()
            original_action=action if U is None else original['action']
            residual=core.ttn_axpy(original['b'],original_action(last_full),-1.,eps=None)
            actual=stable_norm(original_action(residual))/(gn if U is None else original_gn)
            check_s+=_stamp()-tcheck
            n_checks+=1
            low=actual
            if U is not None:
                ta=_stamp()
                small_r=core.ttn_axpy(p['b'],p['action'](xx),-1.,eps=None)
                low=stable_norm(p['action'](small_r))/gn
                del small_r
                offline+=_stamp()-ta
            metrics=dict(true_transformed_residual=actual,reduced_residual=low)
        else:
            metrics=dict(true_transformed_residual=1.,reduced_residual=1.)""")
    engine("    summary['_solution']=x","""    summary['basis_ranks']=[list(v.ranks) for v in basis]
    summary['projection']=dict(proj,lift_s=lift_s)
    summary['projection_seconds']=proj['setup_s']+lift_s
    summary['_solution']=last_full""")
    key='chain_runner.py'
    def runner(a,b):
        change(f,key,a,b)
    runner("    x=s.pop('_solution')","    if s['failure']: raise ArithmeticError(s['failure'])\n    x=s.pop('_solution')")
    runner("sketch_residual=1.,kind='initial'","sketch_residual=1.,reduced_residual=1.,kind='initial'")
    runner("kind=e['event'],rank=e['basis_rank']", "kind=e['event'],reduced_residual=e['reduced_residual'],rank=e['basis_rank']")
    runner("                stats=s,sketch_residual=trace[-1]['sketch_residual'])",
           """                stats=s,sketch_residual=trace[-1]['sketch_residual'],
                projection=s.pop('projection'),basis_ranks=s.pop('basis_ranks')[:trace[-1]['step']])""")
    runner("""               main_rows=100 if strategy=='both100' else 480,
               aux_rows=480 if strategy=='base' else 100)""","""               main_rows=480,aux_rows=480,strategy=strategy)""")
    runner("    check=tensor(warm,dict(cfg,n=4,d=3,N=64,maxit=5))","""    warm_arm='base' if strategy=='base' else strategy[0]+'3'
    check=tensor(warm,dict(cfg,n=4,d=3,N=64,maxit=5,strategy=warm_arm))""")
    runner("    assert check['steps']==5 and","    assert 0<check['steps']<=5 and")
    runner("'ROWS_RECORD'","'PROJECT_RECORD'")
    for name,src in f.items():
        compile(src,name,'exec')
    return obj


def verify_projection(records):
    import math
    for r in records:
        a=r['strategy']
        n,d=r['config']['n'],r['config']['d']
        m=n if a=='base' else int(a[1:])
        p=r['projection']
        assert p['width']==m and p['reduced_dims']==[m]*d and p['reduced_N']==m**d
        assert max(p['orth_error'],p['rhs_error'])<2.e-11,p
        assert (a=='base')==(p['projection_bytes']==0)
        assert 0<=p['setup_s']+p['lift_s']<=r['online']
        assert r['main_rows']==r['aux_rows']==480
        assert r['n_checks']==len(r['trace'])-1
        rr=r['basis_ranks']
        assert len(rr)==r['steps'] and all(len(row)==d-1 for row in rr)
        assert all(0<z<=r['rank_cap'] for row in rr for z in row)
        for t in r['trace'][1:]:
            assert math.isfinite(t['reduced_residual']) and t['ls_rank']<=t['step']
            assert max(rr[t['step']-1])==t['last_basis_rank']
            assert max(max(z) for z in rr[:t['step']])==t['rank']
            if a=='base':
                assert t['residual']==t['reduced_residual']
        assert all(math.isfinite(t['sketch_residual']) for t in r['trace'])


def show_projection(records):
    import matplotlib.pyplot as plt
    import pandas as pd
    from IPython.display import display
    out=[]
    fig,axes=plt.subplots(3,2,figsize=(12,10))
    for r in records:
        j=int(r['case']=='overflow')
        axes[0,j].set_title(('Interacting Markov chain','Overflow queue')[j])
        a=r['strategy']
        tr=r['trace']
        ranks=list(map(max,r['basis_ranks']))
        out.append([r['case'],a,r['steps'],r['online'],r['residual'],tr[-1]['reduced_residual'],
                    sum(ranks)/len(ranks),max(ranks),r['peak_basis_bytes']/2**20])
        for i,key in enumerate(('step','seconds')):
            ax=axes[i,j]
            ax.semilogy([t[key] for t in tr],[t['residual'] for t in tr],label=a)
            ax.set_xlabel(('Iteration','Net solve time (s)')[i])
            if j==0: ax.set_ylabel('Full relative transformed residual')
        axes[2,j].plot(range(1,len(ranks)+1),ranks,label=a)
        axes[2,j].set_xlabel('Basis vector index')
        if j==0: axes[2,j].set_ylabel('Maximum TT rank of each vector')
    for ax in axes.flat:
        ax.legend(frameon=False,fontsize=8,ncol=2)
    display(pd.DataFrame(out,columns=['problem','basis','steps','net_s','original','reduced',
                                      'mean_rank','max_rank','basis_MiB']))
    fig.tight_layout()
    plt.show()


def source(small=False):
    blob=packed(payload(small))
    sha=digest(zlib.decompress(base64.b64decode(blob)))
    arms=('base','p3','x3') if small else ARMS
    template=rows.source(False).split('\ndef verify_rows(')[0]
    template=template.replace('ROWS_', 'PROJECT_').replace("('base','aux100','both100')",repr(arms))
    template=template.replace('len(records)==6','len(records)=='+str(2*len(arms)))
    template=template.replace('110 if small else 300','15 if small else 300')
    s='\n\n'.join([template,inspect.getsource(verify_projection),inspect.getsource(show_projection)])
    s+='\nprojection_records=launch('+repr(blob)+','+repr(sha)+')\nverify(projection_records,'+repr(small)+')\nverify_projection(projection_records)\n'
    if not small:
        s+="show_projection(projection_records)\nprint('PROJECT_VERIFIED',len(projection_records))\n"
    compile(s,CELL,'exec')
    return s


def prepare():
    raw=NB.read_bytes()
    nb=json.loads(raw)
    cells=nb['cells']
    if cells[-1]['metadata']['id']==CELL:
        assert not cells[-1]['outputs']
        cells=cells[:-2]
    assert cells[-1]['metadata']['id']==rows.CELL and cells[-1]['outputs']
    nb['cells']=cells+[dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=HEADER.splitlines(True)),
                      dict(cell_type='code',metadata=dict(id=CELL),source=source().splitlines(True),outputs=[],execution_count=None)]
    data=json.dumps(nb,ensure_ascii=False,indent=1).encode()
    assert json.loads(data)['cells'][:-2]==cells
    save(data,raw)
    print('Prepared',len(nb['cells']),digest(data))


def export(path):
    raw=path.read_bytes()
    old=NB.read_bytes()
    cells=json.loads(raw)['cells']
    prev=json.loads(old)['cells']
    assert [c['metadata']['id'] for c in cells]==[c['metadata']['id'] for c in prev]
    for a,b in zip(prev,cells):
        assert ''.join(a['source']).strip()==''.join(b['source']).strip()
        if b is not cells[-1]:
            assert len(a.get('outputs',[]))==len(b.get('outputs',[]))
    cell=cells[-1]
    assert cell['metadata']['id']==CELL and ''.join(cell['source']).strip()==source().strip()
    logs=''.join(''.join(o.get('text',[])) for o in cell['outputs'])
    records=[]
    for line in logs.splitlines():
        if line.startswith('PROJECT_RECORD '):
            _,case,strategy,h,b=line.split()
            data=zlib.decompress(base64.b64decode(b))
            assert digest(data)==h
            r=json.loads(data)
            assert (r['case'],r['strategy'])==(case,strategy)
            records.append(r)
    scope={}
    exec(source().split('\nprojection_records=launch(')[0],scope)
    scope['verify'](records)
    verify_projection(records)
    print('Verified',len(records),records[0]['env']['gpu'],len(cells),digest(raw))
    if raw!=old:
        save(raw,old)
    from plot_chain_projection import report
    OUT.mkdir(exist_ok=True,parents=True)
    report(records,OUT)


if __name__=='__main__':
    args=rows.cap.ARGS
    if '--check' in args:
        exec(source(True),{})
        print('SMALL CPU CHECK PASSED')
    if '--prepare' in args:
        prepare()
    if '--export' in args:
        more=args[args.index('--export')+1:]
        export(Path(more[0]) if more else NB)
