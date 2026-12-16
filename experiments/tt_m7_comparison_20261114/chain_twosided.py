"""Run --check, --prepare, then the new final Colab cell and --export <saved.ipynb>."""
import base64
import inspect
import json
from pathlib import Path
import sys
import zlib
import chain_cap_comparison as cap
from chain_cap_comparison import NB, change, digest, packed, save

CELL='chains-twosided-12pow7'
OUT=cap.OUT.parent/'chains_twosided_12pow7'
HEADER=r"""## 七维马尔可夫链和溢出排队模型，双侧草图选列对比

只运行下面一个单元。每个算例有 $12^7=35\,831\,808$ 个状态。各组用同一张 GPU，分进程独立预热，双精度、零初值、不重启。问题种子为 20261121，求解种子为 20261114。

* 原方法用全部 $j$ 列解辅助最小二乘问题，按系数绝对值取至多 4 个方向。使用增量 QR。
* 双侧草图计算 $\Theta V_j\Omega_j$。右侧矩阵由坐标向量构成。候选数 $p=8,16,32$。当 $j\le p$ 时沿用原方法。否则保留最近两列，从其他历史列均匀无放回抽取 $p-2$ 列。各步以 20261214 和步数生成相同排列，三个候选集逐级包含。只从候选中按系数绝对值选取 4 个方向，沿用原系数。最近两列不保证进入最后 4 列。
* 两个固定的正交 TTStack 草图均为 480 行、块秩 8。辅助草图 $\Theta$ 用于选列与归一化。主草图 $S$ 仍用全部 $j$ 列求解 $\min_y\|SAb-SA^2V_jy\|_2$。历史秩预测的随机 KRP 截断最多保留 200 个方向，达到秩上限时照常继续。马尔可夫链与溢出排队的截断容差分别为 $10^{-8}$ 和 $10^{-6}$。
* 每 10 步、草图残差达标或到达上限时检查真实相对变换残差 $\|A(b-Ax_j)\|_2/\|Ab\|_2$。两种残差都不超过 $10^{-8}$ 时收敛。每组至多 300 步或 1000 秒。净时间计入初始化、草图、选列、截断、解重构与必要停止检验，预热、额外诊断与终值独立复核另计。选列时间仅统计辅助小问题的列缓存维护、采样、系数求解及取前四项。"""


def candidate_indices(j, p, seed):
    import numpy as np
    if not p or j <= p:
        return list(range(j))
    prefix=np.random.default_rng([seed,j]).permutation(j-2)[:p-2]
    return sorted(prefix.tolist())+[j-2,j-1]


CACHE = r'''
class SampledSketchQR(IncrementalSketchQR):
    def __init__(self,p,seed):
        super().__init__()
        self.p,self.seed=p,seed
        self.draws=[]

    def append(self,column):
        if not self.p or len(self.columns)<self.p:
            return super().append(column)
        column=np.asarray(column,dtype=float).reshape(-1).copy()
        if column.shape!=self.columns[0].shape or not np.all(np.isfinite(column)):
            raise ValueError('Bad auxiliary column')
        self.columns.append(column)

    def solve(self,target):
        j=len(self.columns)
        if not self.p or j<=self.p:
            self.draws.append(None)
            return super().solve(target)
        ids=candidate_indices(j,self.p,self.seed)
        self.draws.append(ids)
        tmp=IncrementalSketchQR()
        tmp.columns=[self.columns[i] for i in ids]
        tmp.q,tmp.r=la.qr(np.column_stack(tmp.columns),mode='economic',check_finite=False)
        return tmp.solve(target)

'''


def payload(small):
    obj=cap.payload(small)
    del obj['recent']
    f=obj['files']
    obj['config'].update(sample_seed=20261214)
    eng,=[k for k in f if k.endswith('/engine.py')]
    mod,=[k for k in f if k.endswith('/orthogonalization.py') and 'class SketchSelectOrthogonalizer:' in f[k]]
    change(f,mod,'class SketchSelectOrthogonalizer:',inspect.getsource(candidate_indices)+CACHE+'class SketchSelectOrthogonalizer:')
    change(f,mod,'def __init__(self, common, sketch, budget=2):',
           'def __init__(self, common, sketch, budget=2, p=0, sample_seed=None):')
    change(f,mod,'self.cache = IncrementalSketchQR()','self.cache = SampledSketchQR(p,sample_seed)')
    change(f,mod,"            selected = coeff[ids].copy()", """            selected = coeff[ids].copy()
            candidates=self.cache.draws[-1]
            if candidates is not None:
                ids=np.asarray(candidates,dtype=int)[ids]""")
    change(f,eng,'orth=SketchSelectOrthogonalizer(common,theta,budget=4)',
           "orth=SketchSelectOrthogonalizer(common,theta,budget=4,p=cfg['candidate_size'],sample_seed=cfg['sample_seed'])")
    change(f,eng,'selected_indices=[i[',"""selector_seconds=timer.times['selection_small'],
                 selector_calls=timer.counts['selection_small'],candidate_indices=orth.cache.draws,
                 selected_indices=[i[""")
    k='chain_runner.py'
    change(f,k,"cfg.update(round_eps=eps,solution_eps=eps)",
           "cfg.update(round_eps=eps,solution_eps=eps,candidate_size=0 if strategy=='q4' else int(strategy[1:]))")
    change(f,k,'r.update(case=case,strategy=strategy,',
           "r.update(case=case,strategy=strategy,candidate_size=cfg['candidate_size'],selector_seconds=r['stats']['selector_seconds'],")
    change(f,k,"print('CAPPED_RECORD'","print('TWOSIDED_RECORD'")
    for name,src in f.items():
        compile(src,name,'exec')
    return obj


def verify_extra(records):
    import math
    for r in records:
        p=r['candidate_size']
        assert r['strategy']==('p'+str(p) if p else 'q4')
        assert 0<r['selector_seconds']<r['online']
        st=r['stats']
        assert len(st['selected_indices'])==len(st['candidate_indices'])
        for j,(chosen,draw) in enumerate(zip(st['selected_indices'],st['candidate_indices']),1):
            if not p or j<=p:
                assert draw is None
            else:
                assert draw==candidate_indices(j,p,20261214)
                assert len(set(draw))==p and draw[-2:]==[j-2,j-1] and set(chosen)<=set(draw)
            assert len(set(chosen))==min(j,4) and all(0<=i<j for i in chosen)
    for case in ('markov','overflow'):
        runs={r['candidate_size']:r for r in records if r['case']==case}
        assert set(runs)=={0,8,16,32}
        for p in (8,16,32):
            ref=runs[0]['stats']['selected_indices']
            other=runs[p]['stats']['selected_indices']
            assert ref[:p]==other[:p],(case,p,'prefix')
            for t in runs[p]['trace']:
                if t['step']<=p:
                    q=next(u for u in runs[0]['trace'] if u['step']==t['step'])
                    assert math.isclose(t['residual'],q['residual'],rel_tol=1.e-8,abs_tol=1.e-12)


def show_dual(records):
    import pandas as pd
    import matplotlib.pyplot as plt
    from IPython.display import display
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharey=True)
    data=[]
    for r in records:
        col=int(r['case']=='overflow')
        axes[0,col].set_title(('Interacting Markov chain','Overflow queue')[col])
        p=r['candidate_size']
        data.append([r['case'],r['strategy'],r['steps'],r['status'],r['online'],r['selector_seconds'],
                     r['residual'],r['peak_basis_bytes']/2**20])
        for i,x in enumerate(('step','seconds')):
            a=axes[i,col]
            a.semilogy([t[x] for t in r['trace']],[t['residual'] for t in r['trace']],
                       {0:'-',8:'--',16:'-.',32:':'}[p],label='All columns' if not p else f'p={p}')
            a.set_xlabel(('Iteration','Cumulative solve time (s)')[i])
            if not col:
                a.set_ylabel('True relative transformed residual')
    for a in axes.flat:
        a.axhline(1.e-8,color='gray',ls=':',lw=.8)
        a.legend(frameon=False,fontsize=8)
    display(pd.DataFrame(data,columns=['model','strategy','steps','status','seconds','selection_s','residual','basis_MiB']))
    fig.tight_layout()
    plt.show()


def source(small=False):
    blob=packed(payload(small))
    sha=digest(zlib.decompress(base64.b64decode(blob)))
    arms="('q4','p8','p16','p32')"
    launch=inspect.getsource(cap.launch)
    launch=launch.replace("('q4','recent1')",arms).replace("            if strategy=='recent1':\n                files.update(pkg['recent'])\n","")
    launch=launch.replace('CAPPED_RECORD','TWOSIDED_RECORD').replace('CAP_','DUAL_')
    launch=launch.replace("'net %.3f'%item['online']", "'net %.3f'%item['online'],'selection %.5f'%item['selector_seconds']")
    verify=inspect.getsource(cap.verify).replace('len(records)==4','len(records)==8').replace("{'q4','recent1'}","set("+arms+")")
    verify=verify.replace("ids==[i] if r['strategy']=='recent1' else ","")
    s='\n\n'.join([launch,verify,inspect.getsource(candidate_indices),inspect.getsource(verify_extra),inspect.getsource(show_dual)])
    s+='\ndual_records=launch('+repr(blob)+','+repr(sha)+')\nverify(dual_records,'+repr(small)+')\nverify_extra(dual_records)\n'
    if not small:
        s+="show_dual(dual_records)\nprint('DUAL_VERIFIED',len(dual_records))\n"
    compile(s,CELL,'exec')
    return s


def prepare():
    raw=NB.read_bytes()
    nb=json.loads(raw)
    cells=nb['cells']
    if cells[-1]['metadata']['id']==CELL:
        assert not cells[-1]['outputs']
        cells=cells[:-2]
    assert cells[-1]['metadata']['id']==cap.CELL and cells[-1]['outputs']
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
        if line.startswith('TWOSIDED_RECORD '):
            _,case,strategy,h,b=line.split()
            data=zlib.decompress(base64.b64decode(b))
            assert digest(data)==h
            r=json.loads(data)
            assert (r['case'],r['strategy'])==(case,strategy)
            records.append(r)
    scope={}
    exec(source().split('\ndual_records=launch(')[0],scope)
    scope['verify'](records)
    verify_extra(records)
    print('Verified',len(records),records[0]['env']['gpu'],len(cells),digest(raw))
    if raw!=old:
        save(raw,old)
    from plot_chain_twosided import report
    OUT.mkdir(exist_ok=True,parents=True)
    report(records,OUT)


if __name__=='__main__':
    if '--check' in cap.ARGS:
        exec(source(True),{})
        print('SMALL CPU CHECK PASSED')
    if '--prepare' in cap.ARGS:
        prepare()
    if '--export' in cap.ARGS:
        args=cap.ARGS[cap.ARGS.index('--export')+1:]
        export(Path(args[0]) if args else NB)
