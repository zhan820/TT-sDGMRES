"""Matched five-mode tests of recent-one and sketch-selected directions.

Run --check before --prepare. In the working Colab notebook run only the
new bottom section. After saving its outputs, --export writes the local report.
"""
import base64
import inspect
import json
import sys
import tempfile
import zlib
from pathlib import Path
_argv = sys.argv[1:]
import chain_rounding_comparison as base
from chain_rounding_comparison import NB, change, digest, packed

OUT = base.OUT.parent/'chains_recent_12pow5'
CELL = 'chains-recent-12pow5'
HEADER = r"""## 五维马尔可夫链与溢出排队模型：只对最近一个基向量正交化

每个算例均为 $12^5=248\,832$ 个状态。请只运行下面一个单元。程序先核对实际 GPU，再用同一张卡依次比较两种选基方式。每种方式同时运行普通 sDGMRES 和历史秩预测 KRP 截断的 TT-sDGMRES。

* 原策略（q4）用独立辅助草图做最小二乘，保留系数绝对值最大的至多四项，按辅助草图范数归一化。
* 最近一个方向（recent1）用原空间内积和范数。设 $\|v_j\|_F=1$，计算 $h_{jj}=\langle v_j,Av_j\rangle_F$，令 $w=\mathrm{Round}(Av_j-h_{jj}v_j,\varepsilon)$，$v_{j+1}=w/\|w\|_F$。全向量版本省去截断。

两种方式都保留全部历史基向量，直接对 $SA^2V_k$ 和 $SAb$ 解草图最小二乘问题，主草图为固定的正交 TTStack，480 行，块秩 8。双精度，零初值，不重启。模型种子 20261121，算法种子 20261114。马尔可夫与排队模型的构基和解重构截断容差分别为 $10^{-8}$ 和 $10^{-6}$，最大 TT 秩 144。

每 10 步、草图残差达标或达到限制时检查真实相对变换残差 $\|A(b-Ax_k)\|_2/\|Ab\|_2$。两种残差均不超过 $10^{-8}$ 才判收敛。每组上限为 300 步或净求解时间 1000 秒。预热、额外诊断和终值独立复核单列，求解计时包括初始化、草图、正交化、截断、解重构和必要的停止检验。每组独立进程运行一次。"""


def payload(small):
    from chain_recent import patch_recent
    from full_recent import patch_full_recent
    pkg=base.payload(small)
    f=pkg['files']
    key,=[k for k in f if k.endswith('/engine.py')]
    worker='chain_rounding_worker.py'
    # Reuse the singular values already returned by GELSD. No extra SVD.
    for fname,space in [(key,''),('full_sdgmres.py',' ')]:
        eq=space+'='+space
        call="la.lstsq(W,sg,cond=None,check_finite=False,lapack_driver='gelsd')"
        change(f,fname,'y'+eq+call+'[0]','y,_,ls_rank,ls_sv'+eq+call)
    extra="ls_rank=int(ls_rank), sv_ratio=float(ls_sv[-1]/ls_sv[0]) if ls_sv[0] else 0., coefficient_norm=float(la.norm(y))"
    change(f,key, "metrics.update(p['round_audit'](p,basis[:k],y,xx))",
           "metrics.update(p['round_audit'](p,basis[:k],y,xx))\n            metrics.update("+extra+")")
    change(f,'full_sdgmres.py',"sketch_residual=sk, kind='check'","sketch_residual=sk, kind='check', "+extra)
    change(f,worker,"'recomputed_after','max_arnoldi_relative_defect'",
           "'recomputed_after','max_arnoldi_relative_defect','ls_rank','sv_ratio','coefficient_norm'")
    change(f,worker,"r.update(case=case, method=method,", "r.update(case=case, strategy=cfg['strategy'], method=method,")
    newer=dict(f)
    patch_recent(newer)
    patch_full_recent(newer)
    change(newer,worker,'dict(q=4, indices=', 'dict(q=1, indices=')
    change(newer,worker,'seeds=[20261145,20261173]', 'seeds=[20261145]')
    pkg['recent']={k:v for k,v in newer.items() if f.get(k)!=v}
    for k,v in newer.items():
        compile(v,k,'exec')
    pkg['methods']=[('sdgmres','q4'),('sdgmres','recent1'),('predictive','q4'),('predictive','recent1')]
    return pkg


def source(small=False):
    pkg=payload(small)
    blob=packed(pkg)
    sha=digest(zlib.decompress(base64.b64decode(blob)))
    src={fn.__name__:inspect.getsource(fn) for fn in (base.launch,base.validate,base.report)}
    change(src,'launch',"for method in pkg['methods']:", """for method,strategy in pkg['methods']:
            cfg['strategy']=strategy
            files=dict(pkg['files'])
            if strategy=='recent1':
                files.update(pkg['recent'])""")
    change(src,'launch',"for name,src in pkg['files'].items():","for name,src in files.items():")
    change(src,'launch',"print('START',case,method,","print('START',case,method,strategy,")
    change(src,'launch',"print('DONE',case,method,","print('DONE',case,method,strategy,")
    change(src,'launch',"failures.append([case,method])","failures.append([case,method,strategy])")
    change(src,'launch',"assert data['device_name']==device[0]","assert data['device_name']==device[0] and data['strategy']==strategy")
    change(src,'launch',"('A100','L4','T4','H100')","('A100','L4','T4')")
    change(src,'validate',"methods = ('sdgmres','qr_svd','krp','predictive')","methods = ('sdgmres','predictive')")
    change(src,'validate',"(r['case'],r['method']) for r in records", "(r['case'],r['method'],r['strategy']) for r in records")
    change(src,'validate',"(c,m) for c in groups for m in methods", "(c,m,s) for c in groups for m in methods for s in ('q4','recent1')")
    change(src,'validate',"assert r['selection']['q']==4 and r['sketch']['seeds']==[20261145,20261173]", """recent = r['strategy']=='recent1'
        assert r['selection']['q']==(1 if recent else 4)
        assert r['sketch']['seeds']==([20261145] if recent else [20261145,20261173])
        ix=r['selection']['indices']
        assert len(ix)>=r['steps']-1 and cfg['strategy']==r['strategy']
        if recent:
            assert all(t==[i] for i,t in enumerate(ix[:r['steps']-1]))
        else:
            assert all(len(t)==min(i+1,4) for i,t in enumerate(ix[:r['steps']-1]))""")
    change(src,'validate','assert max(vals)-min(vals)<1e-5','assert all(math.isfinite(v) for v in vals)')
    change(src,'report',"method=r['method'])","method=r['method'],strategy=r['strategy'])")
    a=src['report'].index("        'sdgmres':")
    b=src['report'].index("    with plt.rc_context",a)
    src['report']=src['report'][:a]+"""        ('sdgmres','q4'):('sDGMRES, selected 4','0.15','-','o'),
        ('sdgmres','recent1'):('sDGMRES, recent 1','#138059','--','s'),
        ('predictive','q4'):('TT-sDGMRES, selected 4','#c04a24',':','D'),
        ('predictive','recent1'):('TT-sDGMRES, recent 1','#2057a8','-.','^')}
"""+src['report'][b:]
    change(src,'report',"block = {r['method']:r", "block = {(r['method'],r['strategy']):r")
    s='\n\n'.join(src.values()).replace('ROUND5_', 'RECENT5_').replace('chains_rounding.zip','chain_recent.zip')
    s+="\nrecent_data=launch("+repr(blob)+","+repr(sha)+")\n"
    if not small:
        s+="""
from IPython.display import display,Image,FileLink
import pandas as pd
recent_out = 'chains_recent_12pow5'
recent_table = report(recent_data, recent_out)
display(pd.DataFrame(recent_table)[['case','method','strategy','status','directions','online_s','residual','peak_rank','basis_MiB']])
display(Image(filename=recent_out+'/convergence.png',width=1020))
display(FileLink(recent_out+'/chain_recent.zip'))
print('RECENT5_VERIFIED',len(recent_data))
"""
    # Preserve the worker's existing result prefix when parsing its raw bytes.
    s=s.replace("line.startswith('RECENT5_RESULT ')", "line.startswith('ROUND5_RESULT ')")
    compile(s,CELL,'exec')
    return s


def prepare():
    raw=NB.read_bytes()
    d=json.loads(raw)
    old=d['cells']
    if old[-1]['metadata']['id']==CELL:
        assert not old[-1]['outputs'] and old[-2]['metadata']['id']==CELL+'-header'
        old=old[:-2]
    assert old[-1]['metadata']['id']==base.CELL and old[-1]['outputs']
    d['cells']=old+[
        dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=HEADER.splitlines(True)),
        dict(cell_type='code',metadata=dict(id=CELL),source=source().splitlines(True),outputs=[],execution_count=None)]
    content=json.dumps(d,ensure_ascii=False,indent=1).encode()
    assert json.loads(content)['cells'][:-2]==old
    with tempfile.NamedTemporaryFile(dir=NB.parent,delete=False) as tmp:
        tmp.write(content)
    assert NB.read_bytes()==raw
    Path(tmp.name).replace(NB)
    print('Prepared',len(d['cells']),digest(content))


def export(path):
    raw=path.read_bytes()
    d=json.loads(raw)
    old=NB.read_bytes()
    cells=json.loads(old)['cells']
    assert [x['metadata']['id'] for x in cells]==[x['metadata']['id'] for x in d['cells']]
    for c,t in zip(cells,d['cells']):
        assert ''.join(c['source']).strip()==''.join(t['source']).strip()
        if c is not cells[-1]:
            assert len(c.get('outputs',[]))==len(t.get('outputs',[]))
    c=d['cells'][-1]
    assert c['metadata']['id']==CELL and ''.join(c['source']).strip()==source().strip()
    output=''.join(''.join(o.get('text',[])) for o in c['outputs'])
    rec=[]
    for line in output.splitlines():
        if line.startswith('ROUND5_RESULT '):
            _,case,method,h,blob=line.split()
            payload=zlib.decompress(base64.b64decode(blob))
            assert digest(payload)==h
            r=json.loads(payload)
            assert (r['case'],r['method'])==(case,method)
            rec.append(r)
    scope={}
    exec(source().split('\nrecent_data=launch(')[0],scope)
    scope['validate'](rec,False)
    print('Checked',len(rec),rec[0]['device_name'],len(d['cells']),digest(raw))
    if old!=raw:
        with tempfile.NamedTemporaryFile(dir=NB.parent,delete=False) as tmp:
            tmp.write(raw)
        assert NB.read_bytes()==old
        Path(tmp.name).replace(NB)
    from plot_chain_recent import report
    OUT.mkdir(exist_ok=True,parents=True)
    report(rec,OUT)


if __name__=='__main__':
    if '--check' in sys.argv:
        scope={}
        exec(source(True),scope)
        with tempfile.TemporaryDirectory() as tmp:
            rec=scope['recent_data']
            scope['report'](rec,tmp,True)
            print('CPU CHECK ONLY',len(rec),max(abs(r['dense_check']-r['residual']) for r in rec))
    if '--prepare' in sys.argv:
        prepare()
    if '--export' in _argv:
        args=_argv[_argv.index('--export')+1:]
        export(Path(args[0]) if args and not args[0].startswith('--') else NB)
