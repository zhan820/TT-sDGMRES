"""Paired TTStack row counts: --check, --prepare, Colab final cell, --export [file]."""
import base64
import inspect
import json
from pathlib import Path
import zlib
import chain_cap_comparison as cap
from chain_cap_comparison import NB, change, digest, packed, save

CELL='chains-rows100-12pow7'
OUT=cap.OUT.parent/'chains_rows_12pow7'
HEADER=r"""## 单侧草图的行数对比，480 行与 100 行

只运行下方单元。两个 $12^7$ 算例各运行三组 TT-sDGMRES，依次使用主草图 $S$ 和辅助草图 $\Theta$ 的行数 $(480,480)$、$(480,100)$ 和 $(100,100)$。辅助最小二乘使用全部历史列，选取系数绝对值最大的至多四个方向。主最小二乘使用 $SA^2V_j$ 的全部列。列数超过行数时求最小范数最小二乘解。

两张正交 TTStack 草图使用独立种子，块秩为 8。各组同种子配对。100 行组保留 480 行草图的前 13 个块，每次映射计算 104 个分量，保留前 100 个并将原 480 行结果的对应分量乘以 $\sqrt{480/100}$。构造完整随机核的时间计入初始化。问题种子 20261121，算法种子 20261114。历史秩预测随机 KRP 截断，最大秩 200，超过上限继续运行。马尔可夫链和溢出排队的截断容差分别为 $10^{-8}$、$10^{-6}$。

同一 GPU 顺序运行，双精度，零初值，不重启。每 10 步、草图残差达标或到达上限时重构解，检查真实相对变换残差 $\|A(b-Ax_j)\|_2/\|Ab\|_2$。两种残差均不超过 $10^{-8}$ 方可停止。每组最多 300 步或 1000 秒净时间。包含初始化、映射、选列、截断、解重构和必要的停止检验，排除预热、额外诊断和独立终值复核。第 90 步比较相同检查频率下的耗时，另记录超过 100 步后的实际检查次数。"""


def trim_map(skmap,rows):
    import math
    assert skmap.rows==480 and skmap.blocks==60 and skmap.block_rank==8
    if rows==480:
        return
    assert rows==100
    skmap.blocks=13
    skmap.rows=104
    skmap.scale=math.sqrt(8./100.)
    skmap.cores=tuple(c[:13].clone() for c in skmap.cores)
    skmap.storage_bytes=sum(c.element_size()*c.numel() for c in skmap.cores)
    skmap.metadata.update(blocks=13,rows=104,retained_rows=100,final_scale=skmap.scale,
                          storage_bytes=skmap.storage_bytes)
    physical=skmap.apply
    skmap.apply=lambda x:physical(x)[:100]


def payload(small):
    obj=cap.payload(small)
    del obj['recent']
    f=obj['files']
    eng,=[k for k in f if k.endswith('/engine.py')]
    ort,=[k for k in f if 'class IncrementalSketchQR:' in f[k]]
    change(f,ort,"        if not self.columns:\n            q, r = la.qr(column", """        if len(self.columns)>=column.size:
            # Once Q is square, augment R by Q^T b. The original solver
            # already uses a minimum-norm SVD solve for a rectangular R.
            self.r=np.column_stack((self.r,self.q.T@column))
            self.columns.append(column)
            return
        if not self.columns:
            q, r = la.qr(column""")
    change(f,eng,'def stable_norm(x):',inspect.getsource(trim_map)+'\n\ndef stable_norm(x):')
    change(f,eng,'        for skmap in (S, theta):',"""        trim_map(S,cfg['main_rows'])
        trim_map(theta,cfg['aux_rows'])
        for skmap in (S, theta):""")
    change(f,eng,"        sg=common._as_numpy(S.apply(g)); sgn=float(la.norm(sg))","""        tmap=time.perf_counter()
        sg=common._as_numpy(S.apply(g)); sgn=float(la.norm(sg))
        assert len(sg)==cfg['main_rows']
        main_map_s=time.perf_counter()-tmap
        main_ls_s=0.; check_s=0.; n_checks=0""")
    change(f,eng,"        basis=[orth.initialize(g,timer)]","""        basis=[orth.initialize(g,timer)]
        assert len(orth.cache.columns[0])==cfg['aux_rows']""")
    change(f,eng,"            columns.append(common._as_numpy(apply_operator_chain(S,p['operator_cores'],basis[j],2)))","""            tmap=time.perf_counter()
            projected=apply_operator_chain(S,p['operator_cores'],basis[j],2)
            columns.append(common._as_numpy(projected[:cfg['main_rows']]))
            main_map_s+=time.perf_counter()-tmap
            tls=time.perf_counter()""")
    change(f,eng,"            check=(k%10==0","""            main_ls_s+=time.perf_counter()-tls
            check=(k%10==0""")
    change(f,eng,"        nonlocal offline,audit_actions\n        tt=_stamp()\n        metrics=p['_audit'](xx) if '_audit' in p else audit(p,xx); audit_actions+=3\n        offline+=_stamp()-tt","""        nonlocal check_s,n_checks
        if k:
            tcheck=_stamp()
            residual=core.ttn_axpy(p['b'],action(xx),-1.,eps=None)
            metrics=dict(true_transformed_residual=stable_norm(action(residual))/gn)
            check_s+=_stamp()-tcheck
            n_checks+=1
        else:
            metrics=dict(true_transformed_residual=1.)""")
    change(f,eng,"                r=core.ttn_axpy(p['b'],action(x),-1.,eps=None)\n                rel=stable_norm(action(r))/gn",
           "                rel=before['true_transformed_residual']")
    fields="""main_map_s=main_map_s,aux_map_s=timer.times['selection_sketch'],
                   selector_s=timer.times['selection_small'],main_ls_s=main_ls_s,check_s=check_s,n_checks=n_checks"""
    change(f,eng,"        row.update(forced_splits=", "        row.update("+fields+",\n                   forced_splits=")
    change(f,eng,"                 failure=failure,global_dense_allocations=False,",
           "                 "+fields+",\n                 failure=failure,global_dense_allocations=False,")
    change(f,eng,"if k and (k%20==0 or event=='terminal_candidate' or k==10):",
           "if k and (k%20==0 or event=='terminal_candidate' or k in (10,90,101)):")
    change(f,eng,"'forced',row['forced_calls'],row['final_forced_calls'],flush=True)",
           "'checks',n_checks,'maps',round(main_map_s+timer.times['selection_sketch'],3),flush=True)")
    r='chain_runner.py'
    change(f,r,"    cfg.update(round_eps=eps,solution_eps=eps)","""    cfg.update(round_eps=eps,solution_eps=eps,
               main_rows=100 if strategy=='both100' else 480,
               aux_rows=480 if strategy=='base' else 100)""")
    keys="'main_map_s','aux_map_s','selector_s','main_ls_s','check_s','n_checks'"
    change(f,r,"'forced_splits','forced_calls','final_forced_splits',",keys+",'forced_splits','forced_calls','final_forced_splits',")
    change(f,r,"    r.update(case=case,strategy=strategy,","""    r.update({name:r['stats'][name] for name in ("""+keys+""")})
    r.update(case=case,strategy=strategy,main_rows=cfg['main_rows'],aux_rows=cfg['aux_rows'],""")
    change(f,r,"print('CAPPED_RECORD'","print('ROWS_RECORD'")
    if small:
        change(f,r,"assert cfg['n']<=4 and cfg['maxit']<=20","assert cfg['n']==4 and cfg['d']==5 and cfg['maxit']<=110")
        obj['config']['maxit']=110
    for name,src in f.items():
        compile(src,name,'exec')
    return obj


def verify_rows(records):
    import math
    for r in records:
        sizes={'base':(480,480),'aux100':(480,100),'both100':(100,100)}
        assert (r['main_rows'],r['aux_rows'])==sizes[r['strategy']]
        assert r['n_checks']==len(r['trace'])-1
        assert all(0<r[k]<=r['online']+.01 for k in ('main_map_s','aux_map_s','selector_s','main_ls_s','check_s'))
        for i,t in enumerate(r['trace'][1:],1):
            assert 0<t['ls_rank']<=min(t['step'],r['main_rows'])
            assert t['n_checks']==i and math.isfinite(t['sketch_residual'])
            assert t['step']%10==0 or t['sketch_residual']<=1.e-8 or t==r['trace'][-1]
    for c in ('markov','overflow'):
        runs={r['strategy']:r for r in records if r['case']==c}
        # S does not enter the basis construction. Identical auxiliary maps
        # and rounder streams must produce the same indices on the common prefix.
        a,b=[runs[key]['stats']['selected_indices'] for key in ('aux100','both100')]
        common=min(len(a),len(b))
        assert a[:common]==b[:common],c


def show_rows(records):
    import pandas as pd
    import matplotlib.pyplot as plt
    from IPython.display import display
    rows=[]
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for r in records:
        label=str(r['main_rows'])+'/'+str(r['aux_rows'])
        j=int(r['case']=='overflow')
        axes[0,j].set_title(('Interacting Markov chain','Overflow queue')[j])
        tr=r['trace']
        t=next((v for v in tr if v['step']==90),{})
        rows.append([r['case'],label,r['steps'],r['status'],r['residual'],r['sketch_residual'],
                     t.get('seconds'),t.get('main_map_s',0)+t.get('aux_map_s',0),r['n_checks'],r['online']])
        for i,key in enumerate(('step','seconds')):
            ax=axes[i,j]
            ax.semilogy([u[key] for u in tr],[u['residual'] for u in tr],
                         {'base':'-','aux100':'--','both100':'-.'}[r['strategy']],label=label)
            ax.set_xlabel(('Iteration','Cumulative solve time (s)')[i])
            if not j:
                ax.set_ylabel('True relative transformed residual')
    for ax in axes.flat:
        ax.legend(frameon=False,fontsize=8)
    display(pd.DataFrame(rows,columns=['model','S/Theta','steps','status','true','sketch','time90','maps90','checks','net_s']))
    fig.tight_layout()
    plt.show()


def source(small=False):
    blob=packed(payload(small))
    sha=digest(zlib.decompress(base64.b64decode(blob)))
    arms="('base','aux100','both100')"
    launch=inspect.getsource(cap.launch)
    launch=launch.replace("('q4','recent1')",arms).replace("            if strategy=='recent1':\n                files.update(pkg['recent'])\n","")
    launch=launch.replace('CAPPED_RECORD','ROWS_RECORD').replace('CAP_','ROWS_')
    launch=launch.replace("'net %.3f'%item['online']", "'net %.3f'%item['online'],'maps %.3f'%(item['main_map_s']+item['aux_map_s']),'checks',item['n_checks']")
    verify=inspect.getsource(cap.verify).replace('len(records)==4','len(records)==6').replace("{'q4','recent1'}","set("+arms+")")
    verify=verify.replace("ids==[i] if r['strategy']=='recent1' else ","").replace('20 if small else 300','110 if small else 300')
    s='\n\n'.join([launch,verify,inspect.getsource(verify_rows),inspect.getsource(show_rows)])
    s+='\nrow_records=launch('+repr(blob)+','+repr(sha)+')\nverify(row_records,'+repr(small)+')\nverify_rows(row_records)\n'
    if not small:
        s+="show_rows(row_records)\nprint('ROWS_VERIFIED',len(row_records))\n"
    compile(s,CELL,'exec')
    return s


def prepare():
    raw=NB.read_bytes()
    nb=json.loads(raw)
    cells=nb['cells']
    if cells[-1]['metadata']['id']==CELL:
        assert not cells[-1]['outputs']
        cells=cells[:-2]
    assert cells[-1]['metadata']['id']=='chains-twosided-12pow7' and cells[-1]['outputs']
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
        if line.startswith('ROWS_RECORD '):
            _,case,strategy,h,b=line.split()
            data=zlib.decompress(base64.b64decode(b))
            assert digest(data)==h
            r=json.loads(data)
            assert (r['case'],r['strategy'])==(case,strategy)
            records.append(r)
    scope={}
    exec(source().split('\nrow_records=launch(')[0],scope)
    scope['verify'](records)
    verify_rows(records)
    print('Verified',len(records),records[0]['env']['gpu'],len(cells),digest(raw))
    if raw!=old:
        save(raw,old)
    from plot_chain_rows import report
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
