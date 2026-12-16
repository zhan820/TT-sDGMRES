"""Seven-dimensional hard-cap study. Use --check, then --prepare.

Run only the new bottom cell on Colab, then --export [saved notebook].
"""
import base64
import inspect
import json
from pathlib import Path
import sys
import tempfile
import zlib

ARGS = sys.argv[1:]
import chains_same_gpu as old
from chains_same_gpu import NB, digest, packed, change
from chain_hard_cap import patch_cap
from chain_recent import patch_recent

CELL='chains-cap200-12pow7'
OUT=old.OUT.parent/'chains_cap_12pow7'
HEADER=r"""## 七维马尔可夫链和溢出排队模型，TT 秩限制为 200

只运行本节下方的单元。每个问题有 $12^7=35\,831\,808$ 个状态。先检查实际 GPU，再依次运行四组 TT-sDGMRES。每组独立预热，双精度，零初值，不重启，保留全部历史基。问题种子为 20261121，算法种子为 20261114。

* $q=4$ 通过辅助草图最小二乘选取至多四个历史方向，按辅助草图范数归一化。
* $\ell=1$ 只对最新基向量正交化，内积及归一化使用原空间的 Frobenius 内积与范数。

主草图为固定的正交 TTStack，480 行、块秩 8。构基与解重构采用历史秩预测的随机化 KRP 截断。马尔可夫链截断容差为 $10^{-8}$，溢出排队为 $10^{-6}$。每个内部秩至多为 200。若已用满 200 列且误差估计仍超过阈值，保留这 200 列并继续，分别记录构基和重构时强制截断的次数。只有检验通过的较小秩才按容差选取。算子乘积和求和的临时张量不受该限制。

每 10 步、草图残差达标或到达上限时检查真实相对变换残差 $\|A(b-Ax_k)\|_2/\|Ab\|_2$。两种残差均不超过 $10^{-8}$ 时判定收敛。每组上限为 300 步或 1000 秒净时间。计时含初始化、草图、正交化、截断、解重构和必要的停止检查，预热、诊断与终值独立复核另计。"""


def payload(small):
    device='cpu' if small else 'cuda'
    obj=old.tt_payload('markov',device)
    files=obj['files']
    patch_cap(files)
    eng,=[k for k in files if k.endswith('/engine.py')]
    krp,=[k for k in files if k.endswith('/random_round.py')]
    change(files,krp,"forced_splits=0, forced_calls=0,", "at_limit_calls=0, at_limit_splits=0, forced_splits=0, forced_calls=0,")
    change(files,krp,'        self.previous[shape] = ranks',"""        hits = sum(r == self.max_rank for r in ranks)
        self.stats['at_limit_calls'] += int(bool(hits))
        self.stats['at_limit_splits'] += hits
        self.previous[shape] = ranks""")
    change(files,eng,"row['solution_rank']=max(xx.ranks)", """row['solution_rank']=max(xx.ranks)
        row.update(forced_splits=local.stats['forced_splits'],forced_calls=local.stats['forced_calls'],
                   final_forced_splits=final.stats['forced_splits'],final_forced_calls=final.stats['forced_calls'],
                   last_basis_rank=max(basis[-1].ranks) if basis else 0,
                   at_limit_calls=local.stats['at_limit_calls'],
                   ls_rank=int(ls_rank) if k else 0,sv_ratio=float(svs[-1]/svs[0]) if k and svs[0] else 0.)""")
    change(files,eng,"y=la.lstsq(W,sg,cond=None,check_finite=False,lapack_driver='gelsd')[0]",
           "y,_,ls_rank,svs=la.lstsq(W,sg,cond=None,check_finite=False,lapack_driver='gelsd')")
    change(files,eng,"'MiB',round(row['basis_bytes']/2**20,1),flush=True)",
           "'MiB',round(row['basis_bytes']/2**20,1),'forced',row['forced_calls'],row['final_forced_calls'],flush=True)")
    change(files,eng,"failure=failure,global_dense_allocations=False)",
           "failure=failure,global_dense_allocations=False,selected_indices=[i['selected_indices'] for i in orth.steps])")
    runner='chain_runner.py'
    files[runner]=files[runner].split('@torch.inference_mode()')[0]
    change(files,runner,"basis_bytes=e['basis_bytes']))","""basis_bytes=e['basis_bytes'],
                      **{a:e[a] for a in ('forced_splits','forced_calls','final_forced_splits','final_forced_calls',
                                         'at_limit_calls','last_basis_rank','ls_rank','sv_ratio','max_arnoldi_relative_defect')}))""")
    files[runner]+='\n'+inspect.getsource(worker)+"\nif __name__=='__main__':\n    torch.inference_mode()(worker)(*sys.argv[1:])\n"
    f1=dict(files)
    patch_recent(f1)
    for f in (files,f1):
        for k,s in f.items():
            compile(s,k,'exec')
    n,d,cap=(4,5,8) if small else (12,7,200)
    cfg=dict(device=device,n=n,d=d,N=n**d,rank_cap=cap,rows=480,problem_seed=20261121,
             seeds=[20261114],maxit=20 if small else 300,seconds=1000.,tol=1.e-8,restart=None,
             basis_bytes=None,initial_guess='zero',period=10)
    return dict(files=files,recent={eng:f1[eng]},config=cfg)


def worker(case,strategy,gpu):
    cfg=json.loads((root/'config.json').read_text())
    device=cfg['device']
    small=device=='cpu'
    if small:
        assert cfg['n']<=4 and cfg['maxit']<=20
    else:
        assert gpu==torch.cuda.get_device_name() and cfg['rank_cap']==200
    eps={'markov':1e-8,'overflow':1e-6}[case]
    cfg.update(round_eps=eps,solution_eps=eps)
    warm=build(case,4,3,device)
    precheck(warm)
    check=tensor(warm,dict(cfg,n=4,d=3,N=64,maxit=5))
    assert check['steps']==5 and abs(check['dense_check']-check['residual'])<5e-10
    (root/'tt_history').rename(root/'warm_history')
    del check,warm
    gc.collect()
    if not small:
        torch.cuda.empty_cache()
    p=build(case,cfg['n'],cfg['d'],device)
    audit=precheck(p)
    gc.collect()
    if not small:
        torch.cuda.empty_cache()
    r=tensor(p,cfg)
    r.update(case=case,strategy=strategy,problem=p['metadata'],config=cfg,precheck=audit,
             round_eps=eps,rank_cap=cfg['rank_cap'],maxit=cfg['maxit'],seconds_limit=cfg['seconds'],
             env=dict(gpu=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,
                      dtype=str(p['b'].dtype),threads=torch.get_num_threads()))
    b=json.dumps(r,allow_nan=False,separators=(',',':')).encode()
    print('CAPPED_RECORD',case,strategy,hashlib.sha256(b).hexdigest(),base64.b64encode(zlib.compress(b,9)).decode(),flush=True)


def launch(blob,sha):
    import base64,hashlib,json,os,subprocess,sys,tempfile,zlib
    from pathlib import Path
    raw=zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(raw).hexdigest()==sha
    pkg=json.loads(raw)
    cfg=pkg['config']
    small=cfg['device']=='cpu'
    def current():
        if small:
            return 'CPU check','local'
        line=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).strip()
        assert '\n' not in line and any(g in line for g in ('A100','L4','T4')),line
        return tuple(a.strip() for a in line.split(','))
    card=current()
    print('CAP_DEVICE',card[0],'N',cfg['N'],'rank_cap',cfg['rank_cap'],flush=True)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             MKL_THREADING_LAYER='SEQUENTIAL',PYTHONUTF8='1',PYTORCH_ALLOC_CONF='expandable_segments:True')
    if small:
        env['CUDA_VISIBLE_DEVICES']=''
    results=[]
    for case in ('markov','overflow'):
        for strategy in ('q4','recent1'):
            assert current()==card
            print('CAP_START',case,strategy,flush=True)
            files=pkg['files'].copy()
            if strategy=='recent1':
                files.update(pkg['recent'])
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                for name,src in files.items():
                    dest=folder/name
                    assert folder.resolve() in dest.resolve().parents
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    dest.write_text(src,encoding='utf8')
                (folder/'config.json').write_text(json.dumps(cfg),encoding='utf8')
                item=None
                command=[sys.executable,'-B','-u','chain_runner.py',case,strategy,card[0]]
                with subprocess.Popen(command,cwd=tmp,env=env,stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT,text=True,encoding='utf8') as job:
                    for line in job.stdout:
                        if line.startswith('CAPPED_RECORD '):
                            _,c,s,h,v=line.split()
                            buf=zlib.decompress(base64.b64decode(v))
                            assert (c,s)==(case,strategy) and hashlib.sha256(buf).hexdigest()==h
                            item=json.loads(buf)
                            if not small:
                                print(line,end='',flush=True)
                        else:
                            print(line,end='',flush=True)
                    rc=job.wait()
            if rc or item is None:
                print('CAP_FAILED',case,strategy,flush=True)
                continue
            results.append(item)
            print('CAP_DONE',case,strategy,item['status'],item['steps'],'residual %.6g'%item['residual'],
                  'net %.3f'%item['online'],'forced',item['stats']['local_round_stats']['forced_calls'],
                  item['stats']['final_round_stats']['forced_calls'],flush=True)
    assert current()==card
    return results


def verify(records,small=False):
    import math
    n,d,cap=(4,5,8) if small else (12,7,200)
    assert len(records)==4 and len({r['env']['gpu'] for r in records})==1
    for c in ('markov','overflow'):
        runs=[r for r in records if r['case']==c]
        assert {r['strategy'] for r in runs}=={'q4','recent1'}
        for key in ('operator_hash','rhs_hash'):
            assert len({r['problem'][key] for r in runs})==1
    for r in records:
        cfg,st=r['config'],r['stats']
        assert r['env']['dtype']=='torch.float64' and cfg['restart'] is None
        assert r['seed']==20261114 and cfg['problem_seed']==20261121 and cfg['rows']==480
        assert r['problem']['shape']==[n]*d and r['problem']['N']==n**d
        assert r['rank_cap']==cap and r['peak_rank']<=cap and cfg['tol']==1.e-8
        assert r['round_eps']==cfg['solution_eps']==(1e-8 if r['case']=='markov' else 1e-6)
        assert r['maxit']==(20 if small else 300) and r['seconds_limit']==1000
        assert r['status'] in ('converged','iteration_limit','time_limit','basis_breakdown')
        if r['status']=='iteration_limit':
            assert r['steps']==r['maxit']
        if r['status']=='converged':
            assert max(r['residual'],r['dense_check'],r['sketch_residual'])<=cfg['tol']
        assert st['failure'] is None and st['m7_calls']==0 and max(r['precheck'].values())<2e-12
        assert abs(r['residual']-r['dense_check'])<5e-10 and abs(r['wall']-r['extra']-r['online'])<.01
        ix=st['selected_indices']
        assert len(ix)>=r['steps']-1
        for i,ids in enumerate(ix[:r['steps']-1]):
            assert (ids==[i] if r['strategy']=='recent1' else len(ids)==min(i+1,4))
        for k in ('local_round_stats','final_round_stats'):
            v=st[k]
            assert v['max_output_rank']<=cap and not v['failures']
            assert v['forced_calls']<=v['at_limit_calls']<=v['calls']
            assert v['forced_splits']==sum(v['forced_by_split'].values())<=v['at_limit_splits']
            if v['forced_calls']:
                assert v['max_forced_ratio']>1 and v['max_output_rank']==cap
        tr=r['trace']
        assert tr[0]['step']==0 and tr[0]['residual']==1 and tr[-1]['step']==r['steps']
        assert all(a['step']<b['step'] and a['seconds']<b['seconds'] for a,b in zip(tr,tr[1:]))
        assert all(max(t['rank'],t['solution_rank'])<=cap and math.isfinite(t['residual']) for t in tr[1:])
    if small:
        assert any(r['stats']['local_round_stats']['forced_calls'] for r in records)


def show(records):
    import pandas as pd
    from IPython.display import display
    import matplotlib.pyplot as plt
    rows=[]
    fig,axes=plt.subplots(2,2,figsize=(10,6.7),sharey=True)
    for r in records:
        st=r['stats']
        rows.append([r['case'],r['strategy'],r['status'],r['steps'],r['online'],r['residual'],r['peak_rank'],
                     r['peak_basis_bytes']/2**20,st['local_round_stats']['forced_calls'],st['final_round_stats']['forced_calls']])
        col=int(r['case']=='overflow')
        axes[0,col].set_title(('Interacting Markov chain','Overflow queue')[col])
        tr=r['trace']
        for i,key in enumerate(('step','seconds')):
            a=axes[i,col]
            a.semilogy([t[key] for t in tr],[t['residual'] for t in tr],
                       '-' if r['strategy']=='q4' else '--',label=r'$q=4$' if r['strategy']=='q4' else r'$\ell=1$')
            a.set_xlabel(('Iteration','Cumulative solve time (s)')[i])
            if not col:
                a.set_ylabel('True relative transformed residual')
    for a in axes.flat:
        a.axhline(1e-8,color='0.4',ls=':',lw=.9)
        a.legend(frameon=False)
    display(pd.DataFrame(rows,columns=['model','strategy','status','steps','net_s','residual','peak_rank','basis_MiB',
                                      'forced_basis_calls','forced_solution_calls']))
    fig.tight_layout()
    plt.show()


def source(small=False):
    blob=packed(payload(small))
    sha=digest(zlib.decompress(base64.b64decode(blob)))
    s='\n\n'.join(inspect.getsource(f) for f in (launch,verify,show))
    s+='\ncap_records=launch('+repr(blob)+','+repr(sha)+')\nverify(cap_records,'+repr(small)+')\n'
    if not small:
        s+="show(cap_records)\nprint('CAP_VERIFIED',len(cap_records))\n"
    compile(s,CELL,'exec')
    return s


def save(raw,expected):
    assert NB.read_bytes()==expected
    with tempfile.NamedTemporaryFile(dir=NB.parent,delete=False) as tmp:
        tmp.write(raw)
    Path(tmp.name).replace(NB)


def prepare():
    raw=NB.read_bytes()
    nb=json.loads(raw)
    cells=nb['cells']
    if cells[-1]['metadata']['id']==CELL:
        assert not cells[-1]['outputs']
        cells=cells[:-2]
    assert cells[-1]['metadata']['id']=='chains-recent-12pow5' and cells[-1]['outputs']
    nb['cells']=cells+[
        dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=HEADER.splitlines(True)),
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
    log=''.join(''.join(o.get('text',[])) for o in cell['outputs'])
    records=[]
    for line in log.splitlines():
        if line.startswith('CAPPED_RECORD '):
            _,case,strategy,h,b=line.split()
            data=zlib.decompress(base64.b64decode(b))
            assert digest(data)==h
            r=json.loads(data)
            assert (r['case'],r['strategy'])==(case,strategy)
            records.append(r)
    verify(records)
    print('Checked',len(records),records[0]['env']['gpu'],len(cells),digest(raw))
    if raw!=old:
        save(raw,old)
    from plot_chain_cap import report
    OUT.mkdir(exist_ok=True,parents=True)
    report(records,OUT)


if __name__=='__main__':
    if '--check' in ARGS:
        exec(source(True),{})
        print('SMALL CPU CHECK PASSED')
    if '--prepare' in ARGS:
        prepare()
    if '--export' in ARGS:
        a=ARGS[ARGS.index('--export')+1:]
        export(Path(a[0]) if a else NB)
