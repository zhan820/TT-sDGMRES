"""Generate the five-mode Markov/overflow TT-round experiment in the working notebook.

python -B experiments/tt_m7_comparison_20261114/chain_rounding_comparison.py --check
python -B experiments/tt_m7_comparison_20261114/chain_rounding_comparison.py --prepare
Run the section "五维马尔可夫链与溢出排队模型" only when formally requested.
After saving results to the notebook run this script with --export.
"""
import base64
import inspect
import json
from pathlib import Path
import sys
import tempfile
import zlib

import chains_same_gpu as previous
import compare_four
from chains_same_gpu import NB, digest, packed, change

HERE = Path(__file__).resolve().parent
OUT = previous.OUT.parent / 'chains_rounding_12pow5'
CELL = 'chains-rounding-12pow5'
CASES = ('markov', 'overflow')
METHODS = ('sdgmres', 'qr_svd', 'krp', 'predictive')
HEADER = r"""## 五维马尔可夫链与溢出排队模型：TT 截断方法对比

两个模型均有 $12^5=248\,832$ 个状态。马尔可夫链取处于末状态的分量比例为右端项，溢出排队模型取最后一个队列满员的指示函数。两者均用 $A=-Q$，其中 $Q$ 为行生成矩阵，$\operatorname{ind}(A)=1$。

| 方法 | 构造基和重构解时的处理 |
|---|---|
| sDGMRES | 保留全向量，不截断 |
| TT-sDGMRES（QR + SVD） | 用 QR 分解逐项合并，最后用截断 SVD 降秩 |
| TT-sDGMRES（原始 KRP） | 初始采样 8 列，每次增补 8 列 |
| TT-sDGMRES（历史秩预测 KRP） | 依据上一次各展开矩阵的秩预测采样列数，初始和增补均为 32 列 |

三个 TT 版本在同一算例中使用相同的截断容差。沿用七维试验的设置，马尔可夫链取 $10^{-8}$，溢出排队取 $10^{-6}$，构基与重构相同。五维张量各内部 TT 秩的自然上界依次为 $12,144,144,12$。原始 KRP 在 CPU 上生成随机因子，预测版在 GPU 上生成，并使用批量采样和独立检验。两种实现的对比包含这些差异。

**运行方式**　选定 GPU 后，只执行本节下方的一个代码单元。先核对设备，再按顺序运行两组各四种方法，全程使用同一张卡。程序自动输出各组统计量、按步数和净时间绘制的收敛曲线，以及原始记录、CSV 和 PDF 文件。七维试验无须重新执行。

**共用设置**　双精度，零初值，不重启。使用两份固定的正交 TTStack 草图，各 480 行，块秩 8。每步按辅助最小二乘系数绝对值选取至多 4 个方向。问题种子 20261121，算法种子 20261114。每 10 步、草图残差达标或到达上限时核验真实残差。要求草图残差和真实相对变换残差 $\|A(b-Ax_k)\|_2/\|Ab\|_2$ 均不超过 $10^{-8}$。上限为 300 步或 1000 秒净求解时间，在运算边界检查。

**截断诊断**　固定基向量和系数，分别记录重构截断前、后的真实相对变换残差，以及 $\|A^2(x_k-V_ky_k)\|_2/\|Ab\|_2$。构造草图、选基、截断、重构和求解所需的停止检验计入净时间。预热、额外诊断和最终全向量复核单列或置于计时区间外。
"""


def payload(small=False):
    device = 'cpu' if small else 'cuda'
    f = previous.tt_payload('markov',device)['files']
    old = compare_four.bundle(device)['files']
    f['original_krp.py'], = [s for k,s in old.items() if k.endswith('/random_round.py')]
    if not small:
        assert digest(f['original_krp.py'].encode()) == 'b0156336fc8db3f292f33f03794b2f20846132867c8bc6551cc25a34a8c5e497'
    for name in ('chain_rounders.py', 'chain_rounding_worker.py'):
        f[name] = (HERE/name).read_text(encoding='utf8')
    # Retain the tested model builder and solver, without any seven-mode launcher.
    f['chain_runner.py'] = f['chain_runner.py'].split('@torch.inference_mode()')[0]
    change(f,'full_sdgmres.py','assert tiny or shape==(12,)*7','assert tiny or shape==(12,)*5')
    change(f,'full_sdgmres.py','BasisStore(b, 6 if tiny else 58,limit)','BasisStore(b,limit,limit)')
    key, = [k for k in f if k.endswith('/engine.py')]
    change(f,key, '        offline+=_stamp()-tt\n        row=dict(',
           "        if k:\n            metrics.update(p['round_audit'](p,basis[:k],y,xx))\n"
           "        offline+=_stamp()-tt\n        row=dict(")
    change(f,key, 'failure=failure,global_dense_allocations=False)',
           "failure=failure,global_dense_allocations=True,dense_audit_only=True,\n"
           "                 selected_indices=[item['selected_indices'] for item in orth.steps])")
    for k,source in f.items():
        compile(source,k,'exec')
    n = 6 if small else 12
    cfg = dict(device=device,n=n,d=5,N=n**5,rank_cap=n**2,rows=480,problem_seed=20261121,
               seeds=[20261114],eps_by_case={'markov':1.e-8,'overflow':1.e-6},
               maxit=20 if small else 300,seconds=1000.,tol=1.e-8,restart=None,basis_bytes=None)
    return dict(files=f, config=cfg, cases=CASES, methods=METHODS)

def launch(blob, sha):
    import base64, hashlib, json, os, subprocess, sys, tempfile, zlib
    from pathlib import Path
    raw = zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(raw).hexdigest()==sha
    pkg = json.loads(raw)
    cfg = pkg['config']
    small = cfg['device']=='cpu'
    def gpu():
        if small:
            return 'CPU check', 'local'
        line = subprocess.check_output(
            ['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'], text=True).strip()
        if '\n' in line or not any(t in line for t in ('A100','L4','T4','H100')):
            raise RuntimeError('Check the selected GPU before starting')
        return tuple(s.strip() for s in line.split(','))
    device = gpu()
    print('ROUND5_DEVICE',device[0],'shape',[cfg['n']]*5,flush=True)
    if small:
        assert cfg['n']<=6 and cfg['maxit']<=20
    else:
        assert (cfg['n'],cfg['d'],cfg['N'],cfg['maxit'])==(12,5,248832,300)
    env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
               MKL_THREADING_LAYER='SEQUENTIAL', PYTHONUTF8='1')
    if small:
        env['CUDA_VISIBLE_DEVICES']=''
    records=[]
    failures=[]
    for case in pkg['cases']:
        for method in pkg['methods']:
            assert gpu()==device
            print('START',case,method,flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                for name,src in pkg['files'].items():
                    dest = folder / name
                    assert folder.resolve() in dest.resolve().parents
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    dest.write_text(src, encoding='utf8')
                (folder/'config.json').write_text(json.dumps(cfg),encoding='utf8')
                cmd = [sys.executable,'-B','-u','chain_rounding_worker.py',case,method,device[0]]
                data = None
                with subprocess.Popen(cmd,cwd=tmp,env=env,stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT,text=True,encoding='utf8') as child:
                    for line in child.stdout:
                        if line.startswith('ROUND5_RESULT '):
                            _,c,m,h,s = line.split()
                            record = zlib.decompress(base64.b64decode(s))
                            assert (case,method)==(c,m) and hashlib.sha256(record).hexdigest()==h
                            data=json.loads(record)
                            if not small:
                                print(line.rstrip(),flush=True)
                        elif not small or not line.startswith(('TT_CHECK','SD_CHECK')):
                            print(line.rstrip(),flush=True)
                    rc = child.wait()
            if rc or data is None:
                failures.append([case,method])
                print('FAILED',case,method,flush=True)
                continue
            assert data['device_name']==device[0]
            records.append(data)
            print('DONE',case,method,data['status'],data['steps'],
                  'residual %.4g'%data['residual'],'net %.3f s'%data['online'],flush=True)
    assert gpu()==device
    if failures:
        raise RuntimeError('Incomplete comparison: '+str(failures))
    return records

def validate(records, small):
    import math
    groups = {'markov':1e-8,'overflow':1e-6}
    methods = ('sdgmres','qr_svd','krp','predictive')
    assert len(records)==8 and {(r['case'],r['method']) for r in records}=={
        (c,m) for c in groups for m in methods}
    assert len({r['device_name'] for r in records})==1
    for case in groups:
        for field in ('operator_hash','rhs_hash'):
            assert len({r['problem'][field] for r in records if r['case']==case})==1
    n = 6 if small else 12
    for r in records:
        cfg = r['config']
        assert tuple(r['problem']['shape'])==(n,)*5 and r['problem']['N']==n**5
        assert r['problem']['index']==1 and r['problem']['problem_seed']==20261121
        assert (r['device_name']=='CPU check')==small
        assert cfg['device']==('cpu' if small else 'cuda')
        assert r['dtype']=='torch.float64' and r['seed']==20261114
        assert cfg['restart'] is None and cfg['rank_cap']==n*n
        assert cfg['maxit']==(20 if small else 300) and cfg['seconds']==1000. and cfg['tol']==1e-8
        assert r['selection']['q']==4 and r['sketch']['seeds']==[20261145,20261173]
        assert (r['sketch']['rows'],r['sketch']['block_rank'])==(480,8)
        assert max(r['precheck'].values())<2e-12
        assert abs(r['residual']-r['dense_check'])<5e-10
        assert abs(r['wall']-r['extra']-r['online'])<.01
        if r['status']=='converged':
            assert max(r['residual'],r['dense_check'],r['sketch_residual'])<=cfg['tol']
        if r['status']=='iteration_limit' or small:
            assert r['steps']==cfg['maxit']
        if r['method']=='sdgmres':
            assert r['memory']['host_basis_rows']==0 and r['tt_rounds']==0
        else:
            assert r['solution_eps']==r['basis_eps']==groups[r['case']]
            assert r['stats']['m7_calls']==0 and r['peak_rank']<=n*n
            for key in ('local_round_stats','final_round_stats'):
                s = r['stats'][key]
                if r['method']=='qr_svd':
                    assert s['gaussian_columns']==0
                else:
                    assert not s['deterministic_rounding_fallbacks']
                    assert s['initial_block']==s['increment']==(8 if r['method']=='krp' else 32)
                    if r['method']=='predictive' and s['calls']>1 and not s['failures']:
                        assert s['predicted_splits']>0
        tr = r['trace']
        assert tr[0]['step']==0 and tr[0]['residual']==1 and tr[-1]['step']==r['steps']
        assert all(a['seconds']<b['seconds'] and a['step']<b['step'] for a,b in zip(tr,tr[1:]))
        assert all(math.isfinite(t['residual']) and t['residual']>=0 for t in tr)
        for t in tr:
            assert abs(t['before_round']-t['residual'])<=t['round_impact']+5e-10
    if small:
        for case in groups:
            vals = [r['residual'] for r in records if r['case']==case]
            assert max(vals)-min(vals)<1e-5


def report(records, root, small=False):
    import csv, json, zipfile
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, LogLocator
    from pathlib import Path
    validate(records,small)
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    cols, trace = [], []
    for r in records:
        tag = dict(case=r['case'],method=r['method'])
        stats = r.get('stats',{})
        cols.append(dict(**tag,device=r['device_name'],n=r['config']['n'],d=5,
                         basis_eps=r['basis_eps'],solution_eps=r['solution_eps'],
                         status=r['status'],directions=r['steps'],online_s=r['online'],
                         extra_s=r['extra'],verify_s=r['verification_seconds'],
                         residual=r['residual'],sketch=r['sketch_residual'],verified=r['dense_check'],
                         before_round=r['trace'][-1]['before_round'],round_impact=r['trace'][-1]['round_impact'],
                         peak_rank=r['peak_rank'] or '',basis_MiB=r['peak_basis_bytes']/2**20,
                         expansions_basis=stats.get('local_round_stats',{}).get('basis_expansions',''),
                         expansions_solution=stats.get('final_round_stats',{}).get('basis_expansions','')))
        for t in r['trace']:
            trace.append(dict(**tag,**t))
    for name,rows in [('summary',cols),('trace',trace)]:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (root/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    (root/'records.json').write_text(json.dumps(records,indent=2,allow_nan=False),encoding='utf8')
    styles = {
        'sdgmres':('sDGMRES','0.12','-','o'),
        'qr_svd':('TT-sDGMRES (QR + SVD)','#187c53','--','s'),
        'krp':('TT-sDGMRES (original KRP)','#bc451c',':','D'),
        'predictive':('TT-sDGMRES (rank prediction)','#2257a8','-.','^')}
    with plt.rc_context({'font.family':'serif','font.size':10,'mathtext.fontset':'stix',
                         'axes.linewidth':0.7,'pdf.fonttype':42,'xtick.direction':'in','ytick.direction':'in'}):
        fig,ax = plt.subplots(2,2,figsize=(10,6.9),sharey=True)
        for col,(case,title) in enumerate((('markov','Interacting Markov chain'),('overflow','Overflow queue'))):
            block = {r['method']:r for r in records if r['case']==case}
            ax[0,col].set_title(title,fontsize=12)
            for row,(xkey,xlabel) in enumerate((('step','Correction directions'),('seconds','Cumulative solve time (s)'))):
                a = ax[row,col]
                for i,(name,(label,color,ls,mark)) in enumerate(styles.items()):
                    tr = block[name]['trace']
                    xs=[0.]+[t[xkey] for t in tr[1:]]
                    ys=[t['residual'] for t in tr]
                    offsets = set(range(i+1,len(tr)-1,6))
                    offsets.add(len(tr)-1)
                    a.semilogy(xs,ys,color=color,ls=ls,lw=1.35,marker=mark,mfc='white',mew=.95,ms=4.0,
                               markevery=sorted(offsets),label=label)
                a.axhline(1e-8,color='.42',ls=(0,(2,2)),lw=.85)
                a.set_xlim(left=0)
                a.yaxis.set_major_locator(LogLocator(base=100, numticks=9))
                a.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=row==0))
                a.set_xlabel(xlabel)
                if col==0:
                    a.set_ylabel('Relative transformed residual')
                a.grid(axis='y',which='major',linestyle=':',color='.86',linewidth=.6)
        fig.legend(*ax[0,0].get_legend_handles_labels(),ncol=2,loc='upper center',frameon=False,
                   handlelength=3,fontsize=10,bbox_to_anchor=(.51,.995))
        fig.subplots_adjust(left=.09,right=.985,top=.856,bottom=.088,hspace=.37,wspace=.12)
        if small:
            fig.text(.5,.90,'CPU CHECK ONLY',ha='center',color='.4')
        for ext in ('png','pdf'):
            fig.savefig(root/('convergence.'+ext),dpi=220)
        plt.close(fig)
    with zipfile.ZipFile(root/'chains_rounding.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for filename in ['summary.csv','trace.csv','records.json','convergence.png','convergence.pdf']:
            archive.write(root/filename,filename)
    return cols


def code(small=False):
    blob=packed(payload(small))
    sha=digest(zlib.decompress(base64.b64decode(blob)))
    source = '\n\n'.join(inspect.getsource(f) for f in (launch,validate,report))
    source += "\n# The payload holds the solvers and model definitions. Verify it before unpacking.\n"
    source += "records5=launch("+repr(blob)+","+repr(sha)+")\n"
    if not small:
        source += """from IPython.display import display, Image, FileLink
import pandas as pd
out5 = 'chains_rounding_12pow5'
table5 = report(records5, out5)
display(pd.DataFrame(table5)[['case','method','status','directions','online_s','before_round','residual','peak_rank','basis_MiB']])
display(Image(filename=out5+'/convergence.png',width=990))
display(FileLink(out5+'/chains_rounding.zip'))
print('ROUND5_VERIFIED',len(records5))
"""
    compile(source,CELL,'exec')
    return source


def prepare():
    data=NB.read_bytes()
    doc=json.loads(data)
    previous.inspect(data)
    keep=len(doc['cells'])
    if doc['cells'][-1]['metadata']['id']==CELL:
        assert not doc['cells'][-1]['outputs'] and doc['cells'][-2]['metadata']['id']==CELL+'-header'
        keep-=2
    assert doc['cells'][keep-1]['metadata']['id']==previous.CELL
    doc['cells'][keep:] = [
        dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=HEADER.splitlines(True)),
        dict(cell_type='code',metadata=dict(id=CELL),source=code().splitlines(True),outputs=[],execution_count=None)]
    raw=json.dumps(doc,ensure_ascii=False,indent=1).encode()
    assert json.loads(raw)['cells'][:keep]==json.loads(data)['cells'][:keep]
    assert len(previous.inspect(raw))==8
    assert NB.read_bytes()==data
    with tempfile.NamedTemporaryFile(dir=NB.parent,delete=False) as tmp:
        tmp.write(raw)
    Path(tmp.name).replace(NB)
    print('Notebook',len(doc['cells']),digest(raw))


def export():
    nb=json.loads(NB.read_bytes())
    cell, = [c for c in nb['cells'] if c['metadata']['id']==CELL]
    assert ''.join(cell['source']).strip()==code().strip()
    logs=''.join(''.join(o.get('text',[])) for o in cell['outputs']).splitlines()
    records=[]
    for l in logs:
        if not l.startswith('ROUND5_RESULT '):
            continue
        _,case,method,h,s=l.split()
        data=zlib.decompress(base64.b64decode(s))
        assert digest(data)==h
        r=json.loads(data)
        assert (r['case'],r['method'])==(case,method)
        records.append(r)
    report(records,OUT)


def check():
    code(False)
    scope = {}
    exec(code(True),scope)
    records = scope['records5']
    with tempfile.TemporaryDirectory() as tmp:
        scope['report'](records,tmp,True)
        assert (Path(tmp)/'chains_rounding.zip').is_file()
    print('CPU CHECK ONLY',len(records),'max dense discrepancy',
          max(abs(r['dense_check']-r['residual']) for r in records))


if __name__=='__main__':
    if '--check' in sys.argv:
        check()
    if '--prepare' in sys.argv:
        prepare()
    if '--export' in sys.argv:
        export()
