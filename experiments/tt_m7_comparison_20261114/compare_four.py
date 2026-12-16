"""Build the four-way comparison in the existing Neumann notebook.

python -B experiments/tt_m7_comparison_20261114/compare_four.py --check
python -B experiments/tt_m7_comparison_20261114/compare_four.py --append
Then run only nt-plain-four on L4. After saving the executed notebook:
python -B experiments/tt_m7_comparison_20261114/compare_four.py --export
"""
from pathlib import Path
import tempfile
import json
import math
import csv
import sys
import subprocess
import base64
import zlib
from colab_l4 import source, packed, digest, ROOT, ORIG, NB, BATCH, LAUNCH, emit

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'experiments'/'drazin_correctness'))
from neumann_seven import files7

CELL='nt-plain-four'
OUT=ORIG.parent/'four_L4'
METHODS=['tt_sdgmres','projected_tt_sdgmres','dgmres','tt_dgmres']
TITLE=r"""## 旧版 Neumann 问题的四种解法与张量积 Krylov 投影

只运行下方单元。四种方法均使用 NVIDIA L4 双精度、零初值及同一旧版 $12^7$ 等权算例。
问题种子 102，目标为原空间的 $\|A(b-Ax)\|_2/\|Ab\|_2\le10^{-8}$。每种方法各测一次，单独进程，先做 $5^3$ 预热。
两个随机化版本均使用旧版 plain 的种子 20261114、两个 480 行正交 TTStack 草图、块秩 8、选取 4 个方向及 KRP 随机截断（容差 $10^{-8}$）。每次求解至多 160 步、420 秒、基存储 512 MiB，秩上限 256。
投影版按 Kressner 和 Tobler 的算法 2 构造分模态投影。起始块取自右端项的模态展开，沿每个方向扩展一次，另保留常量向量。投影建基、解还原、原空间检验及必要修正均计时，修正与压缩求解共享预算。
普通 DGMRES 和 TT-DGMRES 延用重启长度 40、最多 20 个周期和 1200 秒软时限，后者以 $10^{-12}$ 作确定性截断。
每 10 个修正方向及实际检查点记录原空间残差。额外诊断和最终独立全向量复核另计。算法必需的重构、停止检验均计入在线时间。各算法的步数分别按 Arnoldi 步和旧版搜索方向数记录。
"""

def bundle(device='cuda'):
    data=source(device)
    files=data['files']
    engine='experiments/'+BATCH+'/engine.py'
    s=files[engine]
    assert s.count('metrics=audit(p,xx);')==1 and s.count('    return summary')==1
    s=s.replace('metrics=audit(p,xx);',"metrics=p['_audit'](xx) if '_audit' in p else audit(p,xx);")
    s=s.replace('    return summary',"    summary['_solution']=x\n    return summary")
    files[engine]=s
    base=files7(True)
    for f in ('solver.py','tt_ops.py','problem.py'):
        files['baseline_pkg/'+f]=base[f]
    files['baseline_pkg/__init__.py']=''
    for f in ('product_space.py','compare_baselines.py','four_runner.py'):
        files[f]=(HERE/f).read_text(encoding='utf8')
    data['methods']=METHODS
    for path,text in files.items(): compile(text,path,'exec')
    return data

def check():
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        emit(d,bundle('cpu'))
        for m in METHODS:
            subprocess.run([sys.executable,'-u','-B','four_runner.py',m,'--tiny-cpu'],cwd=d,check=True)

def src():
    launch=LAUNCH.split("        (root/'run_plain.py')")[0].replace('replay_plain','run_four')
    launch+=r'''        print('FOUR_ARCHIVE',signature,flush=True)
        failed=[]
        for m in data['methods']:
            with tempfile.TemporaryDirectory(prefix=m+'_',dir=root) as dest:
                import shutil
                work=Path(dest)
                for sub in ('experiments','pytorch_version','baseline_pkg','config.json','audit.json',
                            'compare_baselines.py','four_runner.py','product_space.py'):
                    (shutil.copytree if (root/sub).is_dir() else shutil.copy2)(root/sub,work/sub)
                with subprocess.Popen([sys.executable,'-u','-B','four_runner.py',m,'--l4'],cwd=work,
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
                    for line in proc.stdout:
                        print(line,end='',flush=True)
                    if proc.wait()!=0:
                        print('FOUR_FAILED',m,flush=True)
                        failed.append(m)
        print('FOUR_FINISHED',failed,flush=True)
'''
    data=packed(bundle())
    return launch+'run_four('+repr(data)+','+repr(digest(zlib.decompress(base64.b64decode(data))))+')\n'

def append():
    old=NB.read_bytes()
    doc=json.loads(old)
    code=src()
    compile(code,CELL,'exec')
    patch=[dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=TITLE.splitlines(True)),
           dict(cell_type='code',metadata=dict(id=CELL),source=code.splitlines(True),outputs=[],execution_count=None)]
    if any(c['metadata']['id']==CELL for c in doc['cells']):
        assert doc['cells'][-1]['metadata']['id']==CELL and not doc['cells'][-1].get('outputs')
        doc['cells'][-2:]=patch
    else:
        doc['cells']+=patch
    temp=NB.with_suffix('.ipynb.tmp')
    assert NB.read_bytes()==old
    temp.write_bytes(json.dumps(doc,ensure_ascii=False,indent=1).encode())
    temp.replace(NB)
    print('Notebook',len(NB.read_bytes()),digest(NB.read_bytes()))

def inspect_notebook(data,partial=False):
    cell,=(c for c in json.loads(data)['cells'] if c['metadata'].get('id')==CELL)
    assert cell['metadata']['id']==CELL and ''.join(cell['source']).strip()==src().strip()
    stream=''.join(''.join(o.get('text',[])) for o in cell.get('outputs',[]))
    items=[]
    for line in stream.splitlines():
        if not line.startswith('RESULT4 '): continue
        _,key,sha,token=line.split()
        raw=zlib.decompress(base64.b64decode(token))
        assert digest(raw)==sha
        r=json.loads(raw)
        assert r['method']==key and key in METHODS
        if items:
            assert all(r[k]==items[0][k] for k in ('rhs_sha256','problem','env'))
        assert r['problem']['N']==12**7 and r['problem']['problem_seed']==102
        assert r['env']['gpu']=='NVIDIA L4' and r['env']['dtype']=='torch.float64'
        assert r['peak_allocated_bytes']>0 and r['peak_basis_bytes']>0
        for k in ('residual','rel_error','online','extra','wall','verification_seconds','dense_check'):
            assert math.isfinite(r[k]) and r[k]>=0,k
        assert abs(r['residual']-r['dense_check'])<=5.e-12
        if r['status']=='converged':
            assert max(r['residual'],r['dense_check'])<=1e-8
        assert abs(r['wall']-r['online']-r['extra'])<0.05
        h=r['trace']
        assert h[0]['step']==0 and h[0]['residual']==1.
        assert all(t['residual']>0 and math.isfinite(t['residual']) for t in h)
        assert all(a['step']<b['step'] and a['seconds']<b['seconds'] for a,b in zip(h,h[1:]))
        assert h[-1]['step']==r['steps'] and h[-1]['seconds']<=r['online']+.001
        assert abs(h[-1]['residual']-r['residual'])<1.e-13
        if 'stages' in r:
            assert r['seed']==20261114 and all(st['m7_calls']==0 for st in r['stages'])
            assert sum(st['last_completed_iteration'] for st in r['stages'])==r['steps']
            assert r['peak_rank']<=256 and r['steps']<=160
            if key=='projected_tt_sdgmres':
                pr=r['projection']
                assert pr['levels']==2 and pr['compressed_steps']+pr['correction_steps']==r['steps']
                assert pr['reduced_N']==math.prod(pr['reduced_dims'])
        items.append(r)
    if not partial:
        assert [r['method'] for r in items]==METHODS
        assert 'FOUR_FINISHED []' in stream and 'FOUR_FAILED' not in stream
        assert not any(o['output_type']=='error' for o in cell['outputs'])
    return items

def export(data):
    items=inspect_notebook(data)
    OUT.mkdir(exist_ok=True)
    rows,trace=[],[]
    for r in items:
        key=r['method']
        a={k:r[k] for k in ('method','status','steps','online','extra','wall','verification_seconds',
                             'residual','dense_check','rel_error','peak_rank','peak_basis_bytes',
                             'peak_allocated_bytes')}
        a.update(gpu=r['env']['gpu'],solver_seed=r.get('seed',''),problem_seed=102,
                 peak_allocated_GiB=r['peak_allocated_bytes']/2**30,
                 peak_basis_MiB=r['peak_basis_bytes']/2**20,
                 step_unit='search direction' if 'stages' in r else 'Arnoldi step',
                 checkpoints=len(r['trace']),extra_scope='offline audits' if 'stages' in r else 'extra residuals and logging')
        for t in r['trace']:
            trace.append(dict(method=key,seed=r.get('seed',''),step=t['step'],seconds=t['seconds'],
                              true_relative_residual=t['residual'],kind=t['kind'],cycle=t.get('cycle','')))
        for j in [4,6,7,8]:
            a['first_observed_1e_minus_'+str(j)]=next((t['seconds'] for t in r['trace'] if t['residual']<=10.**(-j)),'')
        rows.append(a)
    def write(name,records):
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    write('summary.csv',rows)
    write('trace.csv',trace)
    settings=source()['config']
    settings.update(seeds=[20261114],repeats=1)
    meta=dict(cell=CELL,notebook_sha256=digest(data),notebook=NB.name,randomized_settings=settings,
              problem=items[0]['problem'],env=items[0]['env'],rhs_sha256=items[0]['rhs_sha256'],
              observations='One measurement per method. All times in seconds, synchronized. The final independent full-vector check is outside wall. Arnoldi step counts for baselines and search directions for the archived methods are not identical units.',
              projection='Kressner and Tobler, Algorithm 2. Two block levels from mode unfoldings of the RHS with explicit Neumann kernel. Original-space check after lifting. Corrections count towards shared budgets.',
              records=items)
    (OUT/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return items


if __name__=='__main__':
    if sys.argv[1:]==['--check']:check()
    elif sys.argv[1:]==['--append']:append()
    elif sys.argv[1:]==['--export']:export(NB.read_bytes())
    else: raise SystemExit(__doc__)
