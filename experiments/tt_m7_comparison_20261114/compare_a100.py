"""Complete the 12^7 A100 experiment, preserving the measured unrestarted run.

python -B experiments/tt_m7_comparison_20261114/compare_a100.py --check
python -B experiments/tt_m7_comparison_20261114/compare_a100.py --append
Run only nt-a100-three on an A100 in the existing Colab notebook.
python -B experiments/tt_m7_comparison_20261114/compare_a100.py --export
python -B experiments/tt_m7_comparison_20261114/plot_a100.py
"""
import sys, csv, json, base64, zlib, math, subprocess, tempfile
from pathlib import Path
import compare_four as old
import unrestarted as full
from compare_four import NB, digest, packed

CELL='nt-a100-three'
OUT=old.OUT.parent/'four_A100'
METHODS=['dgmres','tt_sdgmres','projected_tt_sdgmres']
TITLE=r"""## A100 同卡型对比 · 补跑其余三种方法

只运行下一格。复用上一节不重启 DGMRES 的实测记录。在 NVIDIA A100 上依次运行 DGMRES(40)、TT-sDGMRES 和张量积投影 TT-sDGMRES，各运行一次。每种方法单独启动进程，先用 $5^3$ 预热。

沿用等权 $12^7$ Neumann 算例，双精度，零初值，算例种子 102。核对上一节的右端项校验值。
三组均要求原空间相对变换残差 $\|A(b-Ax)\|_2/\|Ab\|_2\le 10^{-8}$。
普通 DGMRES 每 40 个修正方向重启，最多 20 个周期，软时限 1200 秒。
两种随机化方法均不重启，种子 20261114，两个独立的 480 行正交 TTStack 草图，块秩 8。每步最多选 4 个方向，KRP 截断容差 $10^{-8}$，最多 160 个方向，软时限 420 秒。
投影版以右端项的模态展开为起始块，在每个模态扩展一次，保留常量方向。

累计净求解时间含草图、正交化、必要的重构和停止检验。投影版还计入建基、压缩、还原、原空间检验和必要修正。每 10 个方向及实际检查点记录真实相对变换残差，额外诊断和终点独立复算分别计时。
"""

def extract(cell, tag):
    assert not any(o['output_type']=='error' for o in cell['outputs'])
    lines=''.join(''.join(o.get('text',[])) for o in cell['outputs']).splitlines()
    records=[]
    for line in lines:
        if line.startswith(tag+' '):
            _,key,sha,token=line.split()
            raw=zlib.decompress(base64.b64decode(token))
            assert digest(raw)==sha
            r=json.loads(raw)
            assert key==r['method']
            records.append(r)
    return lines,records

def reference(doc):
    cell,=(c for c in doc['cells'] if c['metadata']['id']==full.CELL)
    assert ''.join(cell['source']).strip()==full.cell_code().strip()
    stream,records=extract(cell,'FULL_PACKET')
    r,=records
    assert 'FULL_FINISHED' in stream
    assert r==json.loads((full.OUT/'manifest.json').read_bytes())['record']
    assert r['cycles']==1 and r['restart']==False and r['settings']['max_cycles']==1
    assert r['env']['gpu']=='NVIDIA A100-SXM4-40GB'
    return dict(r,method='dgmres_full')

def payload(device='cuda'):
    data=old.bundle(device)
    data['methods']=METHODS
    files=data['files']
    for path,target in [('compare_baselines.py','device'),('four_runner.py','')]:
        s=files[path]
        call='torch.cuda.get_device_name('+target+')'
        guard=call+(" != 'NVIDIA L4'" if target else "!='NVIDIA L4'")
        assert s.count(guard)==1
        files[path]=s.replace(guard, "'A100' not in "+call).replace('on L4','on A100').replace('requires NVIDIA L4','requires NVIDIA A100')
    s=files['four_runner.py']
    marker="    print('START',method,"
    assert s.count(marker)==1
    files['four_runner.py']=s.replace(marker,"    assert rhs_hash=="+repr(full.prior()['rhs_sha256'])+"\n"+marker)
    for path,text in files.items(): compile(text,path,'exec')
    return data

def code():
    # Reuse precisely the prior subprocess launcher, with the three new jobs.
    launch=old.src().rsplit('\nrun_four(',1)[0]+'\n'
    launch=launch.replace('NVIDIA L4','NVIDIA A100').replace('--l4','--a100').replace('FOUR_','A100_').replace('run_four','complete_a100')
    preflight="""    import subprocess
    name=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
    print('Requested A100, assigned',name,flush=True)
    if 'A100' not in name:
        raise RuntimeError('A100 required. No solver started.')
"""
    raw=packed(payload())
    sha=digest(zlib.decompress(base64.b64decode(raw)))
    launch=launch.replace('    raw=zlib.decompress',preflight+'    raw=zlib.decompress')
    result=launch+'complete_a100('+repr(raw)+','+repr(sha)+')\n'
    compile(result,CELL,'exec')
    return result

def check():
    ref=reference(json.loads(NB.read_bytes()))
    assert ref['rhs_sha256']==full.prior()['rhs_sha256']
    assert len(code())>5000
    with tempfile.TemporaryDirectory() as tmp:
        old.emit(Path(tmp),payload('cpu'))
        for key in METHODS:
            subprocess.run([sys.executable,'-u','-B','four_runner.py',key,'--tiny-cpu'],cwd=tmp,check=True)

def append():
    orig=NB.read_bytes()
    doc=json.loads(orig)
    reference(doc)
    assert old.inspect_notebook(orig)==full.prior()['records']
    assert all(c['metadata']['id']!=CELL for c in doc['cells'])
    doc['cells'] += [dict(cell_type='markdown',metadata={'id':CELL+'-header'},source=TITLE.splitlines(True)),
                     dict(cell_type='code',metadata={'id':CELL},source=code().splitlines(True),outputs=[],execution_count=None)]
    doc['metadata']['colab']['gpuType']='A100'
    data=json.dumps(doc,ensure_ascii=False,indent=1).encode()
    assert json.loads(data)['cells'][:-2]==json.loads(orig)['cells']
    assert NB.read_bytes()==orig
    tmp=NB.with_suffix('.ipynb.tmp')
    tmp.write_bytes(data)
    tmp.replace(NB)
    print('Notebook',len(data),digest(data))

def inspect(data,partial=False):
    doc=json.loads(data)
    ref=reference(doc)
    cell,=(c for c in doc['cells'] if c['metadata']['id']==CELL)
    assert ''.join(cell['source']).strip()==code().strip()
    lines,rec=extract(cell,'RESULT4')
    assert [r['method'] for r in rec]==METHODS[:len(rec)]
    if not partial:
        assert len(rec)==3 and 'A100_FINISHED []' in lines and 'A100_FAILED' not in '\n'.join(lines)
    for r in [ref,*rec]:
        assert r['rhs_sha256']==ref['rhs_sha256']
        assert r['problem']['N']==12**7 and r['problem']['problem_seed']==102
        assert r['problem']['operator']==ref['problem']['operator'] and r['problem']['index']==1
        assert 'A100' in r['env']['gpu'] and r['env']['dtype']=='torch.float64'
        assert r['peak_allocated_bytes']>=r['peak_basis_bytes']>0
        assert abs(r['online']+r['extra']-r['wall'])<.001
        assert abs(r['dense_check']-r['residual'])<5.e-12
        assert all(math.isfinite(r[k]) and r[k]>=0 for k in ['online','extra','rel_error','residual','verification_seconds'])
        if r['status']=='converged': assert max(r['dense_check'],r['residual'])<=1.e-8
        h=r['trace']
        assert h[0]['step']==0 and h[0]['residual']==1 and h[-1]['step']==r['steps']
        assert all(math.isfinite(t['residual']) and t['residual']>0 for t in h)
        assert all(a['seconds']<b['seconds'] and a['step']<b['step'] for a,b in zip(h,h[1:]))
        assert h[-1]['kind']=='solver_check' and abs(h[-1]['residual']-r['residual'])<1e-13
        assert h[-1]['seconds']<=r['online']+.001
        if r['method']=='dgmres': assert r['settings']['m']==40 and r['settings']['max_cycles']==20
        if 'stages' in r:
            assert r['seed']==20261114 and all(s['m7_calls']==0 for s in r['stages'])
            assert sum(s['last_completed_iteration'] for s in r['stages'])==r['steps']<=160
            if r['method']=='projected_tt_sdgmres':
                p=r['projection']
                assert p['levels']==2 and p['compressed_steps']+p['correction_steps']==r['steps']
    return [ref,*rec]

def export(data):
    records=inspect(data)
    OUT.mkdir(exist_ok=True)
    rows,trace=[],[]
    for r in records:
        key=r['method']
        a={k:r[k] for k in ('method','status','steps','online','extra','wall','verification_seconds','residual','dense_check',
                             'rel_error','peak_rank','peak_basis_bytes','peak_allocated_bytes')}
        a.update(correction_directions=r.get('correction_directions',r['steps']),cycles=r.get('cycles',1),
                 gpu=r['env']['gpu'],step_unit='search direction' if 'stages' in r else 'Arnoldi step',
                 solver_seed=r.get('seed',''),problem_seed=102,checkpoints=len(r['trace']),
                 peak_basis_MiB=r['peak_basis_bytes']/2**20,peak_allocated_GiB=r['peak_allocated_bytes']/2**30,
                 extra_scope='offline audits' if 'stages' in r else 'extra residuals and logging',
                 extra_residual_seconds=r.get('extra_residual_seconds',''),logging_seconds=r.get('logging_seconds',''),
                 source_cell=full.CELL if key=='dgmres_full' else CELL)
        rows.append(a)
        print(key,r['env']['gpu'],r['status'],r['online'],r['residual'],a['correction_directions'],a['peak_basis_MiB'])
        for t in r['trace']:
            cycle=t.get('cycle',int(t['step']>0))
            directions=t['step'] if 'stages' in r else (max(0,cycle-1)*r['settings']['m']+t['correction_dim'])
            trace.append(dict(method=key,step=t['step'],correction_directions=directions,
                              seconds=t['seconds'],true_relative_residual=t['residual'],kind=t['kind'],cycle=cycle))
        assert directions==a['correction_directions']
    for name,values in [('summary',rows),('trace',trace)]:
        with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]))
            w.writeheader()
            w.writerows(values)
    doc=dict(notebook=NB.name,notebook_sha256=digest(data),cells=[full.CELL,CELL],records=records,
             rhs_sha256=records[0]['rhs_sha256'],tolerance=1e-8,randomized_settings=full.prior()['randomized_settings'],
             observations='One FP64 measurement per method. Unrestarted baseline measured in the previous session. The next three jobs run in separate fresh processes in the same new A100 session. Online times include mandatory checks. Warmup, optional diagnostics and final independent checks excluded. Trace uses the recorded times of actual residual checks, before any final solver bookkeeping.')
    (OUT/'manifest.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

if __name__=='__main__':
    if sys.argv[1:]==['--check']:check()
    elif sys.argv[1:]==['--append']:append()
    elif sys.argv[1:]==['--export']:export(NB.read_bytes())
    else: raise SystemExit(__doc__)
