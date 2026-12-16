"""Unrestarted DGMRES only, on the same archived Neumann right hand side.

python -B experiments/tt_m7_comparison_20261114/unrestarted.py --check
python -B experiments/tt_m7_comparison_20261114/unrestarted.py --append
In Colab execute nt-dgmres-full alone, then save the notebook.
python -B experiments/tt_m7_comparison_20261114/unrestarted.py --export
"""
import sys
import base64
import csv
import json
import math
import subprocess
import tempfile
import zlib
from pathlib import Path
from compare_four import NB, OUT as PREV, bundle, digest, packed, LAUNCH, emit, inspect_notebook

CELL='nt-dgmres-full'
OUT=PREV.parent/'unrestarted'
HEADER="""## 不重启 DGMRES · 旧版 Neumann 算例 · H100 或 A100

只运行本节下方的一个代码单元。程序先核对 GPU 型号和可用显存，在 $5^3$ 上预热后，
仅对旧版 $12^7$ 等权 Neumann 问题运行一次普通 DGMRES。算例种子 102，双精度，零初值，完全正交化。
只允许一个周期，最多 120 个修正方向，软时限 1200 秒。停止条件为
$\\|A(b-Ax)\\|_2/\\|Ab\\|_2\\le 10^{-8}$。
每 10 个方向额外记录一次原空间残差。净求解时间包含正常重构和停止检验，
额外残差检测、打印和终点独立复算分别记录。校验右端项与上一节实验一致。
"""

def prior():
    return json.loads((PREV/'manifest.json').read_bytes())

def payload(device='cuda'):
    data=bundle(device)
    data['methods']=['dgmres']
    files=data['files']
    def replace(path,a,b):
        assert files[path].count(a)==1,a
        files[path]=files[path].replace(a,b)
    path='compare_baselines.py'
    replace(path,"torch.cuda.get_device_name(device) != 'NVIDIA L4'",
            "not any(k in torch.cuda.get_device_name(device) for k in ('H100','A100'))")
    replace(path,"problem on L4","problem on H100 or A100")
    replace(path,"m=40, max_cycles=20","m=120, max_cycles=1")
    replace(path,"in (10,20,30)","in range(10,opts['m'],10)")
    path='four_runner.py'
    replace(path,"torch.cuda.get_device_name()!='NVIDIA L4'","not any(k in torch.cuda.get_device_name() for k in ('H100','A100'))")
    replace(path,'requires NVIDIA L4','requires NVIDIA H100 or A100')
    replace(path,"    warm=execute(",'''    assert method=='dgmres'
    if not local:
        free,capacity=torch.cuda.mem_get_info()
        print('GPU_MEMORY_GiB',free/2**30,capacity/2**30,flush=True)
        if free < 36*2**30:
            raise RuntimeError('Insufficient free GPU memory for full DGMRES')
    warm=execute(''')
    replace(path,"    print('START',method,","    assert rhs_hash=="+repr(prior()['rhs_sha256'])+"\n    print('START',method,")
    replace(path,"    raw=json.dumps(r,",'''    assert r['cycles']==1 and r['settings']['max_cycles']==1
    r['env'].update(free_before_warmup_bytes=free,total_memory_bytes=capacity)
    r['restart']=False
    print('FULL_SUMMARY',json.dumps({k:r[k] for k in ('status','correction_directions','steps',
          'projection_count','residual','online','extra_residual_seconds','rel_error',
          'peak_basis_bytes','peak_allocated_bytes')}),flush=True)
    raw=json.dumps(r,''')
    replace(path,"'RESULT4'","'FULL_PACKET'")
    replace(path,"    run(sys.argv[1],sys.argv[2]=='--tiny-cpu')",
            "    run('dgmres',sys.argv[1]=='--tiny-cpu')")
    for name,src in files.items():
        compile(src,name,'exec')
    return data

def cell_code():
    launch=LAUNCH.split("        (root/'run_plain.py')")[0]
    launch=launch.replace('NVIDIA L4','NVIDIA H100 or A100').replace('replay_plain','run_dgmres_full')
    launch+="""        print('FULL_ARCHIVE',signature,flush=True)
        with subprocess.Popen([sys.executable,'-u','-B','four_runner.py','--gpu'],cwd=root,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
            for line in proc.stdout:
                print(line,end='',flush=True)
            if proc.wait()!=0: raise RuntimeError('See previous DGMRES output')
        print('FULL_FINISHED',flush=True)
"""
    raw=packed(payload())
    result=launch+'run_dgmres_full('+repr(raw)+','+repr(digest(zlib.decompress(base64.b64decode(raw))))+')\n'
    compile(result,CELL,'exec')
    return result

def check():
    assert inspect_notebook(NB.read_bytes())==prior()['records']
    assert len(cell_code())>5000
    with tempfile.TemporaryDirectory() as tmp:
        emit(Path(tmp),payload('cpu'))
        subprocess.run([sys.executable,'-B','four_runner.py','--tiny-cpu'],cwd=tmp,check=True)

def append():
    old=NB.read_bytes()
    assert inspect_notebook(old)==prior()['records']
    nb=json.loads(old)
    if nb['cells'][-1]['metadata']['id']=='nt-dgmres-full-a100':
        assert not nb['cells'][-1].get('outputs') and not nb['cells'][-1]['execution_count']
        assert nb['cells'][-2]['metadata']['id']=='nt-dgmres-full-a100-header'
        nb['cells']=nb['cells'][:-2]
    original=nb['cells'].copy()
    assert not any(c['metadata'].get('id')==CELL for c in nb['cells'])
    nb['cells'] += [
      dict(cell_type='markdown',source=HEADER.splitlines(True),metadata={'id':CELL+'-header'}),
      dict(cell_type='code',source=cell_code().splitlines(True),metadata={'id':CELL},outputs=[],execution_count=None)]
    nb['metadata']['colab']['gpuType']='H100'
    raw=json.dumps(nb,ensure_ascii=False,indent=1).encode()
    assert json.loads(raw)['cells'][:-2]==original
    assert NB.read_bytes()==old
    tmp=NB.with_suffix('.ipynb.tmp')
    tmp.write_bytes(raw)
    tmp.replace(NB)
    print('Notebook',len(raw),digest(raw))

def export(raw):
    assert inspect_notebook(raw)==prior()['records']
    cell,=(c for c in json.loads(raw)['cells'] if c['metadata']['id']==CELL)
    assert ''.join(cell['source']).strip()==cell_code().strip()
    assert not any(o['output_type']=='error' for o in cell['outputs'])
    lines=''.join(''.join(o.get('text',[])) for o in cell['outputs']).splitlines()
    assert 'FULL_FINISHED' in lines
    record,=(s for s in lines if s.startswith('FULL_PACKET '))
    _,key,sha,encoded=record.split()
    packet=zlib.decompress(base64.b64decode(encoded))
    assert digest(packet)==sha
    r=json.loads(packet)
    assert r['method']==key=='dgmres' and any(k in r['env']['gpu'] for k in ('H100','A100'))
    assert r['env']['dtype']=='torch.float64' and r['cycles']==1 and not r['restart']
    assert r['settings']['max_cycles']==1 and r['settings']['m']==120 and r['settings']['tol']==1e-8
    assert r['rhs_sha256']==prior()['rhs_sha256'] and r['problem']['N']==12**7 and r['problem']['problem_seed']==102
    assert abs(r['dense_check']-r['residual'])<5e-12
    assert abs(r['wall']-r['online']-r['extra'])<1e-5
    if r['status']=='converged': assert max(r['dense_check'],r['residual'])<=1e-8
    n=r['steps']
    assert n==r['correction_directions']+1 and r['projection_count']==n*(n+1)//2
    assert r['peak_basis_bytes']==(n+1)*(12**7)*8
    rows=r['trace']
    assert rows[0]['residual']==1 and rows[-1]['kind']=='solver_check' and rows[-1]['step']==n
    assert all(t['residual']>0 and math.isfinite(t['residual']) for t in rows)
    assert all(u['step']<v['step'] and u['seconds']<v['seconds'] for u,v in zip(rows,rows[1:]))
    assert abs(rows[-1]['residual']-r['residual'])<1e-13
    assert r['online']>=rows[-1]['seconds'] and r['peak_allocated_bytes']>=r['peak_basis_bytes']
    assert [t['correction_dim'] for t in rows if t['kind']=='diagnostic']==list(range(10,n-1,10))
    OUT.mkdir(exist_ok=True)
    def write(name, records):
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    summary={k:v for k,v in r.items() if not isinstance(v,(dict,list))}
    summary.update(gpu=r['env']['gpu'],problem_seed=r['problem']['problem_seed'],tol=1.e-8,
                   peak_basis_GiB=r['peak_basis_bytes']/2**30,peak_allocated_GiB=r['peak_allocated_bytes']/2**30)
    write('summary.csv',[summary])
    write('trace.csv',[dict(correction_directions=t['correction_dim'],arnoldi_steps=t['step'],
                            seconds=t['seconds'],true_relative_residual=t['residual'],kind=t['kind'],
                            extra_residual_seconds=t['extra_residual_seconds'],logging_seconds=t['logging_seconds']) for t in rows])
    (OUT/'manifest.json').write_text(json.dumps(dict(record=r,cell=CELL,sha256=sha,notebook_sha256=digest(raw),
        description='One unrestarted run. All times in seconds, verification after wall. Timings exclude warmup and problem generation.'),
        indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(summary))

if __name__=='__main__':
    if sys.argv[1:]==['--check']:check()
    elif sys.argv[1:]==['--append']:append()
    elif sys.argv[1:]==['--export']:export(NB.read_bytes())
    else:raise SystemExit(__doc__)
