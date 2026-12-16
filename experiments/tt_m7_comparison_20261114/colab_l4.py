"""Reproduce only the November 14 plain benchmark on Colab NVIDIA L4.

python -B experiments/tt_m7_comparison_20261114/colab_l4.py --check
python -B experiments/tt_m7_comparison_20261114/colab_l4.py --append
Run only nt-old-plain in the existing Neumann Colab notebook. The cell checks
the actual GPU and performs a tiny warm-up before the three archived seeds.
After synchronizing the executed notebook, use --export.
"""
from pathlib import Path, PureWindowsPath
import argparse
import base64
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
BATCH = 'tt_m7_comparison_20261114'
ORIG = ROOT/'output'/'experiments'/BATCH/'formal_extended'
OUT = ORIG.parent/'plain_L4'
NB = ROOT/'experiments'/'drazin_correctness'/'Neumann_12pow5_L4.ipynb'
CELL = 'nt-old-plain'
DESCRIPTION = r"""## 旧版随机化 TT-DGMRES 的 L4 复现实验

仅运行下方代码单元。采用 11 月 14 日 formal_extended 中的 plain 组，关闭 M7。
原算例 $12^7$ 等权 Neumann，问题种子 102，三个随机种子为 20261114、20261151、20261188。
不重启，每步最多选 4 个方向，两个独立的正交 TTStack 草图各 480 行，块秩为 8。
保留 KRP 随机截断、秩上限 256 和原始双重停止检验，截断与收敛容差均为 $10^{-8}$。
每次最多 160 步，在线求解软时限 420 秒，基存储上限 512 MiB。

核对 L4 后，先作小规模预热，再按种子顺序串行求解。TT 运算在 L4 上以双精度执行。
沿用 CPU 算例生成、随机数流和 SciPy 小问题求解。GPU 计时边界做同步。
在线时间包含草图构造、解重构、停止检验及原有记录开销。离线误差和 Arnoldi 检查另计。
真实残差通常每 10 步记录一次，达标时间只取实际检查点。
"""

def digest(data):
    return hashlib.sha256(data).hexdigest()

def packed(obj):
    return base64.b64encode(zlib.compress(json.dumps(obj,separators=(',',':')).encode(),9)).decode()

def source(device='cuda', adapted=True):
    cfg = json.loads((ORIG/'protocol.json').read_bytes())
    assert cfg['seeds']==[20261114,20261151,20261188] and cfg['restart'] is None
    files={}
    for k,v in {**cfg['source_sha256'],**cfg['dependency_sha256']}.items():
        parent,name=PureWindowsPath(k).parts[-2:]
        raw=(ORIG/'executed_sources'/(parent+'__'+name)).read_bytes()
        assert digest(raw)==v,k
        if parent==BATCH and name!='engine.py':
            continue
        stem='pytorch_version' if parent=='pytorch_version' else 'experiments/'+parent
        files[stem+'/'+name]=raw.decode('utf-8-sig').replace('\r\n','\n')
    assert len(files)==9
    def edit(name,old,new):
        key,=[x for x in files if x.endswith('/'+name)]
        assert files[key].count(old)==1,(name,old)
        files[key]=files[key].replace(old,new)
    edit('problem_solver.py','BACKEND = Path("pytorch_version")',
         'BACKEND = Path(__file__).resolve().parents[2] / "pytorch_version"')
    if adapted:
        edit('problem_solver.py','    return dict(shape=shape, b=b, reference=reference, action=action,',
             f'''    # Move the completed original problem without regenerating it.
    target = {device!r}
    core.configure_tt(target)
    operator_problem['L_scaled'] = local.to(target)
    b, reference, constant = (x.to(target) for x in (b, reference, constant))
    null_basis = [x.to(target) for x in null_basis]
    operator_cores = [x.to(target) for x in operator_cores]
    return dict(shape=shape, b=b, reference=reference, action=action,''')
        for name in ['random_round.py','sketches.py','fused_sketch.py']:
            edit(name,'.device.type != "cpu"',f'.device.type != "{device}"')
        # Preserve the archived CPU normal generators, including the order
        # and shape of the KRP draws. Only move the sampled factors.
        edit('random_round.py','generator=self.generator)',f'generator=self.generator).to("{device}")')
        for name, shape, owner in [
            ('sketches.py','torch.ones(p, 1, 1','cores'),
            ('bounded_sketches.py','torch.ones(self.blocks, 1, 1','cores'),
            ('bounded_sketches.py','torch.empty(self.blocks, random_left, left','cores'),
            ('fused_sketch.py','torch.ones(blocks, *([1] * (exponent + 2))','vector'),
            ('fused_sketch.py','g.shape[0]','vector')]:
            edit(name,shape+', dtype=torch.float64)',shape+', dtype=torch.float64, device='+owner+'[0].device)')
        edit('engine.py','        orth=SketchSelectOrthogonalizer(common,theta,budget=4)',
             '''        for skmap in (S, theta):
            skmap.cores=tuple(t.to(p['b'].device) for t in skmap.cores)
            skmap.metadata['device']=str(p['b'].device)
        orth=SketchSelectOrthogonalizer(common,theta,budget=4)''')
        edit('engine.py','g.numpy().copy()', 'g.detach().cpu().numpy().copy()')
        key='experiments/'+BATCH+'/engine.py'
        head,tail=files[key].split('def solve(p,cfg,arm,repeat,out):')
        files[key]=head+'''def _stamp():
    if core.get_tt_device().type == 'cuda':
        torch.cuda.synchronize()
    return time.perf_counter()


def solve(p,cfg,arm,repeat,out):'''+tail.replace('time.perf_counter()','_stamp()')
    for filename,src in files.items():
        compile(src,filename,'exec')
    return dict(files=files,config=cfg,audit=json.loads((ORIG/'operator_audit.json').read_bytes()))

RUNNER=r'''from pathlib import Path
import sys, json, hashlib, platform, zlib, base64, time, math
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'experiments'/'tt_m7_comparison_20261114'))
from engine import core, torch, operator_audit, make_problem, solve, np
import scipy
cfg=json.loads((root/'config.json').read_text())
test=sys.argv[1]=='--tiny-cpu'
if not test:
    if not torch.cuda.is_available() or torch.cuda.get_device_name()!='NVIDIA L4':
        raise RuntimeError('NVIDIA L4 required. No alternative device permitted.')
    env=dict(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=str(torch.__version__),
             python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
             threads=torch.get_num_threads(),dtype='float64',memory=torch.cuda.get_device_properties(0).total_memory)
    print('GPU:',env,flush=True)
def no_dense(*args,**kwargs):
    raise AssertionError('full tensor reconstruction is disabled')
core.TTN.dense=no_dense

def readhist(where):
    return [json.loads(line) for line in (where/'history.jsonl').read_text().splitlines()]

def warmup():
    where=root/'tiny'
    p=make_problem(5,3,cfg['problem_seed'])
    assert p['b'].device.type==('cpu' if test else 'cuda')
    ans=solve(p,dict(cfg,maxit=11,n=5,d=3,N=125),'plain',1,where)
    if ans['failure']: raise RuntimeError(ans['failure'])
    assert ans['last_completed_iteration']==11 or ans['status']=='converged_transformed_residual'
    assert ans['m7_calls']==0 and ans['tt_rounds']>0
    print('TINY',ans['last_completed_iteration'],ans['last_metrics']['true_transformed_residual'],flush=True)
    if test:
        num=[(x['iteration'],x['true_transformed_residual'],x['sketched_relative_residual'],x['max_tt_rank']) for x in readhist(where)]
        print('TINY_RECORD',json.dumps(num),flush=True)

warmup()
if test: sys.exit(0)
import gc
gc.collect()
torch.cuda.empty_cache()
p=make_problem(cfg['n'],cfg['d'],cfg['problem_seed'])
expected=json.loads((root/'audit.json').read_text())
observed=operator_audit(p)
for key,value in expected.items():
    if type(value)==float:
        assert math.isclose(value,observed[key],rel_tol=1e-11,abs_tol=1e-13),key
    else:
        assert observed[key]==value,key
assert all(v.device.type=='cuda' and v.dtype==torch.float64 for v in [p['b'],p['reference'],p['constant'],*p['null_basis'],*p['operator_cores']])
assert p['action'](p['b']).device.type=='cuda'
print('AUDIT',observed['N'],observed['problem_seed'],observed['reference_max_rank'],p['b'].device,'OK',flush=True)
for rep,seed in enumerate(cfg['seeds'],1):
    folder=root/('plain_r'+str(rep))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print('START',rep,seed,'plain',flush=True)
    summary=solve(p,cfg,'plain',rep,folder)
    torch.cuda.synchronize()
    peak=torch.cuda.max_memory_allocated()
    hist=readhist(folder)
    packet=dict(env=env,summary=summary,trace=hist,peak_allocated=peak,problem=observed)
    raw=json.dumps(packet,separators=(',',':'),allow_nan=False).encode()
    print('PLAIN_RESULT',rep,hashlib.sha256(raw).hexdigest(),base64.b64encode(zlib.compress(raw,9)).decode(),flush=True)
    print('END',rep,summary['status'],summary['last_completed_iteration'],summary['online_seconds'],summary['last_metrics']['true_transformed_residual'],flush=True)
    if summary['failure']:
        raise RuntimeError(summary['failure'])
print('PLAIN_FINISHED',flush=True)
'''

def emit(folder, payload):
    for p,src in payload['files'].items():
        dest=folder/p
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(src,encoding='utf8')
    for key in ('config','audit'):
        (folder/(key+'.json')).write_text(json.dumps(payload[key]),encoding='utf8')
    (folder/'run_plain.py').write_text(RUNNER,encoding='utf8')

def check():
    tests=[]
    for adapted in (False,True):
        with tempfile.TemporaryDirectory() as temp:
            emit(Path(temp),source('cpu',adapted))
            r=subprocess.run([sys.executable,'-B','run_plain.py','--tiny-cpu'],cwd=temp,
                             stdout=subprocess.PIPE,text=True,check=True)
            print(r.stdout.strip())
            tests.append(r.stdout.split('TINY_RECORD ')[1].strip())
    assert tests[0]==tests[1]
    print('Original and device-adapted small checks match')

LAUNCH=r'''# Run only this cell on NVIDIA L4.
import subprocess, tempfile, sys, base64, zlib, json, hashlib
from pathlib import Path
def replay_plain(payload,signature):
    raw=zlib.decompress(base64.b64decode(payload))
    assert hashlib.sha256(raw).hexdigest()==signature
    data=json.loads(raw)
    with tempfile.TemporaryDirectory(prefix='neumann_plain_') as tmp:
        root=Path(tmp)
        for path,src in data['files'].items():
            dest=(root/path).resolve()
            assert root.resolve() in dest.parents
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(src,encoding='utf8')
        for key in ('config','audit'):
            (root/(key+'.json')).write_text(json.dumps(data[key]),encoding='utf8')
        (root/'run_plain.py').write_text(data['runner'],encoding='utf8')
        print('ARCHIVE',signature,flush=True)
        with subprocess.Popen([sys.executable,'-u','-B','run_plain.py','--l4'],cwd=root,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
            for line in proc.stdout:
                print(line,end='',flush=True)
            if proc.wait()!=0: raise RuntimeError('Check runner output above')
'''
def cell_source():
    data=packed(dict(**source(),runner=RUNNER))
    sig=digest(zlib.decompress(base64.b64decode(data)))
    return LAUNCH+'replay_plain('+repr(data)+','+repr(sig)+')\n'

def append():
    old=NB.read_bytes()
    doc=json.loads(old)
    src=cell_source()
    compile(src,CELL,'exec')
    changes=[dict(cell_type='markdown',source=DESCRIPTION.splitlines(True),metadata={'id':CELL+'-header'}),
             dict(cell_type='code',source=src.splitlines(True),metadata={'id':CELL},outputs=[],execution_count=None)]
    if any(c['metadata']['id']==CELL for c in doc['cells']):
        assert doc['cells'][-1]['metadata']['id']==CELL and not doc['cells'][-1].get('outputs')
        assert doc['cells'][-2]['metadata']['id']==CELL+'-header'
        doc['cells'][-2:]=changes
    else: doc['cells']+=changes
    raw=json.dumps(doc,ensure_ascii=False,indent=1).encode()
    assert NB.read_bytes()==old
    temp=NB.with_suffix('.ipynb.tmp')
    temp.write_bytes(raw)
    temp.replace(NB)
    print('Notebook',len(raw),digest(raw))

def inspect_notebook(data, partial=False):
    doc=json.loads(data)
    cell=doc['cells'][-1]
    assert cell['metadata']['id']==CELL
    assert ''.join(cell['source']).strip()==cell_source().strip()
    stream=''.join(''.join(o.get('text',[])) for o in cell['outputs'])
    lines=stream.splitlines()
    if not partial:
        assert all(o['output_type']!='error' for o in cell['outputs'])
        assert 'PLAIN_FINISHED' in lines
    cfg=source()['config']
    items=[]
    for line in lines:
        if not line.startswith('PLAIN_RESULT '): continue
        _,rep,sha,token=line.split()
        raw=zlib.decompress(base64.b64decode(token))
        assert digest(raw)==sha
        rec=json.loads(raw)
        env,r,h=rec['env'],rec['summary'],rec['trace']
        assert env['gpu']=='NVIDIA L4' and env['dtype']=='float64' and rec['peak_allocated']>0
        assert r['arm']=='plain' and r['m7_calls']==0 and not r['global_dense_allocations']
        assert int(rep)==len(items)+1==r['repeat'] and r['seed']==cfg['seeds'][int(rep)-1]
        assert rec['problem']['problem_seed']==cfg['problem_seed'] and rec['problem']['N']==cfg['N']
        assert r['basis_storage_bytes']<=cfg['basis_bytes'] and r['max_tt_rank']<=cfg['rank_cap']
        assert abs(r['online_seconds']+r['offline_audit_seconds']-r['total_wall_seconds'])<0.1
        assert h[0]['iteration']==0 and h[-1]['iteration']==r['last_completed_iteration']
        assert all(a['iteration']<b['iteration'] and a['elapsed_online_seconds']<b['elapsed_online_seconds']
                   for a,b in zip(h,h[1:]))
        assert all(x['seed']==r['seed'] and math.isfinite(x['true_transformed_residual']) for x in h)
        assert h[-1]['true_transformed_residual']==r['last_metrics']['true_transformed_residual']
        if r['status']=='converged_transformed_residual':
            assert h[-1]['true_transformed_residual']<=cfg['tol'] and h[-1]['sketched_relative_residual']<=cfg['tol']
        items.append(rec)
    if not partial: assert len(items)==len(cfg['seeds'])
    return items

def export(data):
    items=inspect_notebook(data)
    rows=[]
    for rec in items:
        r=rec['summary']
        base=ORIG/('plain_r'+str(r['repeat']))
        cpu=json.loads((base/'summary.json').read_bytes())
        old=[json.loads(x) for x in (base/'history.jsonl').read_text(encoding='utf8').splitlines()]
        assert r['seed']==cpu['seed'] and cpu['arm']=='plain'
        def first(history):
            return next((x['elapsed_online_seconds'] for x in history
                         if x['true_transformed_residual']<=1e-7),None)
        fields=('repeat','seed','status','last_completed_iteration','online_seconds','offline_audit_seconds',
                'total_wall_seconds','max_tt_rank','tt_rounds','basis_storage_bytes')
        rows.append(dict(**{k:r[k] for k in fields},**r['last_metrics'],
                         gpu=rec['env']['gpu'],first_observed_1e7_seconds=first(rec['trace']),
                         sketched_relative_residual=rec['trace'][-1]['sketched_relative_residual'],
                         cpu_online_seconds=cpu['online_seconds'],cpu_first_observed_1e7_seconds=first(old),
                         cpu_final_residual=cpu['last_metrics']['true_transformed_residual'],
                         peak_allocated_bytes=rec['peak_allocated']))
    OUT.mkdir(parents=True,exist_ok=True)
    def table(name,records):
        with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)
    table('summary.csv',rows)
    table('history_raw.csv',[x for rec in items for x in rec['trace']])
    manifest=dict(notebook=NB.name,cell=CELL,notebook_sha256=digest(data),settings=source()['config'],
                  environment=items[0]['env'],problem=items[0]['problem'],
                  timer='Online includes required true residual checks, reconstruction, sketch setup, and original checkpoint writes. Offline diagnostics are reported separately. CUDA synchronized at timing boundaries.',
                  method='plain only. The original problem and CPU RNG streams are retained. TT contractions, QR/SVD and KRP truncation on L4, SciPy small solves on CPU.',
                  first_observed_1e7_seconds='First actual sample at or below 1e-7. Original sampling schedule, typically every 10 iterations.',
                  runs=[rec['summary'] for rec in items])
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n',encoding='utf8')
    for row in rows:
        print(row['seed'],row['status'],row['online_seconds'],row['true_transformed_residual'])


if __name__=='__main__':
    if sys.argv[1:] == ['--check']: check()
    elif sys.argv[1:] == ['--append']: append()
    elif sys.argv[1:] == ['--export']: export(NB.read_bytes())
    else: raise SystemExit(__doc__)
