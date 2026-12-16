"""Build and verify the L4 paired DGMRES optimization benchmark."""
import sys
import csv
import json
import math
import subprocess
import tempfile
import base64
import zlib
from pathlib import Path

if '--l4' not in sys.argv:
    sys.argv.append('--l4')
import round_a100 as rr
from compare_four import NB, digest, packed, emit
from compare_a100 import extract

HERE = Path(__file__).resolve().parent
OUT = rr.OUT.parent/'fast_DGMRES_L4'
CELL = 'nt-fast-dgmres-l4'
LABELS = {'fast_dgmres':'DGMRES(40) optimized', 'dgmres':'DGMRES(40)',
          'tt_sdgmres':'TT-sDGMRES predictive KRP'}
FILES = ['fast_givens.py','fast_stencil.py','fast_dgmres.py']
TITLE = r"""## L4 上的全向量 DGMRES 优化对比

只运行下一格，自动核对 NVIDIA L4。三种方法使用同一等权 $12^7$ Neumann 算例、零初值和双精度。核对右端项哈希，均要求原空间相对变换残差不超过 $10^{-8}$。每种方法在独立进程中预热，正式运行一次。只在原始实现和优化实现之间比较 DGMRES 的加速比。

两个 DGMRES 均重启，最多 40 个修正方向。原实现使用 MGS。优化实现保留完整基，使用批量 CGS，投影后范数降至投影前的 $1/\sqrt{2}$ 或以下时再正交化一次。另采用融合七维差分、预分配基和增量 Givens QR。优化版先在真实网格上与独立差分算子核对右端项和随机输入，预热和编译单列。TT-sDGMRES 复用前一轮的预测式 KRP 截断与 TTStack 设置。

累计净时间包含求解所需的初始化、算子乘、正交化、最小二乘、重构及必要的真实残差检查。每十个方向额外采集的诊断和求解后独立全向量复核分别计时。结果由 compare_fast_dgmres.py 校验后导出。
"""


def amend(src, a, b):
    assert src.count(a)==1, a
    return src.replace(a,b)


def payload(device='cuda'):
    obj=rr.payload(device)
    obj['methods']=list(LABELS)
    f=obj['files']
    for name in FILES:
        f[name]=(HERE/name).read_text(encoding='utf8')
    name='compare_baselines.py'
    src=f[name].replace("('dgmres', 'tt_dgmres')","('dgmres', 'tt_dgmres', 'fast_dgmres')")
    src=src.replace("method == 'dgmres'","method in ('dgmres','fast_dgmres')")
    src=amend(src, "    if device.type == 'cuda':\n        torch.cuda.synchronize(device)\n        torch.cuda.reset_peak_memory_stats(device)",
        """    execute, setup = _solve, {}
    if method == 'fast_dgmres':
        from fast_dgmres import solve as execute, warm_stencil
        setup = warm_stencil(stencil, data['b_full'])
        print('STENCIL_TEST',setup,flush=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)""")
    src=amend(src, 'out = _solve(method, data, opts)', 'out = execute(method, data, opts)')
    f[name]=amend(src, 'probe_interval=10, device=str(device))',
                    "probe_interval=10, device=str(device), optimization=dict(**setup,**stats.get('optimized',{})))")
    f['four_runner.py']=amend(f['four_runner.py'],"('dgmres','tt_dgmres')",
                                      "('dgmres','tt_dgmres','fast_dgmres')")
    for k,src in f.items():
        compile(src,k,'exec')
    return obj


def code():
    src=rr.code().rsplit('\nrun_round_l4(',1)[0]
    src=src.replace('run_round_l4','run_fast_full_l4').replace('ROUND_','FAST_')
    src=amend(src,"'four_runner.py','product_space.py'):",
              "'four_runner.py','product_space.py',"+','.join(map(repr,FILES))+"):")
    raw=packed(payload())
    sha=digest(zlib.decompress(base64.b64decode(raw)))
    src+='\nrun_fast_full_l4('+repr(raw)+','+repr(sha)+')\n'
    compile(src,CELL,'exec')
    return src


def check():
    assert len(code())>5000
    with tempfile.TemporaryDirectory() as tmp:
        emit(Path(tmp),payload('cpu'))
        for method in LABELS:
            subprocess.run([sys.executable,'-B','-u','four_runner.py',method,'--tiny-cpu'],
                           cwd=tmp,check=True)
        # A multi-cycle small test, exercising diagnostics and the actual stopping path.
        subprocess.run([sys.executable,'-B','-c',"""
from four_runner import make_problem, baseline, json
p=make_problem(9,4,102)
cfg=json.load(open('config.json'))
a,b=[baseline(p,cfg,k,smoke=True) for k in ['dgmres','fast_dgmres']]
for r in (a,b):
    print('CPU check', r['method'],r['steps'],r['cycles'],r['dense_check'],r['rel_error'])
    assert r['status']=='converged' and r['dense_check']<1e-8
assert a['steps']==b['steps'] and abs(a['dense_check']-b['dense_check'])<1e-12
assert abs(a['rel_error']-b['rel_error'])<1e-9
"""],cwd=tmp,check=True)


def append():
    data=NB.read_bytes()
    rr.inspect(data)
    doc=json.loads(data)
    if doc['cells'][-1]['metadata']['id']==CELL:
        assert not doc['cells'][-1].get('outputs')
        doc['cells']=doc['cells'][:-2]
    assert doc['cells'][-1]['metadata']['id']==rr.CELL
    doc['cells'].extend([dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),
                             source=TITLE.splitlines(True)),
                         dict(cell_type='code',metadata=dict(id=CELL),source=code().splitlines(True),
                             outputs=[],execution_count=None)])
    raw=json.dumps(doc,ensure_ascii=False,indent=1).encode()
    assert json.loads(raw)['cells'][:-2]==json.loads(data)['cells'][:len(doc['cells'])-2]
    assert NB.read_bytes()==data
    tmp=NB.with_suffix('.ipynb.tmp')
    tmp.write_bytes(raw)
    tmp.replace(NB)
    print(len(doc['cells']),digest(raw))


def inspect(data,partial=False):
    ref=rr.inspect(data)
    doc=json.loads(data)
    cell,=[c for c in doc['cells'] if c['metadata']['id']==CELL]
    assert ''.join(cell['source']).strip()==code().strip()
    lines,rec=extract(cell,'RESULT4')
    assert [r['method'] for r in rec]==list(LABELS)[:len(rec)]
    if not partial:
        assert 'FAST_FINISHED []' in lines and len(rec)==3
    for r in rec:
        assert r['env']['gpu']=='NVIDIA L4' and r['env']['dtype']=='torch.float64'
        assert r['problem']['N']==12**7 and r['problem']['problem_seed']==102
        assert r['problem']['operator']==ref[0]['problem']['operator'] and r['problem']['index']==1
        assert r['rhs_sha256']==ref[0]['rhs_sha256']
        assert abs(r['online']+r['extra']-r['wall'])<.001
        assert all(math.isfinite(r[k]) and r[k]>=0 for k in
                   ('online','extra','verification_seconds','dense_check','residual','rel_error'))
        assert abs(r['dense_check']-r['residual'])<5e-12
        if r['status']=='converged':
            assert max(r['dense_check'],r['residual'])<=1e-8
        if r['method']=='tt_sdgmres':
            assert r['seed']==20261114 and r['stages'][0]['stage']=='plain'
            assert r['stages'][0]['local_round_stats']['predicted_splits']>0
            if r['status']=='converged':
                assert r['trace'][-1]['sketch_residual']<=1e-8
        else:
            assert r['settings']==ref[0]['settings'] and r['probe_interval']==10
            if r['method']=='fast_dgmres':
                opt=r['optimization']
                assert max(opt['stencil_random_error'],opt['stencil_rhs_error'])<5e-14
                assert opt['matvec']=='fused Triton' and opt['restart']==40
        tr=r['trace']
        assert tr[0]['residual']==1 and tr[0]['step']==0 and tr[-1]['step']==r['steps']
        assert abs(tr[-1]['residual']-r['residual'])<1e-13
        assert all(u['seconds']<v['seconds'] and u['step']<v['step'] for u,v in zip(tr,tr[1:]))
    return rec


def export(data):
    rec=inspect(data)
    supplemental = {}
    if any(c['metadata'].get('id')=='nt-sdgmres-q4-l4' and c.get('outputs')
           for c in json.loads(data)['cells']):
        import compare_sdgmres as sd
        rec.extend(sd.inspect(data))
        supplemental=dict(cell=sd.CELL,notes=sd.TITLE,
            sources={k:digest(v.encode()) for k,v in sd.payload()['files'].items()})
    OUT.mkdir(exist_ok=True)
    summaries, ticks=[],[]
    for r in rec:
        extra_run=r['method']=='sdgmres'
        session='supplement' if extra_run else 'paired'
        method='sDGMRES q4' if extra_run else LABELS[r['method']]
        ndir=r.get('correction_directions',r['steps'])
        summaries.append(dict(session=session,method=method,gpu=r['env']['gpu'],
            status=r['status'],directions=ndir,cycles=r.get('cycles',''),
            arnoldi_steps=r['steps'] if 'cycles' in r else '',
            online=r['online'],extra=r['extra'],wall=r['wall'],
            verification_seconds=r['verification_seconds'],residual=r['residual'],
            dense_check=r['dense_check'],rel_error=r['rel_error'],
            peak_basis_MiB=r['peak_basis_bytes']/2**20,
            peak_allocated_GiB=r['peak_allocated_bytes']/2**30,
            stencil_setup_seconds=r.get('optimization',{}).get('stencil_setup_seconds','')))
        done=0
        for t in r['trace']:
            at=done+t['correction_dim'] if 'cycles' in r else t['step']
            ticks.append(dict(session=session,method=method,step=t['step'],directions=at,
                seconds=t['seconds'],residual=t['residual'],kind=t['kind']))
            if t['kind']=='solver_check':
                done=at
        assert ticks[-1]['directions']==ndir
        print(method,r['status'],r['online'],r['residual'],r['dense_check'],r.get('optimization',{}))
    for filename,values in [('summary',summaries),('trace',ticks)]:
        with (OUT/(filename+'.csv')).open('w',encoding='utf-8-sig',newline='') as out:
            w=csv.DictWriter(out,fieldnames=list(values[0]))
            w.writeheader()
            w.writerows(values)
    meta=dict(notebook=NB.name,notebook_sha256=digest(data),cell=CELL,records=rec,
              rhs_sha256=rec[0]['rhs_sha256'],notes=TITLE,config=payload()['config'],
              sources={k:digest(v.encode()) for k,v in payload()['files'].items()},
              supplement=supplemental)
    (OUT/'manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf8')


if __name__=='__main__':
    opts=[o for o in sys.argv[1:] if o!='--l4']
    if opts==['--check']: check()
    elif opts==['--append']: append()
    elif opts==['--export']: export(NB.read_bytes())
    else: raise SystemExit('Choose --check, --append or --export')

