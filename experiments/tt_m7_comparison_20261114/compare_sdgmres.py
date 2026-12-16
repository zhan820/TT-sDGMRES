"""Append the unrestarted full-vector q=4 companion to the existing L4 chart."""
import sys
import json
import math
import zlib
import tempfile
import base64
import subprocess
from pathlib import Path
import compare_fast_dgmres as fc
from compare_fast_dgmres import NB,digest,packed,emit,extract,OUT,HERE

CELL = 'nt-sdgmres-q4-l4'
TITLE = r"""## 全向量 sDGMRES 与 TT-sDGMRES 的同策略对比

在 NVIDIA L4 上只运行此单元，补测全向量 sDGMRES 一次。前三条曲线沿用上一单元的数据。采用同一 $12^7$ Neumann 算例、双精度、零初值、相同的两份固定正交 TTStack 草图，$s=480$，块秩 8，随机种子 20261145 和 20261173。使用与 TT 版相同的选基代码，求解全部历史基上的小问题后保留系数绝对值最大的 4 项，不再拟合，按辅助草图范数归一化。不重启，不做 TT 截断。

每十个方向或模型残差达标时重构解，草图和真实相对变换残差都不超过 $10^{-8}$ 才判定成功。初始化、两份草图、历史方向选择、基向量传输、重构和双重检查均计入净时间。较早的完整基向量保存在主存，GPU 保留最近 58 个。独立算子和草图复核另计。稠密向量上仅以 TT 结构存储随机映射，不对未知量作低秩压缩。
"""


def payload(device='cuda'):
    obj=fc.payload(device)
    obj['methods']=['sdgmres']
    f=obj['files']
    for name in ('full_sdgmres.py','full_stack.py'):
        f[name]=(HERE/name).read_text(encoding='utf8')
    marker='    def execute(p,opts,where,tiny):'
    f['four_runner.py']=fc.amend(f['four_runner.py'],marker,marker+"""
        if method=='sdgmres':
            from full_sdgmres import run_full
            return run_full(p,opts,tiny)""")
    for k,src in f.items():
        compile(src,k,'exec')
    return obj


def code():
    src=fc.code().rsplit('\nrun_fast_full_l4(',1)[0]
    src=src.replace('run_fast_full_l4','run_sd_full_l4').replace('FAST_','SD_')
    src=fc.amend(src,"'fast_dgmres.py'):","'fast_dgmres.py','full_stack.py','full_sdgmres.py'):")
    raw=packed(payload())
    sha=digest(zlib.decompress(base64.b64decode(raw)))
    src+='\nrun_sd_full_l4('+repr(raw)+','+repr(sha)+')\n'
    compile(src,CELL,'exec')
    return src


def check():
    assert len(code())>5000
    with tempfile.TemporaryDirectory() as tmp:
        emit(Path(tmp),payload('cpu'))
        subprocess.run([sys.executable,'-B','-u','four_runner.py','sdgmres','--tiny-cpu'],
                       cwd=tmp,check=True)
        subprocess.run([sys.executable,'-B','-c',"""
from four_runner import make_problem, json, torch
from full_sdgmres import run_full, BasisStore, Vector, np
for capacity in (2,6,9,58):
    torch.manual_seed(capacity)
    src=torch.randn(111,64,dtype=torch.float64)
    store=BasisStore(src[0],capacity,len(src))
    for i,row in enumerate(src):
        store.append(Vector(row.clone()))
        c=np.cos(np.arange(i+1))
        torch.testing.assert_close(store.reconstruct(c),src[:i+1].T@torch.from_numpy(c),rtol=1e-12,atol=1e-13)
        for j in [0,i//2,i]: assert torch.equal(src[j],store.items[j].data)
print('444 storage and reconstruction comparisons passed')
p=make_problem(7,4,102)
cfg=json.load(open('config.json'))
r=run_full(p,cfg,True)
print('CPU', r['status'],r['steps'],r['dense_check'],r['sketch']['verification'])
assert r['status']=='converged' and r['dense_check']<=1e-8 and r['sketch_residual']<=1e-8
assert len(r['selection']['indices'])==r['steps']-1 and r['memory']['host_basis_rows']>0
"""],cwd=tmp,check=True)


def append():
    data=NB.read_bytes()
    fc.inspect(data)
    doc=json.loads(data)
    if doc['cells'][-1]['metadata']['id']==CELL:
        assert not doc['cells'][-1].get('outputs')
        doc['cells']=doc['cells'][:-2]
    assert doc['cells'][-1]['metadata']['id']==fc.CELL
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
    ref=fc.inspect(data)
    doc=json.loads(data)
    cell,=[c for c in doc['cells'] if c['metadata']['id']==CELL]
    assert ''.join(cell['source']).strip()==code().strip()
    lines,rec=extract(cell,'RESULT4')
    if partial and not rec:
        return []
    assert 'SD_FINISHED []' in lines
    r,=rec
    assert r['method']=='sdgmres' and r['problem']['N']==12**7
    assert r['problem']['operator']==ref[0]['problem']['operator'] and r['problem']['index']==1
    assert r['rhs_sha256']==ref[0]['rhs_sha256'] and r['problem']['problem_seed']==102
    assert r['env']['gpu']=='NVIDIA L4' and r['env']['dtype']=='torch.float64'
    assert r['seed']==ref[-1]['seed']==20261114 and r['restart'] is None and r['tt_rounds']==0
    assert r['sketch']['seeds']==[r['seed']+31,r['seed']+59]
    assert r['sketch']['rows']==480 and r['sketch']['block_rank']==8
    assert max(r['sketch']['verification'])<1e-11
    assert r['selection']['q']==4 and r['selection']['algorithm']=='sketch_select_pinv'
    for i,ids in enumerate(r['selection']['indices'],1):
        assert len(set(ids))==len(ids)==min(i,4) and min(ids)>=0 and max(ids)<i
    assert r['peak_basis_bytes']==8*12**7*r['steps']
    assert r['peak_basis_bytes']==r['memory']['host_basis_bytes']+r['memory']['gpu_basis_bytes']
    assert abs(r['dense_check']-r['residual'])<5e-12
    assert all(math.isfinite(r[k]) and r[k]>=0 for k in
               ('online','extra','verification_seconds','dense_check','residual','rel_error'))
    if r['status']=='converged':
        assert max(r['dense_check'],r['residual'],r['sketch_residual'])<=1e-8
        assert len(r['selection']['indices'])==r['steps']-1
    tr=r['trace']
    assert tr[0]['residual']==1 and tr[0]['step']==0 and tr[-1]['step']==r['steps']
    assert all(u['seconds']<v['seconds'] and u['step']<v['step'] for u,v in zip(tr,tr[1:]))
    return rec


def export(data):
    inspect(data)
    fc.export(data)


if __name__=='__main__':
    opts=[o for o in sys.argv[1:] if o!='--l4']
    if opts==['--check']: check()
    elif opts==['--append']: append()
    elif opts==['--export']: export(NB.read_bytes())
    else: raise SystemExit('Choose --check, --append or --export')
