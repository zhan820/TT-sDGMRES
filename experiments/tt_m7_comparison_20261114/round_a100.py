"""Package and verify paired TT-round experiments. Use --l4 for the L4 run."""
import base64
import csv
import json
import math
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import compare_a100 as prior
from compare_four import NB, digest, packed, emit

HERE = Path(__file__).resolve().parent
GPU = 'L4' if '--l4' in sys.argv[1:] else 'A100'
CELL = 'nt-round-'+GPU.lower()
OUT = prior.OUT.parent/('round_'+GPU)
REFERENCE = prior.old if GPU == 'L4' else prior
METHODS = ['dgmres', 'tt_sdgmres']
TITLE = r"""## A100 上的 TT-round 优化与重启 DGMRES 对照

只运行下一格。分别预热后，在同一张 A100 上用独立进程依次运行 DGMRES(40) 和优化后的 TT-sDGMRES。保留等权 $12^7$ Neumann 问题、种子 102、双精度和零初值。核对右端项的 SHA-256。

TT-sDGMRES 沿用种子 20261114、两个 480 行的 TTStack 草图、块秩 8 和每步最多 4 个历史方向。KRP 截断改为在 GPU 上生成高斯因子，初始采样量与增量均为 32 列。分别按上一次基向量与解重构的各阶 TT 秩预测采样量。每个截断位置用 16 列预选秩，另用 16 列独立检验。新旧截断的随机数序列不同。截断容差 $10^{-8}$，安全系数 0.5，秩上限 256，基存储上限 512 MiB。

原空间停止容差 $10^{-8}$，TT 方法还检查草图残差。累计净时间包括建草图、正交化、采样、截断、重构与必要的停止检验。额外诊断与最终全向量复核另计。外层计时边界同步 CUDA。截断内部用主机分项计时。每个方法实测一次。
""".replace('A100',GPU)


def payload(device='cuda'):
    if GPU == 'L4':
        p = prior.old.bundle(device)
        marker = "    print('START',method,"
        worker = p['files']['four_runner.py']
        assert worker.count(marker) == 1
        p['files']['four_runner.py'] = worker.replace(marker,
            "    assert rhs_hash=="+repr(prior.full.prior()['rhs_sha256'])+"\n"+marker)
    else:
        p = prior.payload(device)
    p['methods'] = METHODS
    files = p['files']
    engine, = [k for k in files if k.endswith('/engine.py')]
    krp, = [k for k in files if k.endswith('/random_round.py')]
    constructor = 'initial_block=8, increment=8'
    assert files[engine].count(constructor) == 1
    files[engine] = files[engine].replace(constructor, 'initial_block=32, increment=32')
    files[krp] = (HERE/'fast_round.py').read_text(encoding='utf8')
    # The solution, checks, diagnostics, timing boundaries and FP64 data
    # remain in the same code paths as the previous A100 experiment.
    for name, source in files.items():
        compile(source, name, 'exec')
    return p


def code():
    launcher = prior.code().rsplit('\ncomplete_a100(', 1)[0]
    launcher = launcher.replace('complete_a100', 'run_round_a100').replace('A100_', 'ROUND_')
    if GPU == 'L4':
        launcher = launcher.replace("if 'A100' not in name:", "if name != 'NVIDIA L4':")
        launcher = launcher.replace('A100','L4').replace('--a100','--l4').replace('run_round_a100','run_round_l4')
    block = packed(payload())
    sha = digest(zlib.decompress(base64.b64decode(block)))
    src = launcher+'\nrun_round_'+GPU.lower()+'('+repr(block)+','+repr(sha)+')\n'
    compile(src, CELL, 'exec')
    return src


def references(data):
    old = json.loads((REFERENCE.OUT/'manifest.json').read_bytes())
    if GPU == 'L4':
        assert REFERENCE.inspect_notebook(data) == old['records']
    else:
        assert prior.inspect(data) == old['records']
    return {r['method']:r for r in old['records'] if r['method'] in METHODS}


def check():
    references(NB.read_bytes())
    b = payload('cpu')
    assert len(code()) > 5000
    with tempfile.TemporaryDirectory() as tmp:
        emit(Path(tmp), b)
        for method in METHODS:
            subprocess.run([sys.executable, '-u', '-B', 'four_runner.py', method, '--tiny-cpu'],
                           cwd=tmp, check=True)


def append():
    original = NB.read_bytes()
    references(original)
    doc = json.loads(original)
    # Reuse the prepared, unexecuted pair when only the requested GPU changes.
    before = len(doc['cells'])
    if doc['cells'][-1]['metadata']['id'] in ('nt-round-a100','nt-round-l4') and not doc['cells'][-1].get('outputs'):
        assert doc['cells'][-2]['metadata']['id']==doc['cells'][-1]['metadata']['id']+'-header'
        before -= 2
        doc['cells'] = doc['cells'][:before]
    assert all(c['metadata']['id'] != CELL for c in doc['cells'])
    doc['cells'].extend([
        dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=TITLE.splitlines(True)),
        dict(cell_type='code',metadata=dict(id=CELL),source=code().splitlines(True),
             outputs=[],execution_count=None)])
    doc['metadata']['colab']['gpuType'] = GPU
    raw = json.dumps(doc,ensure_ascii=False,indent=1).encode()
    assert json.loads(raw)['cells'][:-2] == json.loads(original)['cells'][:before]
    assert NB.read_bytes() == original
    tmp = NB.with_suffix('.ipynb.tmp')
    tmp.write_bytes(raw)
    tmp.replace(NB)
    print('Notebook',len(raw),digest(raw))


def inspect(data,partial=False):
    old = references(data)
    doc = json.loads(data)
    cell, = [c for c in doc['cells'] if c['metadata']['id']==CELL]
    assert ''.join(cell['source']).strip()==code().strip()
    lines, records = prior.extract(cell,'RESULT4')
    assert [r['method'] for r in records]==METHODS[:len(records)]
    if not partial:
        assert len(records)==2 and 'ROUND_FINISHED []' in lines
    for r in records:
        prev = old[r['method']]
        assert GPU in r['env']['gpu'] and r['env']['dtype']=='torch.float64'
        if GPU=='L4': assert r['env']['gpu']=='NVIDIA L4'
        assert r['env']['gpu']==records[0]['env']['gpu']
        assert r['problem']['N']==12**7 and r['problem']['operator']==prev['problem']['operator']
        assert r['problem']['index']==1 and r['problem']['problem_seed']==102
        assert r['rhs_sha256']==prev['rhs_sha256']
        assert abs(r['online']+r['extra']-r['wall'])<.001
        assert abs(r['dense_check']-r['residual'])<5.e-12
        assert all(math.isfinite(r[k]) and r[k]>=0. for k in
                   ['online','extra','residual','rel_error','verification_seconds'])
        trace = r['trace']
        assert trace[0]['step']==0 and trace[0]['residual']==1 and trace[-1]['step']==r['steps']
        assert all(u['seconds']<v['seconds'] and u['step']<v['step'] for u,v in zip(trace, trace[1:]))
        assert abs(trace[-1]['residual']-r['residual'])<1.e-13 and trace[-1]['seconds']<=r['online']+.001
        if r['status']=='converged':
            assert max(r['dense_check'],r['residual'])<=1.e-8
        if r['method']=='dgmres':
            assert r['settings']==prev['settings'] and r['probe_interval']==10
        else:
            s, = r['stages']
            assert r['seed']==20261114 and s['m7_calls']==0 and s['stage']=='plain'
            assert s['stage_tolerance']==1.e-8 and r['steps']<=160
            if r['status']=='converged':
                assert trace[-1]['sketch_residual']<=1.e-8
            for key in ('local_round_stats','final_round_stats'):
                stats = s[key]
                assert stats['generator_device'].startswith('cuda')
                assert stats['increment']==stats['initial_block']==32 and stats['probe_columns']==16
                assert stats['safety_factor']==.5 and stats['failures']==0
                assert stats['predicted_splits']>0 and stats['max_output_rank']<=256
    return records


def export(data):
    pair = inspect(data)
    old = references(data)
    OUT.mkdir(exist_ok=True)
    rows,trace = [],[]
    for session,records in [('previous',list(old.values())),('paired',pair)]:
        for r in records:
            method = r['method']
            label = 'DGMRES(40)' if method=='dgmres' else (
                'TT-sDGMRES KRP' if session=='previous' else 'TT-sDGMRES predictive KRP')
            stats = [] if method=='dgmres' else [r['stages'][0][key]
                                                  for key in ('local_round_stats','final_round_stats')]
            row = dict(session=session,method=label,gpu=r['env']['gpu'],status=r['status'],
                       directions=r.get('correction_directions',r['steps']),online=r['online'],
                       extra=r['extra'],wall=r['wall'],verification_seconds=r['verification_seconds'],
                       residual=r['residual'],dense_check=r['dense_check'],rel_error=r['rel_error'],
                       peak_basis_MiB=r['peak_basis_bytes']/2**20,peak_allocated_GiB=r['peak_allocated_bytes']/2**30,
                       peak_rank=r['peak_rank'],basis_round_seconds=stats[0]['seconds'] if stats else '',
                       solution_round_seconds=stats[1]['seconds'] if stats else '')
            for key in ('calls','validation_tests','basis_expansions','failed_validation_tests'):
                row[key]=sum(s[key] for s in stats) if stats else ''
            rows.append(row)
            print(session,label,r['status'],r['online'],r['residual'],r['dense_check'])
            for t in r['trace']:
                ndir=t['step'] if stats else max(0,t['cycle']-1)*r['settings']['m']+t['correction_dim']
                trace.append(dict(session=session,method=label,step=t['step'],directions=ndir,
                                  seconds=t['seconds'],residual=t['residual'],kind=t['kind']))
            assert trace[-1]['directions']==row['directions']
    for name,values in [('summary',rows),('trace',trace)]:
        with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]))
            w.writeheader()
            w.writerows(values)
    doc=dict(notebook=NB.name,notebook_sha256=digest(data),cell=CELL,records=pair,
             reference_cell=REFERENCE.CELL,reference=old,rhs_sha256=pair[0]['rhs_sha256'],
             fast_round_sha256=digest((HERE/'fast_round.py').read_text(encoding='utf8').encode()),
             config=payload()['config'],notes=TITLE)
    (OUT/'manifest.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    opts=[arg for arg in sys.argv[1:] if arg!='--l4']
    if opts==['--check']: check()
    elif opts==['--append']: append()
    elif opts==['--export']: export(NB.read_bytes())
    else: raise SystemExit('Select --check, --append or --export')
