"""Build the shared Colab cell, run a CPU smoke check, verify the saved GPU run."""
import base64, inspect, json, zlib, re
from pathlib import Path
import chain_rows as rows
from chain_rows import NB, digest, packed, save, change
from suite_solver import add_solver_files

CELL='four-suite-12pow7'
RETRY='four-suite-recover-12pow7'
OUT=rows.OUT.parent/'four_suite_12pow7'
CASES=('poisson','convection','birth','jordan')
ARMS=('dgmres','dgmres40','hist','q4','aux100','both100','two8','two16','two32',
      'l2','p5','p8','p11','x5','x11','orig','det')
HEADER=r"""## 七维四算例的 DGMRES 与 TT-sDGMRES 对比

仅运行下方单元。Neumann–Poisson、奇异对流扩散、独立生灭过程、Jordan 耦合系统均为 $12^7$，指标分别为 1、1、1、3。最后一例的首模分成九维正则块和三维零特征值 Jordan 块。测试 FP64、零初值、300 个修正方向或净计时 1000 秒。主草图与辅助草图默认均为 480 行 TTStack，块秩 8。TT 截断容差 $10^{-8}$，各连接秩至多 200，超限截到 200 后继续。所有 TT 方案均不重启。

- dgmres 和 dgmres40 为不重启和重启长度 40 的全向量 DGMRES。显存不足时将后续整块基向量保存在主机内存，传输时间计入求解。
- det、orig、hist 均只对最近一个方向正交化，依次采用确定性 QR/SVD、原始随机 KRP、历史秩预测 KRP。其余 TT 版本都用历史秩预测。l2 使用最近两个方向。
- q4 按辅助草图选择至多四个方向。aux100 将辅助行数改为 100，both100 将两种草图均改为 100。two8、two16、two32 先从基矩阵列中抽取 8、16、32 个候选，再选择至多四个方向。
- p5、p8、p11 为普通张量积 Krylov 投影，x5、x11 为扩展投影，均结合 q4。数字是每维宽度上限。对称 Neumann 右端的可达子空间每维最多六维。Jordan 保留整个首模，其他模从右端展开的列空间出发。

每 10 步、小问题达标或到达上限时，用原空间 $\|A^a(b-Ax)\|_2/\|A^ab\|_2$ 检查，容差 $10^{-8}$。TT 还要求草图残差达标。计时含投影、建基、TT 截断、重构、提升和必要残差检查，预热、附加诊断和独立终值复核另计。固定种子 20261114。各组结果附 SHA-256 校验值。"""


def payload(small=False):
    obj=rows.payload(small)
    c=obj['config']
    c.update(seed=20261114,round_eps=1.e-8,solution_eps=1.e-8,cases=CASES,arms=ARMS)
    if small:
        c.update(n=5,d=3,N=125,rank_cap=10,maxit=5,period=3)
    f=obj['files']
    add_solver_files(f,small)
    for fn in ['suite_models.py','suite_dense.py','suite_projection.py','suite_worker.py']:
        f[fn]=Path(__file__).with_name(fn).read_text(encoding='utf8')
    for key,text in f.items():
        compile(text,key,'exec')
    return obj


def launch(blob,sha):
    import base64, hashlib, json, os, subprocess, sys, tempfile, zlib
    from pathlib import Path
    pkg=zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(pkg).hexdigest()==sha
    job=json.loads(pkg)
    cfg=job['config']
    small=cfg['device']=='cpu'
    if not small:
        card=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).strip()
        print('SUITE_GPU',card,flush=True)
        assert any(x in card for x in ('A100','L4','T4')),card
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
               PYTHONIOENCODING='utf-8',PYTORCH_ALLOC_CONF='expandable_segments:True')
    with tempfile.TemporaryDirectory(prefix='four_suite_') as t:
        root=Path(t)
        for name,text in job['files'].items():
            path=root/name
            assert root in path.resolve().parents
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text(text,encoding='utf8')
        (root/'config.json').write_text(json.dumps(cfg),encoding='utf8')
        proc=subprocess.Popen([sys.executable,'-u','-B','suite_worker.py'],cwd=root,env=env,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
        records=[]
        for line in proc.stdout:
            if line.startswith('SUITE_RECORD '):
                _,case,method,h,b=line.split()
                data=zlib.decompress(base64.b64decode(b))
                assert hashlib.sha256(data).hexdigest()==h
                records.append(json.loads(data))
            print(line,end='',flush=True)
        if proc.wait():
            raise RuntimeError('Suite worker exited with status '+str(proc.returncode))
    return records


def verify(records,cases,arms):
    import math
    assert len({r['env']['gpu'] for r in records})==1
    got={(r['case'],r['method']) for r in records}
    missing={(c,m) for c in cases for m in arms}-got
    if missing:
        raise ValueError('Missing '+repr(sorted(missing)))
    assert len(got)==len(records)==len(arms)*len(cases)
    for case in cases:
        rr=[r for r in records if r['case']==case]
        for k in ('rhs_hash','operator_hash'):
            assert len({r['problem'][k] for r in rr})==1
        for r in rr:
            c=r['config']
            assert c['N']==12**7 and c['maxit']==300 and c['seconds']==1000
            assert r['problem']['index']==(3 if case=='jordan' else 1)
            assert 0<r['steps']<=300 and r['online']>0
            assert math.isfinite(r['dense_check'])
            tr=r['trace']
            assert tr[0]['step']==0 and tr[0]['residual']==1
            assert all(a['step']<b['step'] and a['seconds']<=b['seconds'] for a,b in zip(tr,tr[1:]))
            assert tr[-1]['step']==r['steps'] and tr[-1]['residual']==r['residual']
            if r['status']=='converged':
                assert max(r['residual'],r['dense_check'])<=1.e-8
            if not r['method'].startswith('dgmres'):
                assert len(r['basis_ranks'])==r['steps']
                assert r['peak_rank']<=200
    print('SUITE_VERIFIED',len(records),records[0]['env']['gpu'],flush=True)


def source(small=False):
    blob=packed(payload(small))
    sha=digest(zlib.decompress(base64.b64decode(blob)))
    body=inspect.getsource(launch)+'\n'+inspect.getsource(verify)
    body+='\nsuite_records=launch('+repr(blob)+','+repr(sha)+')\n'
    if not small:
        body+=f'verify(suite_records,{CASES!r},{ARMS!r})\n'
    compile(body,CELL,'exec')
    return body


def retry_job(pairs,small=False):
    # All changes act only at a previously fatal boundary. The upper rank
    # bound is min(200, row count, column count, incoming representation).
    obj=payload(small)
    files=obj['files']
    obj['config']['only']=pairs
    obj['config']['cases']=sorted(set(c for c,s in pairs))
    change(files,'suite_worker.py',"        for name in job['arms']:", """        for name in job['arms']:
            if [case,name] not in job['only']:
                continue""")
    change(files,'original_krp.py','                if q.shape[1] == cap == self.max_rank:', '''                if q.shape[1] == cap:
                    if cap!=self.max_rank:
                        self.stats['natural_cap_failures']=self.stats.get('natural_cap_failures',0)+1
                        self.stats['last_natural_cap']=cap
                        self.stats['max_natural_ratio']=max(self.stats.get('max_natural_ratio',0.),estimate/max(1.e-300,threshold))''')
    key,=[k for k in files if k.endswith('/random_round.py')]
    change(files,key,"""                        # A failure at a smaller geometric or input-rank limit
                        # is not an intentional truncation at the user limit.
                        raise RandomRoundFailure(f'KRP validation failed at natural rank {cap} on split {k}: {estimate} > {threshold}')""",
        """                        self.stats['natural_cap_failures']=self.stats.get('natural_cap_failures',0)+1
                        self.stats['last_natural_cap']=cap
                        self.stats['max_natural_ratio']=max(self.stats.get('max_natural_ratio',0.),estimate/max(1.e-300,threshold))""")
    for fn,text in files.items():
        compile(text,fn,'exec')
    return obj


def retry_source(pairs,small=False):
    blob=packed(retry_job(pairs,small))
    sha=digest(zlib.decompress(base64.b64decode(blob)))
    body=inspect.getsource(launch)+'\n'+inspect.getsource(verify)
    body+='\nrepaired_records=launch('+repr(blob)+','+repr(sha)+')\n'
    if not small:
        body+=f"assert len(repaired_records)=={len(pairs)}\n"
        body+="print('RECOVERY_COMPLETE',len(repaired_records))\n"
        body+="if 'suite_records' in globals():\n"
        body+=f"    verify(suite_records+repaired_records,{CASES!r},{ARMS!r})\n"
    compile(body,RETRY,'exec')
    return body


def recover(path):
    old=NB.read_bytes()
    nb=json.loads(path.read_bytes())
    cell=nb['cells'][-1]
    assert cell['metadata']['id']==CELL
    assert ''.join(cell['source']).strip()==source().strip()
    for a,b in zip(json.loads(old)['cells'],nb['cells']):
        assert a['metadata']['id']==b['metadata']['id']
        assert ''.join(a['source']).strip()==''.join(b['source']).strip()
    logs=''.join(''.join(o.get('text',[])) for o in cell['outputs'])
    assert 'SUITE_FINISHED' in logs
    got=set(re.findall(r'SUITE_RECORD (\w+) (\w+)',logs))
    missing=sorted({(c,m) for c in CASES for m in ARMS}-got)
    assert missing and set(missing)==set(re.findall(r'SUITE_FAILED (\w+) (\w+)',logs))
    title='## 补算达到展开矩阵秩上限的配置\n\n'
    title+='以下组合在原批次中遇到展开秩上限，单独补算。'+str(missing)+'。\n\n'
    title+='当局部展开的行数、列数或输入表示已将可用秩限制在 200 以下时，基已达到可用上限而独立检验仍未通过，则保留全部已得方向并记录强制截断。原问题收敛判据、计时、随机种子和其余设置不变。本单元可独立运行。'
    nb['cells'].extend([dict(cell_type='markdown',metadata=dict(id=RETRY+'-header'),source=title.splitlines(True)),
        dict(cell_type='code',metadata=dict(id=RETRY),source=retry_source(missing).splitlines(True),outputs=[],execution_count=None)])
    data=json.dumps(nb,ensure_ascii=False,indent=1).encode()
    save(data,old)
    print('Recovery',missing,digest(data))


def prepare():
    raw=NB.read_bytes()
    nb=json.loads(raw)
    cells=nb['cells']
    if cells[-1]['metadata']['id']==CELL:
        assert not cells[-1]['outputs']
        cells=cells[:-2]
    assert cells[-1]['metadata']['id']=='chains-project-12pow7' and cells[-1]['outputs']
    nb['cells']=cells+[dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=HEADER.splitlines(True)),
                      dict(cell_type='code',metadata=dict(id=CELL),source=source().splitlines(True),outputs=[],execution_count=None)]
    data=json.dumps(nb,ensure_ascii=False,indent=1).encode()
    assert json.loads(data)['cells'][:-2]==cells
    save(data,raw)
    print('Prepared',len(nb['cells']),digest(data))


def export(path,partial=False):
    raw=path.read_bytes()
    old=NB.read_bytes()
    cells=json.loads(raw)['cells']
    prev=json.loads(old)['cells']
    assert [c['metadata']['id'] for c in cells]==[c['metadata']['id'] for c in prev]
    for a,b in zip(prev,cells):
        assert ''.join(a['source']).strip()==''.join(b['source']).strip()
        if b is not cells[-1]:
            assert len(a.get('outputs',[]))==len(b.get('outputs',[]))
    run_cells=[c for c in cells if c['metadata']['id'] in (CELL,RETRY)]
    cell=run_cells[0]
    assert cell['metadata']['id']==CELL
    logs='\n'.join(''.join(''.join(o.get('text',[])) for o in ct['outputs']) for ct in run_cells)
    records=[]
    for case,method,h,b in re.findall(r'SUITE_RECORD (\w+) (\w+) ([0-9a-f]{64}) ([A-Za-z0-9+/=]+)',logs):
        data=zlib.decompress(base64.b64decode(b))
        assert digest(data)==h
        r=json.loads(data)
        assert (r['case'],r['method'])==(case,method)
        records.append(r)
    print('Extracted',len(records),len(cells),digest(raw))
    OUT.mkdir(exist_ok=True,parents=True)
    if partial:
        (OUT/'records.json').write_text(json.dumps(records,ensure_ascii=False),encoding='utf8')
        return
    verify(records,CASES,ARMS)
    if raw!=old:
        save(raw,old)
    from plot_four_suite import report
    report(records,OUT)
    import zipfile
    cell_code=''.join(cell['source'])
    assert cell_code.strip()==source().strip()
    with zipfile.ZipFile(OUT/'four_suite.zip','a',zipfile.ZIP_DEFLATED) as z:
        payload_cache=payload()['files']
        if len(run_cells)>1:
            pairs=[(r['case'],r['method']) for r in records if r['config'].get('only')]
            corrected=retry_job(pairs)
            assert ''.join(run_cells[1]['source']).strip()==retry_source(pairs).strip()
            repaired_code=cell_code.rsplit('\nverify(suite_records,',1)[0]+'\n'+retry_source(pairs)
            z.writestr('reproduce/run_suite.py',repaired_code)
            for fn,text in corrected['files'].items():
                if text!=payload_cache[fn]:
                    z.writestr('reproduce/recovery/'+fn,text)
        else:
            z.writestr('reproduce/run_suite.py',cell_code)
        z.writestr('reproduce/README.md', HEADER+'\n\n'
            '可在装有 PyTorch、Triton、NumPy、SciPy 和 psutil 的 Colab GPU 环境执行 run_suite.py。'
            '脚本包含正式实验的完整代码，自动解包并校验。求解器和投影代码见 sources。'
            '在 zip 解压目录下执行 python reproduce/plots.py 可用已保存记录重画图表，无需 GPU。\n')
        for fn,text in payload()['files'].items():
            z.writestr('reproduce/sources/'+fn,text)
        z.writestr('reproduce/sources/config.json',json.dumps(payload()['config'],indent=2))
        for fn in ('plot_four_suite.py','plot_chain_rows.py','plot_chain_cap.py'):
            z.write(Path(__file__).with_name(fn),'reproduce/'+fn)
        z.writestr('reproduce/plots.py',"from plot_four_suite import report, json, Path\n"
            "root=Path(__file__).resolve().parents[1]\n"
            "report(json.loads((root/'records.json').read_text(encoding='utf8')),root/'plots')\n")
    with zipfile.ZipFile(OUT/'four_suite.zip') as z:
        assert not z.testzip()


if __name__=='__main__':
    args=rows.cap.ARGS
    if '--check' in args:
        exec(source(True),{})
        print('SMALL CPU CHECK PASSED')
    if '--prepare' in args:
        prepare()
    if '--recover' in args:
        recover(Path(args[args.index('--recover')+1]))
    if '--export' in args:
        more=args[args.index('--export')+1:]
        export(Path(more[0]) if more else NB,'--partial' in args)
