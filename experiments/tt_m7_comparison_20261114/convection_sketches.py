"""Figure 5.1 solver settings applied to the 12^7 singular convection-diffusion case.
python -B convection_sketches.py --check --prepare
Run Convection_Sketches.ipynb on a single Colab GPU, then pass the saved file to --export.
"""
import argparse, base64, csv, inspect, json, re, sys, zlib
from pathlib import Path
import neumann_sketches as n
from neumann_sketches import change,fs,packed,digest

OUT=n.OUT.parent/'convection_sketches_12pow7'
NB=OUT/'Convection_Sketches.ipynb'
CELL='cv-three'
HEADER="""# 奇异对流扩散 · DGMRES 与两种 TT-sDGMRES
在同一个 GPU 运行时执行下方单元。先检查显卡、算子和右端，再预热三个求解器。按 KRP、TTStack、普通 DGMRES 的顺序运行。

- 反射边界，后向迎风离散，扩散系数 0.1，七个对流系数从 0.5 到 1 等距取值。每个方向 12 个网格点，指标 1。
- 双精度，零初值，无重启，每种方法最多 300 步或求解 1000 秒。用 ‖A(b−Ax)‖₂ / ‖Ab‖₂ 检查 10⁻⁸ 的目标精度。
- 两种 TT 方法沿用图 5.1 的主、辅草图各 480 行，最多从 16 个候选向量中选 4 个，历史秩预测截断，秩上限 200。
- 求解计时包含在线检查和基向量传输。TT 补测中间点、预热和最终独立复核单独计时。保留每种方法的压缩原始记录用于本地绘图。
"""

def payload(small=False):
    obj=n.payload(small)
    f=obj['files']
    obj['config'].update(cases=['convection'],arms=['krp16','two16','dgmres'])
    w='suite_worker.py'
    a=f[w].index('    # Symmetric Neumann operator')
    b=f[w].index('    if not math.isfinite(chk)',a)
    f[w]=f[w][:a]+'    err=None\n'+f[w][b:]
    change(f,w,"full(warm,dict(base,strategy='sdgmres16'))","dense(warm,dict(base,strategy='dgmres'))")
    change(f,w,"r.pop('extra_trace')","r.pop('extra_trace',[])")
    change(f,w,"else 'orthogonal_ttstack_r8'","else 'orthogonal_ttstack_r8' if name=='two16' else None")
    change(f,w,"        audit=precheck(p)", """        if not small:
            assert p['metadata']['operator_hash']=='140a2cb37e5ed72a827b5e3725209c7bad8b1dc70b79abc43ee34abddc70d1fa'
            assert p['metadata']['rhs_hash']=='e96d5a6ed3e553f1340e71dfe39298d6375e3dfb7c7fac78d8b1046fb9d03260'
        audit=precheck(p)""")
    change(f,'check_kr.py',"build('poisson'","build('convection'")
    cond="            if res<=cfg['tol'] or broken or k==width or elapsed()>=cfg['seconds']:"
    change(f,'suite_dense.py',cond,"""            if (steps+k)%20==0:
                print('DGMRES_CHECK',steps+k,'rho=%.5e'%res,'sec=%.2f'%trace[-1]['seconds'],flush=True)
"""+cond)
    return obj

def validate(records,small):
    import math
    runs={r['method']:r for r in records}
    assert len(records)==3 and set(runs)=={'dgmres','krp16','two16'}
    a,k,b=(runs[x] for x in ('dgmres','krp16','two16'))
    assert len({r['env']['gpu'] for r in records})==1
    for key in ['operator_hash','rhs_hash']:
        assert len({r['problem'][key] for r in records})==1
    assert all(i!=j for i,j in zip(k['map_hashes'],b['map_hashes']))
    for r in records:
        c=r['config']
        assert c['N']==(7**4 if small else 12**7) and c['restart'] is None
        assert c['maxit']==(23 if small else 300) and c['seconds']==1000
        assert r['case']=='convection' and r['problem']['index']==1
        pts=r['points']
        if r['method']!='dgmres':
            assert c['round_eps']==c['solution_eps']==1.e-8 and r['candidate_size']==16
            assert r['main_rows']==r['aux_rows']==480 and r['rounding']=='predictive'
            assert all(len(cols)<=4 for cols in r['stats']['selected_indices'])
            assert [p['step'] for p in pts]==list(range(r['steps']+1))
        assert all(t['step']<u['step'] and t['seconds']<u['seconds'] for t,u in zip(pts,pts[1:]))
        assert all(math.isfinite(t['residual']) and t['residual']>0 for t in pts)
        assert pts[0]['seconds']==0 and pts[0]['residual']==1 and pts[-1]['seconds']==r['online']
        assert pts[-1]['residual']==r['residual'] and pts[-1]['step']==r['steps']
        assert abs(r['residual']-r['dense_check'])<max(2.e-10,r['dense_check']*1.e-5)
        if r['status']=='converged':
            assert max(r['residual'],r['dense_check'])<=c['tol']
        print('CV_RESULT',r['method'],r['status'],r['steps'],'%.5fs'%r['online'],
              'res=%.5e'%r['dense_check'],'basis=%.4f MiB'%(r['peak_basis_bytes']/2**20),
              'offline=%.4fs'%r.get('audit_s',0),flush=True)
    draws=[r['stats']['candidate_indices'] for r in (k,b)]
    m=min(map(len,draws))
    assert m>16 and draws[0][:m]==draws[1][:m]
    print('CV_VERIFIED',a['env']['gpu'],m,'common candidate draws',flush=True)

def source(small=False):
    blob=packed(payload(small))
    sha=digest(zlib.decompress(base64.b64decode(blob)))
    body=inspect.getsource(fs.launch)
    if small:
        body=body.replace("print(line,end='',flush=True)","if not line.startswith('SUITE_RECORD '): print(line,end='',flush=True)")
    body+='\n'+inspect.getsource(validate)
    body+='\nrecords=launch('+repr(blob)+','+repr(sha)+')\nvalidate(records,'+repr(small)+')\n'
    compile(body,CELL,'exec')
    return body

def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    if NB.exists() and json.loads(NB.read_bytes())['cells'][-1]['outputs']:
        raise RuntimeError('Notebook already contains measurements')
    nb=dict(nbformat=4,nbformat_minor=0,metadata=dict(accelerator='GPU',colab=dict(gpuType='A100',provenance=[]),
            kernelspec=dict(name='python3',display_name='Python 3')),cells=[
            dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=HEADER.splitlines(True)),
            dict(cell_type='code',metadata=dict(id=CELL),source=source().splitlines(True),outputs=[],execution_count=None)])
    NB.write_bytes(json.dumps(nb,ensure_ascii=False,indent=1).encode())
    print(NB,digest(NB.read_bytes()))

LABELS={'dgmres':'DGMRES','krp16':'TT-sDGMRES (KRP)','two16':'TT-sDGMRES (TTStack)'}

def read_output(raw):
    nb=json.loads(raw)
    cell=nb['cells'][-1]
    assert cell['metadata']['id']==CELL and ''.join(cell['source']).strip()==source().strip()
    logs=''.join(''.join(o.get('text',[])) for o in cell['outputs'])
    records=[]
    for case,method,h,b in re.findall(r'SUITE_RECORD (\w+) (\w+) ([0-9a-f]{64}) ([A-Za-z0-9+/=]+)',logs):
        data=zlib.decompress(base64.b64decode(b))
        assert digest(data)==h
        r=json.loads(data)
        assert r['method']==method and r['case']==case
        records.append(r)
    return records,logs

def write_table(filename,rows):
    with (OUT/filename).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def export(path):
    raw=path.read_bytes()
    records,logs=read_output(raw)
    validate(records,False)
    assert 'CV_VERIFIED' in logs
    archive=n.OUT/'records.json'
    if archive.is_file():
        reference={r['method']:r for r in json.loads(archive.read_bytes())}
        for r in records:
            if r['method']=='dgmres':
                continue
            orig=reference[r['method']]
            assert orig['map_hashes']==r['map_hashes']
            for key in ('seed','sample_seed','rank_cap','period','tol','maxit','round_eps','solution_eps','rows'):
                assert orig['config'][key]==r['config'][key],key
    records.sort(key=lambda r:list(LABELS).index(r['method']))
    summary=[]; points=[]; thresholds=[]
    for r in records:
        name=LABELS[r['method']]
        best=min(r['points'],key=lambda t:t['residual'])
        summary.append(dict(method=name,gpu=r['env']['gpu'],status=r['status'],steps=r['steps'],
            solve_s=r['online'],true_final=r['dense_check'],solver_final=r['residual'],
            check_difference=abs(r['residual']-r['dense_check']),best_recorded=best['residual'],
            best_step=best['step'],best_kind=best['kind'],peak_basis_MiB=r['peak_basis_bytes']/2**20,
            basis_on_host_MiB=r.get('host_basis_bytes',0)/2**20,peak_basis_rank=r['peak_rank'],
            peak_gpu_allocated_MiB=r['peak_allocated_bytes']/2**20,online_points=len(r['trace']),
            total_points=len(r['points']),offline_probes_s=r.get('audit_s',0),
            independent_check_s=r['verification_seconds']))
        for t in r['points']:
            points.append(dict(method=name,step=t['step'],solve_s=t['seconds'],true_residual=t['residual'],
                  kind=t['kind'],model_residual=t['sketch_residual'],basis_bytes=t.get('basis_bytes'),
                  solution_rank=t.get('solution_rank')))
        for tol in (1.e-2,1.e-3,1.e-4,1.e-5,1.e-6,1.e-7,1.e-8):
            online=next((t for t in r['trace'] if t['residual']<=tol),{})
            thresholds.append(dict(method=name,target=tol,first_online_step=online.get('step'),
                first_online_s=online.get('seconds'),true_residual=online.get('residual')))
    if raw!=NB.read_bytes():
        assert not json.loads(NB.read_bytes())['cells'][-1]['outputs']
        temp=NB.with_suffix('.part')
        temp.write_bytes(raw)
        temp.replace(NB)
    (OUT/'records.json').write_text(json.dumps(records,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    write_table('summary.csv',summary)
    write_table('convergence.csv',points)
    write_table('thresholds.csv',thresholds)
    return records

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--prepare',action='store_true')
    ap.add_argument('--export',type=Path,metavar='EXECUTED_IPYNB')
    args=ap.parse_args()
    if args.check:
        exec(source(True),{})
    if args.prepare:
        prepare()
    if args.export:
        export(args.export)
