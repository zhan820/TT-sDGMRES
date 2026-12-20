"""Small overflow benchmark, using the solver settings of the three-way comparison.
python -B overflow_sketches.py --check --prepare
Run the code cell in Overflow_Sketches.ipynb on one Colab GPU.
python -B overflow_sketches.py --export path/to/executed.ipynb
python -B plot_convection_sketches.py ../../output/experiments/tt_m7_comparison_20261114/overflow_sketches_12pow5
"""
import argparse,base64,csv,inspect,json,math,re,statistics,zlib
from pathlib import Path
import convection_sketches as cv
from convection_sketches import fs,packed,digest,change,LABELS

OUT=cv.OUT.parent/'overflow_sketches_12pow5'
NB=OUT/'Overflow_Sketches.ipynb'
CELL='queue-three'
OP='00ef36b3a0e44c9602b2e7f09149a1a9db7df917271dc6a07a988fe6a9e1e183'
RHS='ad54a054dad20c58d757287f444e6794170208e6245430dac5bcc940c5fe3d47'
HEADER="""# 五维溢出排队模型 · 普通 DGMRES 与两种 TT-sDGMRES
连接一个 GPU 后运行下方单元。五个队列的容量均为 11，满队时到达流向下一队列溢出。总状态数为 12⁵ = 248832，右端表示末队列已满。到达率从 1.2 到 0.7 等距递减，服务率均为 1。

- 三种方法采用双精度、零初值和不重启迭代。每组上限为 300 步或净求解时间 1000 秒。目标为 ‖A(b−Ax)‖₂ / ‖Ab‖₂ ≤ 10⁻⁸。
- KRP 与 TTStack 采用同种机制的主、辅草图，各 480 行。从最多 16 个候选中选取至多 4 个方向。历史秩预测截断，构基和重构的容差均为 10⁻⁸，秩上限 200。
- 先核对 GPU、模型和投影，再预热求解器。三轮轮换次序，固定种子。每 10 步、模型残差达标或终止时检测真实残差。计入求解中的草图、正交化、截断、重构和在线检测，不计预热与终值独立复核。
- 记录全部在线测量，不插值或逐步离线补测。绘图取各方法总求解时间居中的一次运行。各精度阈值的计时用三次在线首次达标时间的中位数，未达到的阈值留空。
"""

def payload(small=False):
    obj=cv.payload(small)
    f=obj['files']
    cfg=obj['config']
    cfg.update(cases=['overflow'],arms=list(LABELS),repeats=1 if small else 3)
    if not small:
        cfg.update(n=12,d=5,N=12**5)
    w,s='suite_worker.py','suite_solver.py'
    # The independent stencil and its fused implementation must both handle overflow.
    f['suite_models.py']+='\nfrom fast_stencil import make_matvec\nfrom chain_runner import build\n'
    change(f,w,'140a2cb37e5ed72a827b5e3725209c7bad8b1dc70b79abc43ee34abddc70d1fa',OP)
    change(f,w,'e96d5a6ed3e553f1340e71dfe39298d6375e3dfb7c7fac78d8b1046fb9d03260',RHS)
    change(f,'check_kr.py',"build('convection'","build('overflow'")
    change(f,'check_kr.py',"power_mpo(small['local'],2),b,1","small['operator_cores'],b,2")
    i=f[s].index('    # Each problem is a Kronecker sum')
    j=f[s].index('    factory = make_factory',i)
    f[s]=f[s][:i]+"    image = p['operator_cores']\n"+f[s][j:]
    change(f,s,'apply_operator_chain(S, image, basis[j], 1)','apply_operator_chain(S, image, basis[j], a+1)')
    # Keep online checks only, on the same schedule for all three methods.
    change(f,s,"""        else:
            if saved is None:
                saved=snapshot()
            replay.append((k,elapsed(),sk,y.copy(),saved))
""","")
    change(f,w,"        for name in job['arms']:", """        arms=job['arms']
        order=[(i+1,name) for i in range(job['repeats']) for name in arms[i:]+arms[:i]]
        for repeat,name in order:""")
    change(f,w,"print('SUITE_START',case,name,flush=True)","print('SUITE_START',case,name,'trial',repeat,flush=True)")
    change(f,w,"r.update(case=case,method=name,","r.update(repeat=repeat,case=case,method=name,")
    change(f,w,"print('SUITE_DONE',case,name,","print('SUITE_DONE',case,name,repeat,")
    for k,v in f.items():
        compile(v,k,'exec')
    return obj

def validate(records,small):
    import math,statistics
    arms=['dgmres','krp16','two16']
    count=1 if small else 3
    assert len(records)==3*count
    assert len({r['env']['gpu'] for r in records})==1
    assert all(r['problem']==records[0]['problem'] for r in records)
    for i in range(count):
        batch=[r for r in records if r['repeat']==i+1]
        assert [r['method'] for r in batch]==arms[i:]+arms[:i]
        for r in batch:
            c=r['config']
            assert r['case']=='overflow' and r['problem']['index']==1
            assert c['restart'] is None and c['N']==(7**4 if small else 12**5)
            if not small:
                assert c['maxit']==300 and c['seconds']==1000 and c['tol']==1.e-8
                assert c['rank_cap']==200 and c['period']==10 and c['initial_guess']=='zero'
            assert r['status'] in ('converged','iteration_limit','time_limit','basis_breakdown')
            assert r['points']==r['trace']
            pts=r['points']
            assert pts[0]['step']==pts[0]['seconds']==0 and pts[0]['residual']==1
            assert r['steps']==pts[-1]['step'] and r['online']==pts[-1]['seconds']
            assert all(x['step']<y['step'] and x['seconds']<y['seconds'] for x,y in zip(pts,pts[1:]))
            assert all(math.isfinite(x['residual']) and x['residual']>=0 for x in pts)
            assert abs(r['residual']-r['dense_check'])<max(2.e-10,r['dense_check']*1.e-5)
            if r['status']=='converged':
                assert max(r['dense_check'],r['residual'])<=c['tol']
            if r['method']=='dgmres':
                assert r['cycles']==1 and r['host_basis_bytes']==0
            else:
                assert r['candidate_size']==16 and r['main_rows']==r['aux_rows']==480
                assert r['rounding']=='predictive' and c['round_eps']==c['solution_eps']==1.e-8
                assert all(len(cols)<=4 for cols in r['stats']['selected_indices'])
        k,t=([r for r in batch if r['method']==arm][0] for arm in ('krp16','two16'))
        assert all(a!=b for a,b in zip(k['map_hashes'],t['map_hashes']))
        x,y=[r['stats']['candidate_indices'] for r in (k,t)]
        m=min(len(x),len(y))
        assert m>16 and x[:m]==y[:m]
    for name in arms:
        runs=[r for r in records if r['method']==name]
        if name!='dgmres':
            assert all(r['map_hashes']==runs[0]['map_hashes'] for r in runs)
        print('QUEUE_MEDIAN',name,statistics.median(r['online'] for r in runs),
              'final',statistics.median(r['dense_check'] for r in runs),flush=True)
    print('QUEUE_VERIFIED',records[0]['env']['gpu'],len(records),flush=True)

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

def read_runs(raw):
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

def table(filename,rows):
    with (OUT/filename).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def export(path):
    raw=path.read_bytes()
    records,logs=read_runs(raw)
    validate(records,False)
    assert 'QUEUE_VERIFIED' in logs
    assert records[0]['problem']['operator_hash']==OP and records[0]['problem']['rhs_hash']==RHS
    summary=[]; trials=[]; curves=[]; times=[]; representative=[]
    for method,label in LABELS.items():
        batch=sorted([r for r in records if r['method']==method],key=lambda r:r['repeat'])
        mid=sorted(batch,key=lambda r:r['online'])[1]
        representative.append(mid)
        for r in batch:
            trials.append(dict(method=label,trial=r['repeat'],gpu=r['env']['gpu'],status=r['status'],
                steps=r['steps'],solve_s=r['online'],final_true=r['dense_check'],online_final=r['residual'],
                verify_s=r['verification_seconds'],check_abs_diff=abs(r['residual']-r['dense_check']),
                basis_MiB=r['peak_basis_bytes']/2**20,host_basis_MiB=r.get('host_basis_bytes',0)/2**20,
                peak_gpu_allocated_MiB=r['peak_allocated_bytes']/2**20,peak_basis_rank=r['peak_rank'],
                plotted=r is mid))
            for t in r['points']:
                curves.append(dict(method=label,trial=r['repeat'],plotted=r is mid,step=t['step'],
                    solve_s=t['seconds'],true_residual=t['residual'],kind=t['kind'],
                    model_residual=t['sketch_residual'],basis_bytes=t.get('basis_bytes'),
                    solution_rank=t.get('solution_rank')))
        summary.append(dict(method=label,gpu=mid['env']['gpu'],plotted_trial=mid['repeat'],
            converged_trials=sum(r['status']=='converged' for r in batch),steps=mid['steps'],
            median_s=mid['online'],min_s=min(r['online'] for r in batch),max_s=max(r['online'] for r in batch),
            median_final=statistics.median(r['dense_check'] for r in batch),plotted_final=mid['dense_check'],
            peak_basis_MiB=mid['peak_basis_bytes']/2**20,peak_basis_rank=mid['peak_rank']))
        for e in range(2,9):
            tol=10.**-e
            hits=[next((t for t in r['trace'] if t['residual']<=tol),None) for r in batch]
            ts=[t['seconds'] if t else None for t in hits]
            times.append(dict(method=label,target=tol,hit_count=sum(t is not None for t in hits),
                 median_s=statistics.median(ts) if all(hits) else None,
                 median_step=statistics.median(t['step'] for t in hits) if all(hits) else None,
                 trial_1_s=ts[0],trial_2_s=ts[1],trial_3_s=ts[2]))
    if raw!=NB.read_bytes():
        assert not json.loads(NB.read_bytes())['cells'][-1]['outputs']
        temp=NB.with_suffix('.part')
        temp.write_bytes(raw)
        temp.replace(NB)
    for f,rows in [('records.json',representative),('trials.json',records)]:
        (OUT/f).write_text(json.dumps(rows,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    table('summary.csv',summary)
    table('trials.csv',trials)
    table('convergence.csv',curves)
    table('thresholds.csv',times)
    return records

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--export',type=Path)
    args=parser.parse_args()
    if args.check:
        exec(source(True),{})
    if args.prepare:
        prepare()
    if args.export:
        export(args.export)
