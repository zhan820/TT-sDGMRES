"""Generate, test, and import the L4 TTStack experiments, based on Fig. 5.1.

python -B ttstack_study.py --check       # tiny CPU test only
python -B ttstack_study.py --prepare     # creates the self-contained Colab notebook
python -B ttstack_study.py --read FILE   # validate completed cells, import verified data
"""
import inspect, hashlib, json, base64, zlib, zipfile, argparse, math, re, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'output'/'experiments'/HERE.name
OUT=BASE/'ttstack_study'
NB=OUT/'Neumann_TTStack_L4.ipynb'
ARCH=BASE/'neumann_sketches_12pow7'/'neumann_sketches.zip'
ARMS=['KRP','R2','R4','R8','R16']
HEADER="""# TTStack 块秩与草图失真
仅在 NVIDIA L4 上执行。依次运行初始化、五轮配对求解和失真测量。每个单元都可在初始化后单独执行。日志中的压缩记录用于本地校验和绘图。

## 一、固定 480 行的块秩比较
沿用图 5.1 的 12⁷ Neumann–Poisson 算例、中心高斯右端、双精度、零初值。主草图和辅助草图使用同一种分布，分别为高斯 KRP 或正交 TTStack，块秩取 2、4、8、16。每组均不重启，最多 300 步或 1000 秒。每 10 步、草图残差达标或终止时重构并检验真实相对变换残差。两项均不超过 10⁻⁸ 才判定收敛。额外逐步残差和全向量终值核验计时单列。

轮次 i = 0,…,4。主、辅助草图种子分别为 20261145+i、20261173+i。选列种子 20261214，每步从最多 16 个候选中选择至多 4 个。历史秩预测随机化截断种子固定，秩上限 200，构基和解重构容差均为 10⁻⁸。每轮循环轮换算法次序，每种算法在各个位置各出现一次。"""
def bundle(smoke=False, only_solver=False):
    with zipfile.ZipFile(ARCH) as z:
        files={k[8:]:z.read(k).decode() for k in z.namelist() if k.startswith('sources/') and k.endswith('.py')}
        cfg=json.loads(z.read('sources/config.json'))
    def edit(name, old, new):
        assert files[name].count(old)==1,(name,old)
        files[name]=files[name].replace(old,new)
    edit('suite_solver.py',"""'ttstack_r1' if strategy=='krp16' else 'otts_r8', p['shape'], 480, seed + offset,""",
        """'ttstack_r1' if strategy=='krp16' else 'otts_r'+str(cfg.get('block_rank',8)), p['shape'], 480, seed + offset + cfg.get('repeat',0),""")
    edit('suite_solver.py',"return dict(method='tt_sdgmres', strategy=strategy,",
        """return dict(method='tt_sdgmres', strategy=strategy,
                sketch_bytes=sum(c.numel()*c.element_size() for m in (S,theta) for c in m.cores),
                blocks=[m.blocks for m in (S,theta)],""")
    w='suite_worker.py'
    edit(w,"            full(warm,dict(base,strategy='sdgmres16'))\n            tensor(warm,dict(base,strategy='two16'),build_projection)",
         """            for R in (2,4,8,16):
                tensor(warm,dict(base,strategy='two16',block_rank=R),build_projection)""")
    edit(w,"        for name in job['arms']:", """        for variant in job['arms']:
            name='krp16' if variant=='KRP' else 'two16'
            job['block_rank']=1 if variant=='KRP' else int(variant[1:])""")
    edit(w,"r['sketch_type']='gaussian_krp' if name=='krp16' else 'orthogonal_ttstack_r8'",
         """r['sketch_type']='gaussian_krp' if name=='krp16' else 'orthogonal_ttstack_r'+str(job['block_rank'])
                r.update(variant=variant, repeat=job['repeat'], sketch_seed=job['seed']+31+job['repeat'],
                         aux_seed=job['seed']+59+job['repeat'], block_rank=job['block_rank'])""")
    edit(w,"print('SUITE_DONE',case,name,", "print('SUITE_DONE',case,variant,")
    if not only_solver:
        files['ttstack_distortion.py']=(HERE/'ttstack_distortion.py').read_text(encoding='utf8')
    cfg.update(arms=ARMS,repeat=0)
    if smoke:
        for k in files:
            if k.endswith(('sketches.py','fused_sketch.py','original_krp.py')):
                files[k]=files[k].replace('device.type != "cuda"','device.type != "cpu"').replace('.to("cuda")','.to("cpu")')
        cfg.update(device='cpu',n=8,d=3,N=512,maxit=5,period=3,rank_cap=20)
    for k,v in files.items(): compile(v,k,'exec')
    raw=json.dumps(dict(files=files,config=cfg),separators=(',',':'),ensure_ascii=False).encode()
    return base64.b64encode(zlib.compress(raw,9)).decode(),hashlib.sha256(raw).hexdigest()

def run_study(data,digest,repeat,smoke=False):
    import sys,os,json,subprocess,hashlib,zlib,base64,tempfile
    from pathlib import Path
    raw=zlib.decompress(base64.b64decode(data))
    assert hashlib.sha256(raw).hexdigest()==digest
    obj=json.loads(raw)
    cfg=obj['config']
    if not smoke:
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).strip()
        print('STUDY_DEVICE',gpu,flush=True)
        if gpu.split(',')[0]!='NVIDIA L4': raise RuntimeError('L4 required; measurements not started')
        assert cfg['device']=='cuda' and cfg['N']==12**7
    else: assert cfg['device']=='cpu' and cfg['N']<=512
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
             PYTHONIOENCODING='utf-8',PYTORCH_ALLOC_CONF='expandable_segments:True')
    with tempfile.TemporaryDirectory(prefix='ttstack_neumann_') as td:
        root=Path(td)
        for k,v in obj['files'].items():
            f=root/k
            assert root.resolve() in f.resolve().parents
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_text(v,encoding='utf8')
        if repeat=='space':
            script="""import json,hashlib,zlib,base64
from ttstack_distortion import run_distortion
doc=run_distortion(smoke=%r)
raw=json.dumps(doc,separators=(',',':'),allow_nan=False).encode()
print('SPACE_RECORD',hashlib.sha256(raw).hexdigest(),base64.b64encode(zlib.compress(raw,9)).decode(),flush=True)
""" % smoke
            (root/'study_spaces.py').write_text(script,encoding='utf8')
            entry='study_spaces.py'
        else:
            assert 0<=repeat<5
            cfg.update(repeat=repeat,arms=cfg['arms'][repeat:]+cfg['arms'][:repeat])
            (root/'config.json').write_text(json.dumps(cfg),encoding='utf8')
            entry='suite_worker.py'
        proc=subprocess.Popen([sys.executable,'-B','-u',entry],cwd=td,env=env,
                 stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
        items=[]
        for line in proc.stdout:
            if line.startswith(('SUITE_RECORD ','SPACE_RECORD ')):
                h,b=line.split()[-2:]
                rec=zlib.decompress(base64.b64decode(b))
                assert hashlib.sha256(rec).hexdigest()==h
                r=json.loads(rec)
                if repeat!='space':
                    assert r['variant']==cfg['arms'][len(items)] and r['repeat']==repeat
                    assert r['blocks']==[480//r['block_rank']]*2
                    assert smoke or r['env']['gpu']=='NVIDIA L4'
                    assert r['status'] not in ('verification_mismatch','tolerance_missed')
                items.append(r)
                if not smoke: print(line.strip(),flush=True)
            else: print(line.rstrip(),flush=True)
        if proc.wait()!=0 or len(items)!=(1 if repeat=='space' else 5): raise RuntimeError('Incomplete batch '+str(repeat))
        print('STUDY_OK',repeat,len(items),flush=True)
        return items

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    blob,digest=bundle()
    cells=[]
    def add(name,body,md=False):
        cells.append(dict(cell_type='markdown' if md else 'code',metadata=dict(id='study-'+name),
                          source=body.splitlines(True),**({} if md else dict(execution_count=None,outputs=[]))))
    add('intro',HEADER,True)
    setup=inspect.getsource(run_study)+"\n# Compressed figure 5.1 source bundle. The checksum is checked before each run.\n"
    setup+="payload=(\n"+''.join(repr(blob[i:i+110])+'\n' for i in range(0,len(blob),110))+")\n"
    setup+=f"bundle_hash={digest!r}\nprint('STUDY_READY',bundle_hash)\n"
    add('setup',setup)
    for i in range(5): add(str(i),f"# 第 {i+1} 轮，主草图种子 {20261145+i}\nresults_{i}=run_study(payload,bundle_hash,{i})\n")
    add('space-intro','## 二、固定子空间上的草图失真\n每维 12 点，张量阶数为 3、5、7、9。每阶使用同一组与草图独立的基向量，比较五种草图，每种使用 20 个种子。保留范数比与极端奇异值。',True)
    add('space',"spaces=run_study(payload,bundle_hash,'space')\n")
    meta=dict(accelerator='GPU',colab=dict(gpuType='L4',provenance=[],machine_shape='hm'),
              kernelspec=dict(name='python3',display_name='Python 3'))
    nb=dict(nbformat=4,nbformat_minor=0,metadata=meta,cells=cells)
    if NB.exists() and any(c.get('outputs') for c in json.loads(NB.read_bytes())['cells']): raise FileExistsError(NB)
    NB.write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf8')
    (OUT/'README.md').write_text(HEADER+"\n\n"+''.join(cells[-2]['source'])+"\n",encoding='utf8')
    print(NB,digest)

def readback(path):
    nb=json.loads(path.read_bytes())
    base=json.loads(NB.read_bytes())
    assert len(nb['cells'])==len(base['cells'])
    records=[]
    space=None
    hashes={}
    for x,c in zip(base['cells'],nb['cells']):
        assert ''.join(x['source']).strip()==''.join(c['source']).strip()
        cell=c['metadata']['id']
        assert cell==x['metadata']['id']
        log=''.join(''.join(o.get('text',[])) for o in c.get('outputs',[]))
        if cell=='study-setup':
            assert "STUDY_READY " in log and log.split('STUDY_READY ')[1].split()[0] in ''.join(c['source'])
        if not log or 'STUDY_DEVICE' not in log: continue
        print(cell,log.splitlines()[0],log.count('SUITE_DONE'),log.count('DIST_DONE'),log.strip().splitlines()[-1][:90])
        if 'STUDY_OK ' not in log: continue
        assert 'STUDY_DEVICE NVIDIA L4,' in log
        assert all(o.get('output_type')!='error' for o in c['outputs'])
        matches=re.findall(r'(?:SUITE_RECORD poisson (?:krp16|two16)|SPACE_RECORD) ([0-9a-f]{64}) ([A-Za-z0-9+/=]+)',log)
        assert len(matches)==(1 if cell=='study-space' else 5),(cell,len(matches))
        hashes[cell]=[h for h,b in matches]
        for h,b in matches:
            raw=zlib.decompress(base64.b64decode(b))
            assert hashlib.sha256(raw).hexdigest()==h
            r=json.loads(raw)
            if cell=='study-space':
                space=r
                continue
            cfg=r['config']
            assert cfg['N']==12**7 and cfg['n']==12 and cfg['d']==7 and cfg['restart'] is None
            assert cfg['maxit']==300 and cfg['seconds']==1000 and cfg['seed']==20261114
            assert cfg['round_eps']==cfg['solution_eps']==cfg['tol']==1e-8
            assert cfg['rank_cap']==200 and cfg['period']==10 and cfg['sample_seed']==20261214
            assert r['env']['gpu']=='NVIDIA L4' and r['env']['dtype']=='torch.float64'
            assert r['repeat']==int(cell[-1]) and r['sketch_seed']==20261145+r['repeat']
            assert r['aux_seed']==20261173+r['repeat'] and r['candidate_size']==16
            assert r['main_rows']==r['aux_rows']==480 and r['blocks']==[480//r['block_rank']]*2
            assert r['variant']==('KRP' if r['block_rank']==1 else 'R'+str(r['block_rank']))
            assert r['steps']==len(r['points'])-1 and 0<r['steps']<=300
            assert [t['step'] for t in r['points']]==list(range(r['steps']+1))
            assert all(math.isfinite(p['residual']) and p['residual']>0 for p in r['points'])
            assert all(t['seconds']<u['seconds'] for t,u in zip(r['points'],r['points'][1:]))
            assert r['points'][0]['seconds']==0 and r['points'][-1]['seconds']==r['online']
            assert abs(r['residual']-r['dense_check'])<=max(2e-10,r['dense_check']*1e-5)
            assert r['status'] in ('converged','iteration_limit','time_limit','basis_breakdown')
            if r['status']=='converged': assert max(r['dense_check'],r['residual'],r['sketch_residual'])<=1e-8
            records.append(r)
    if len(records)==25:
        assert {(r['variant'],r['repeat']) for r in records}=={(v,i) for v in ARMS for i in range(5)}
        assert len({h for r in records for h in r['map_hashes']})==50
        for key in ['operator_hash','rhs_hash']:
            assert len({r['problem'][key] for r in records})==1
        cand=[r['stats']['candidate_indices'] for r in records]
        m=min(map(len,cand))
        assert m>16 and all(a[:m]==cand[0][:m] for a in cand)
        print('CHECKED',len(records),'runs, prefix',m,'max residual verification gap',
              max(abs(r['dense_check']-r['residual']) for r in records))
        (OUT/'solver.json').write_text(json.dumps(records,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
    if space:
        assert space['gpu']=='NVIDIA L4' and space['s']==480 and space['k']==11 and space['n']==12
        assert len(space['spaces'])==4 and len(space['rows'])==400
        assert all(x['dim']==12 and max(x['orth_Q'],x['orth_V'])<1e-9 for x in space['spaces'])
        assert {(r['d'],r['R'],r['seed']) for r in space['rows']}=={(d,R,i) for d in [3,5,7,9] for R in [1,2,4,8,16] for i in range(20261145,20261165)}
        for r in space['rows']:
            assert abs(r['delta']-max(abs(r['sigma_min']**2-1),abs(r['sigma_max']**2-1)))<1e-10
            assert r['ab_distortion']<=r['delta']+1e-10
        if records:
            for key in ['operator_hash','rhs_hash']:
                assert space['spaces'][2][key]==records[0]['problem'][key]
        (OUT/'space.json').write_text(json.dumps(space,indent=1,allow_nan=False),encoding='utf8')
        print('CHECKED',len(space['rows']),'embedding samples')
    if len(records)==25 and space:
        (OUT/'checksums.json').write_text(json.dumps(hashes,indent=2),encoding='utf8')
        if NB.resolve()!=path.resolve(): NB.write_bytes(path.read_bytes())
        print('STUDY IMPORT COMPLETE')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    opt=parser.add_mutually_exclusive_group(required=True)
    opt.add_argument('--check',action='store_true')
    opt.add_argument('--prepare',action='store_true')
    opt.add_argument('--read',type=Path)
    a=parser.parse_args()
    if a.check:
        data,h=bundle(smoke=True)
        for i in (0,'space'):run_study(data,h,i,smoke=True)
    elif a.prepare:prepare()
    else:readback(a.read)
