"""Compare DGMRES(40) with direct TT-sDGMRES on one L4 at two rank caps."""
from pathlib import Path
import argparse
import base64
import hashlib
import inspect
import json
import re
import zlib
import tempfile
from weak_overflow_operator import adapt

ROOT = Path(__file__).resolve().parents[2] / 'output/experiments/tt_m7_comparison_20261114'
DIRECT = ROOT / 'overflow_comparison'
OUT = ROOT / 'overflow_weak'
NAME = 'Overflow_Weak_L4.ipynb'
ARCHIVE_DIGEST = '33ba026be6a90a502eede7f71aee69df16316ae61e514f475237342923dc793e'
THETAS = (.01, .001)


def make(small=False,theta=.05):
    # The executed Figure 5.3 notebook fixes the original direct engine.
    source = json.loads((DIRECT/'Overflow_Comparison.ipynb').read_text(encoding='utf8'))
    code = ''.join(next(c for c in source['cells'] if c['cell_type']=='code')['source'])
    blob,digest = re.search(r"results=run\('([^']+)','([^']+)'\)",code).groups()
    raw = zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(raw).hexdigest()==digest=='e43d97b44271192f7afab9ce497ff1f605d44688522d7d5bfae7573be4db7f1c'
    pkg = json.loads(raw)
    fs = pkg['files']
    if small:
        pkg['config'].update(device='cpu',n=4,d=5,N=4**5,maxit=20)
        for name in fs:
            if name.endswith(('/sketches.py','/fused_sketch.py')):
                fs[name]=fs[name].replace('device.type != "cuda"', 'device.type != "cpu"')
    adapt(fs, theta)
    pkg['theta'] = theta
    pkg['reference_rhs'] = json.loads((DIRECT/'records.json').read_text(encoding='utf8'))[0]['problem']['rhs_hash']
    for name, src in fs.items():
        compile(src, name, 'exec')
    raw = json.dumps(pkg, separators=(',',':'), sort_keys=True).encode()
    return base64.b64encode(zlib.compress(raw, 9)).decode(), hashlib.sha256(raw).hexdigest()


def check_row(r, small):
    import math
    assert r['case']=='overflow' and r['problem']['index']==1
    assert r['problem']['shape']==([4]*5 if small else [7]*7)
    assert r['theta']==r['problem']['params']['theta'] in (.05,.01,.001)
    assert r['status'] in ('iteration_limit','converged','time_limit')
    assert abs(r['dense_check']-r['residual'])<5.e-10 and math.isfinite(r['dense_check'])
    assert r['trace'][0]['residual']==1. and r['trace'][0]['step']==0
    tt = r['method']=='tt_sdgmres'
    if tt:
        assert r['seed']==20261114 and r['config']['restart'] is None
        assert r['round_eps']==r['config']['solution_eps']==1.e-6
        assert all(len(ids)<=4 for ids in r['stats']['selected_indices'])
        assert max(t.get('rank',0) for t in r['trace'])<=r['rank_cap']
        assert r['construction']=='direct' and r['stats']['A_fused_layers']==2*r['steps']
    else:
        assert r['construction']=='baseline' and r['settings']['m']==40 and r['method']=='dgmres'
    if not small:
        assert r['env']['gpu']=='NVIDIA L4' and r['env']['dtype']=='torch.float64'
        assert r['maxit']==300 and r['seconds_limit']==1000. and r['config']['tol']==1.e-8
        if tt:
            assert r['rank_cap']==int(r['strategy'][2:]) and r['config']['rows']==480
    steps=[t['step'] if tt else t['step']-t['cycle'] for t in r['trace']]
    assert steps[-1]==(r['steps'] if tt else r['correction_directions'])
    assert all(a<b for a,b in zip(steps,steps[1:]))
    assert all(a['seconds']<b['seconds'] for a,b in zip(r['trace'],r['trace'][1:]))
    assert all(math.isfinite(t['residual']) and t['residual']>=0 for t in r['trace'])
    if r['status']=='converged':
        assert r['dense_check']<=1.e-8
        if tt: assert r['sketch_residual']<=1.e-8


def run(blob, digest):
    import base64,hashlib,json,os,subprocess,sys,tempfile,zlib
    from pathlib import Path
    raw=zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(raw).hexdigest()==digest
    job=json.loads(raw)
    print('TRANSFER_PROBABILITY',job['theta'],flush=True)
    small=job['config']['device']=='cpu'
    def device():
        if small: return 'CPU'
        info=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).strip()
        print('WEAK_GPU',info,flush=True)
        if '\n' in info or info.split(',')[0].strip()!='NVIDIA L4':
            raise RuntimeError('NVIDIA L4 required before the experiment')
        return 'NVIDIA L4'
    gpu=device()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MKL_THREADING_LAYER='SEQUENTIAL',
            PYTHONIOENCODING='utf-8',PYTORCH_ALLOC_CONF='expandable_segments:True')
    if small:env['CUDA_VISIBLE_DEVICES']=''
    folder=Path('weak_'+digest[:14])
    if not small:folder.mkdir(exist_ok=True)
    results=[]
    caps=[('tt200',8 if small else 200),('tt343',16 if small else 343)]
    runs=[('baseline','dgmres40',None)]+[('direct',s,c) for s,c in caps]
    for mode,strategy,cap in runs:
        assert device()==gpu
        target=folder/(mode+'_'+strategy+'.json')
        if not small and target.exists():
            r=json.loads(target.read_text(encoding='utf8'))
            assert r['source_sha256']==digest
        else:
            cfg=dict(job['config'],rank_cap=cap)
            print('WEAK_START',mode,strategy,cfg['N'],flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                base=Path(tmp)
                for name,src in job['files'].items():
                    path=base/name
                    assert base.resolve() in path.resolve().parents
                    path.parent.mkdir(exist_ok=True,parents=True)
                    path.write_text(src,encoding='utf8')
                (base/'config.json').write_text(json.dumps(cfg),encoding='utf8')
                cmd=[sys.executable,'-u','-B','chain_runner.py','overflow',strategy,gpu]
                with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=tmp,env=env,text=True,encoding='utf8',errors='replace') as proc:
                    r=None
                    for line in proc.stdout:
                        if line.startswith('Q53_RECORD '):
                            _,label,h,b=line.split()
                            record=zlib.decompress(base64.b64decode(b))
                            assert hashlib.sha256(record).hexdigest()==h and label==strategy
                            r=json.loads(record)
                            r.update(construction=mode,theta=job['theta'],source_sha256=digest)
                            continue
                        if line.startswith('TT_CHECK') and int(line.split()[1])%40:continue
                        print(line,end='',flush=True)
                    assert proc.wait()==0 and r is not None
        assert r['strategy']==strategy and r['construction']==mode and r['rank_cap']==cap and r['theta']==job['theta']
        if not small:
            assert r['problem']['rhs_hash']==job['reference_rhs']
            target.write_text(json.dumps(r,allow_nan=False),encoding='utf8')
        check_row(r,small)
        if results:
            assert r['problem']==results[0]['problem'] and r['env']==results[0]['env']
        results.append(r)
        print('WEAK_DONE',mode,strategy,r['status'],r.get('correction_directions',r['steps']),
              'sec=%.6f'%r['online'],'rho=%.8e'%r['dense_check'],'checks',len(r['trace'])-1,flush=True)
    print('WEAK_VERIFIED',gpu,len(results),flush=True)
    return results


def build():
    enc,h=make(theta=THETAS[0])
    hashes={theta:make(theta=theta)[1] for theta in THETAS}
    launch='import base64,hashlib,json,zlib\n'+inspect.getsource(check_row)+'\n'+inspect.getsource(run)
    launch+='\nhashes='+repr(hashes)+'\npayload=(\n'+'\n'.join(repr(enc[i:i+120]) for i in range(0,len(enc),120))+"""\n)
results=[]
for theta,digest in hashes.items():
    job=json.loads(zlib.decompress(base64.b64decode(payload)))
    old='self.theta='+repr(job['theta'])+'\\n'
    assert job['files']['chain_models.py'].count(old)==1
    job['files']['chain_models.py']=job['files']['chain_models.py'].replace(old,'self.theta='+repr(theta)+'\\n')
    job['theta']=theta
    raw=json.dumps(job,separators=(',',':'),sort_keys=True).encode()
    assert hashlib.sha256(raw).hexdigest()==digest
    results.extend(run(base64.b64encode(zlib.compress(raw,9)),digest))
assert len({r['problem']['operator_hash'] for r in results})==len(hashes)
assert len({r['problem']['rhs_hash'] for r in results})==1
print('LOWER_DONE',len(results),flush=True)
"""
    pack="""import base64,json,zlib,hashlib
from pathlib import Path
assert [(r['theta'],r['construction'],r['rank_cap']) for r in results]==[(t,m,c) for t in hashes for m,c in [('baseline',None),('direct',200),('direct',343)]]
raw=json.dumps(results,separators=(',',':'),allow_nan=False).encode()
Path('overflow_weak_L4.json').write_bytes(raw)
data=base64.b64encode(zlib.compress(raw,9)).decode()
print('WEAK_ARCHIVE',hashlib.sha256(raw).hexdigest(),len(data))
for start in range(0,len(data),1800):
    print('WEAK_PART',start,data[start:start+1800])
print('WEAK_END')
"""
    download="""from google.colab import files
files.download('overflow_weak_L4.json')
"""
    cells=[dict(cell_type='markdown',metadata={'id':'weaknote'},source=[
        '### 弱耦合溢出排队模型 · 7⁷ · θ = 0.01, 0.001\n',
        '右端为末队列已满的指示函数。仅在 NVIDIA L4 上运行。每种转移概率均运行 DGMRES(40) 和直接构造的 TT-sDGMRES（秩上限 200、343）。第二个单元打包六组结果，第三个下载。'])]
    for i,part in enumerate((launch,pack,download)):
        compile(part,'<cell>','exec')
        cells.append(dict(cell_type='code',execution_count=None,metadata={'id':'weak'+str(i)},outputs=[],source=part.splitlines(keepends=True)))
    nb=dict(nbformat=4,nbformat_minor=0,metadata=dict(accelerator='GPU',colab=dict(name=NAME,gpuType='L4',provenance=[]),
                 kernelspec=dict(name='python3',display_name='Python 3')),cells=cells)
    OUT.mkdir(exist_ok=True)
    (OUT/NAME).write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
    print(OUT/NAME,hashes)


def read(path):
    text=path.read_text(encoding='utf-8-sig')
    if path.suffix=='.ipynb':
        text='\n'.join(''.join(o.get('text',[])) for c in json.loads(text)['cells'] for o in c.get('outputs',[]))
    if text.lstrip().startswith('['):
        rows=json.loads(text)
    else:
        text='WEAK_ARCHIVE '+text.rsplit('WEAK_ARCHIVE ',1)[1].split('WEAK_END',1)[0]
        h,n=re.findall(r'WEAK_ARCHIVE\s+([a-f0-9]{64})\s+(\d+)',text)[-1]
        parts=re.findall(r'WEAK_PART\s+(\d+)\s+([A-Za-z0-9+/=]+)',text)
        data=''
        for offset,piece in parts:
            assert int(offset)==len(data)
            data+=piece
        assert len(data)==int(n)
        raw=zlib.decompress(base64.b64decode(data))
        assert hashlib.sha256(raw).hexdigest()==h
        rows=json.loads(raw)
    refs=json.loads((DIRECT/'records.json').read_text(encoding='utf8'))
    # Older archives contain two extra trials. Ignore them for this comparison.
    rows=[r for r in rows if r['construction'] in ('baseline','direct')]
    levels=sorted({r['theta'] for r in rows},reverse=True)
    assert tuple(levels) in ((.05,),THETAS,(.05,)+THETAS)
    assert len({r['problem']['operator_hash'] for r in rows})==len(levels)
    for theta in levels:
        group=[r for r in rows if r['theta']==theta]
        _,digest=make(theta=theta)
        assert len(group)==len(refs)==3
        assert group[0]['source_sha256']==digest or (theta==.05 and group[0]['source_sha256']==ARCHIVE_DIGEST)
        for i,(r,ref) in enumerate(zip(group,refs)):
            check_row(r,False)
            assert r['source_sha256']==group[0]['source_sha256'] and r['strategy']==ref['strategy']
            assert r['construction']==('baseline' if i==0 else 'direct')
            assert r['config']==ref['config'] and r['problem']['rhs_hash']==ref['problem']['rhs_hash']
            assert r['problem']['operator_hash']!=ref['problem']['operator_hash']
            assert r['env']==group[0]['env'] and r['problem']==group[0]['problem']
            print(theta,r['construction'],r['strategy'],r['status'],r.get('correction_directions',r['steps']),r['online'],r['dense_check'])
    if all(t in levels for t in THETAS):
        assert all(r['env']==rows[-1]['env'] for r in rows if r['theta'] in THETAS)
    archive=OUT/'records.json'
    prior=json.loads(archive.read_text(encoding='utf8')) if archive.exists() else []
    key=lambda r:(r['theta'],r['construction'],r['rank_cap'])
    indexed={key(r):r for r in prior}
    for r in rows:
        if key(r) in indexed and indexed[key(r)]!=r:
            raise ValueError(f"Conflicting measurements for {key(r)}")
        indexed[key(r)]=r
    if len(indexed)==len(prior):
        return
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        dest=Path(work)/archive.name
        dest.write_text(json.dumps(list(indexed.values()),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
        dest.replace(archive)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--build',action='store_true')
    ap.add_argument('--read',type=Path)
    args=ap.parse_args()
    if args.check:
        for theta in THETAS:
            run(*make(True,theta))
    if args.build:build()
    if args.read:read(args.read)
