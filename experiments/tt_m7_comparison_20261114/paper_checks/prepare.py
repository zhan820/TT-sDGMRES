"""Generate the five figure studies from Fig. 5.1's archived code, or run tiny CPU checks."""
from pathlib import Path
import argparse, hashlib, json, base64, inspect, os, subprocess, sys, tempfile, zlib, zipfile
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from ttstack_study import ARCH, BASE, bundle
OUT=BASE/'paper_checks'
NB=OUT/'convection_bounds_L4.ipynb'

def schedule(smoke):
    batches=[]
    for i in range(1 if smoke else 3):
        batch=[]
        for case in ('convection','jordan'):
            pairs=[(1e-12,1e-12)]+[(r,1e-12) for r in (1e-8,1e-5,1e-3)]+[(1e-12,r) for r in (1e-8,1e-5,1e-3)]
            for j,(b,x) in enumerate(pairs):
                batch.append(dict(id=f'd{i}_{case}_{j}',kind='diag',case=case,n=8,d=3 if smoke else 4,
                                  repeat=i,arm='w2',rows=480,eps_b=b,eps_x=x,
                                  m=4 if smoke else 16,maxit=4 if smoke else 16))
        batches.append(batch)
    arms=['direct','w2','w1','w4','w8','full','pick4','s128','s256','s768','s1024']
    for i in range(1 if smoke else 5):
        order=arms[(i*3)%11:]+arms[:(i*3)%11]
        if i%2: order.reverse()
        batches.append([dict(id=f'p{i}_{arm}',kind='perf',case='convection',n=8 if smoke else 12,
                             d=3 if smoke else 7,repeat=i,arm=arm,rows=int(arm[1:]) if arm.startswith('s') else 480,
                             eps_b=1e-8,eps_x=1e-8,m=4 if smoke else 40,maxit=6 if smoke else 300)
                        for arm in order])
    for batch in batches:
        for j in batch:
            j.update(smoke=smoke,tol=1e-8,seconds=1000,rank_cap=200)
    assert sum(map(len,batches))==(25 if smoke else 97)
    return batches

def payload(smoke):
    if hashlib.sha256(ARCH.read_bytes()).hexdigest()!='0b32f35e5aef537552c457ce20eedeff153c48facfca49582bc51e0430c53daf':
        raise ValueError('Archived problem changed')
    obj=json.loads(zlib.decompress(base64.b64decode(bundle(smoke=smoke,only_solver=True)[0])))
    fs=obj['files']
    for name in ('worker.py','contraction.py','bounds_eval.py'):
        fs[name]=(HERE/name).read_text(encoding='utf8')
    # Only the small Jordan diagnostic uses the shifted regular block.
    assert fs['suite_models.py'].count('= np.eye(m) + _laplace(m)')==1
    fs['suite_models.py']=fs['suite_models.py'].replace('= np.eye(m) + _laplace(m)','= 8.*np.eye(m) + _laplace(m)').replace('shift=1.,','shift=8.,')
    for name,code in fs.items(): compile(code,name,'exec')
    data=json.dumps(dict(files=fs,smoke=smoke,batches=schedule(smoke)),separators=(',',':'),ensure_ascii=False).encode()
    return base64.b64encode(zlib.compress(data,9)).decode(),hashlib.sha256(data).hexdigest()

def launch(data,checksum,number,dest):
    import base64,hashlib,json,os,subprocess,sys,tempfile,zlib
    from pathlib import Path
    raw=zlib.decompress(base64.b64decode(data))
    if hashlib.sha256(raw).hexdigest()!=checksum: raise ValueError('Notebook payload checksum mismatch')
    spec=json.loads(raw)
    smoke=spec['smoke']
    gpu='CPU' if smoke else 'L4'
    if not smoke:
        actual=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=name','--format=csv,noheader'],text=True).strip()
        if actual!='NVIDIA L4': raise RuntimeError('Expected NVIDIA L4, got '+actual)
    folder=Path(dest)
    folder.mkdir(parents=True,exist_ok=True)
    todo=[]
    for cfg in spec['batches'][number]:
        path=folder/('run_'+cfg['id']+'.json')
        if path.exists():
            old=json.loads(path.read_bytes())
            if old['source_hash']!=checksum or not all(old[k]==v for k,v in cfg.items()): raise ValueError(path)
            print('Already saved',cfg['id'])
        else: todo.append(cfg)
    if not todo: return
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONIOENCODING='utf8',
             PYTORCH_ALLOC_CONF='expandable_segments:True')
    with tempfile.TemporaryDirectory(prefix='paper_checks_') as td:
        root=Path(td)
        for fn,src in spec['files'].items():
            f=root/fn
            if root.resolve() not in f.resolve().parents: raise ValueError(fn)
            f.parent.mkdir(exist_ok=True,parents=True)
            f.write_text(src,encoding='utf8')
        (root/'jobs.json').write_text(json.dumps(dict(jobs=todo,hash=checksum,smoke=smoke,gpu=gpu)),encoding='utf8')
        i=0
        with subprocess.Popen([sys.executable,'-u','-B','worker.py'],cwd=td,env=env,text=True,
                              encoding='utf8',errors='replace',stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as proc:
            for line in proc.stdout:
                if not line.startswith('RESULT '):
                    print(line.strip(),flush=True)
                    continue
                _,h,encoded=line.split()
                rec=zlib.decompress(base64.b64decode(encoded))
                row=json.loads(rec)
                if (hashlib.sha256(rec).hexdigest()!=h or row['source_hash']!=checksum or
                    not all(row[k]==v for k,v in todo[i].items()) or gpu not in row['gpu']): raise RuntimeError('Result mismatch')
                path=folder/('run_'+row['id']+'.json')
                path.with_suffix('.part').write_bytes(rec)
                path.with_suffix('.part').replace(path)
                if not smoke: print('ARCHIVE_ROW',h,encoded,flush=True)
                i+=1
        if proc.returncode or i!=len(todo): raise RuntimeError('Incomplete batch')
    print('BATCH_SAVED',number,i,flush=True)

def check():
    data,sha=payload(True)
    with tempfile.TemporaryDirectory(prefix='tiny_case_') as dest:
        for i in range(2): launch(data,sha,i,dest)
        rows=[json.loads(f.read_bytes()) for f in Path(dest).glob('run_*.json')]
        assert len(rows)==25 and all(r['smoke'] and r['gpu']=='CPU' for r in rows)
        for r in rows:
            if r['kind']=='diag':
                for h in r['trace']:
                    assert h['identity_error']<1.e-10
                    for m in ('true_bound','decay_bound','gap_qr'):
                        if h[m] is not None:
                            assert h[m]+1e-9>=h['gap' if m=='gap_qr' else 'true_residual']
            else:
                assert r['status'] in ('iteration_limit','converged')
                assert r['steps']==6 and r['cycles']==2
                assert r['projections']+r['steps']+r['cycles']==r['rounds']
        print('CPU checks passed',flush=True)
        subprocess.run([sys.executable,'-B',str(HERE/'report.py'),dest],check=True)

def prepare():
    data,sha=payload(False)
    OUT.mkdir(parents=True,exist_ok=True)
    cells=[]
    def add(code,md=False):
        cell=dict(cell_type='markdown' if md else 'code',metadata={'id':f'checks{len(cells):02d}'},source=code.splitlines(True))
        if not md:
            compile(code,'cell','exec')
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add("""# TT-sDGMRES · 奇异对流扩散与 Jordan 系统
NVIDIA L4，FP64。图 5.10–5.11 在 8⁴ 上做三轮诊断，图 5.8、5.9、5.12 在 12⁷ 上做五轮配对求解。重复执行会核对配置并跳过本次运行时已经完成的记录。每条实测记录同时保存在输出中。""",True)
    add("""import subprocess, json, zipfile
from pathlib import Path
device=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
print(device)
assert device=='NVIDIA L4', 'GPU mismatch, no measurements started'
dest=Path('convection_results')
"""+inspect.getsource(launch)+"\nchecksum="+repr(sha)+"\ndata=(\n"+'\n'.join(repr(data[i:i+110]) for i in range(0,len(data),110))+"\n)\nprint('Verified L4, ready for 97 runs')")
    for i in range(8):
        subtitle=('8⁴ diagnostics '+str(i+1)+'/3' if i<3 else '12⁷ paired solvers '+str(i-2)+'/5')
        add('# '+subtitle+'\nlaunch(data,checksum,'+str(i)+',dest)')
    add("""items=sorted(dest.glob('run_*.json'))
assert len(items)==97
with zipfile.ZipFile('convection_results.zip','w',zipfile.ZIP_DEFLATED) as out:
    for path in items:
        r=json.loads(path.read_bytes())
        assert r['gpu']==device and not r['smoke'] and r['source_hash']==checksum
        out.write(path,path.name)
print('Complete',len(items),'GPU',device,'convection_results.zip')""")
    obj=dict(nbformat=4,nbformat_minor=0,cells=cells,metadata=dict(accelerator='GPU',
             colab=dict(name=NB.name,gpuType='L4',provenance=[]),
             kernelspec=dict(name='python3',display_name='Python 3')))
    if NB.exists() and any(c.get('outputs') for c in json.loads(NB.read_bytes())['cells']):
        raise FileExistsError('Refusing to replace a notebook with results')
    NB.write_text(json.dumps(obj,ensure_ascii=False),encoding='utf8')
    (OUT/'plan.json').write_text(json.dumps(dict(source_hash=sha,batches=schedule(False)),indent=2),encoding='utf8')
    print(NB,NB.stat().st_size,sha)

def recover(filename):
    import re
    obj=json.loads(Path(filename).read_bytes())
    plan=json.loads((OUT/'plan.json').read_bytes())
    configs={j['id']:j for b in plan['batches'] for j in b}
    seen=set()
    for c in obj['cells']:
        block=''.join(''.join(o.get('text',[])) for o in c.get('outputs',[]))
        for h,data in re.findall(r'ARCHIVE_ROW ([0-9a-f]{64}) ([A-Za-z0-9+/=]+)',block):
            rec=zlib.decompress(base64.b64decode(data))
            assert hashlib.sha256(rec).hexdigest()==h
            row=json.loads(rec)
            name=row['id']
            assert row['source_hash']==plan['source_hash'] and row['gpu']=='NVIDIA L4'
            assert all(row[k]==v for k,v in configs[name].items())
            path=OUT/('run_'+name+'.json')
            if path.exists() and json.loads(path.read_bytes())!=row:
                raise ValueError('Conflicting measurement '+name)
            if not path.exists(): path.write_bytes(rec)
            seen.add(name)
    print(len(seen),'verified records in notebook',len(list(OUT.glob('run_*.json'))),'on disk')
    if len(seen)==len(configs):
        NB.write_bytes(Path(filename).read_bytes())
        subprocess.run([sys.executable,'-B',str(HERE/'report.py'),str(OUT)],check=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    act=parser.add_mutually_exclusive_group(required=True)
    act.add_argument('--prepare',action='store_true')
    act.add_argument('--check',action='store_true')
    act.add_argument('--read')
    args=parser.parse_args()
    if args.prepare: prepare()
    elif args.check: check()
    else: recover(args.read)
