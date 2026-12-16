"""Build and audit the L4 Neumann storage sweep from the original Figure 5.1 code."""
import base64, hashlib, inspect, json, os, re, subprocess, sys, tempfile, zipfile, zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'output' / 'experiments' / HERE.name
OUT = BASE / 'neumann_storage'
NB = OUT / 'Neumann_storage.ipynb'
ARCHIVE = BASE / 'neumann_sketches_12pow7' / 'neumann_sketches.zip'
ORDERS = [3, 4, 5, 6, 8]
HEADER = """## Neumann–Poisson 存储量随张量阶数的变化

选择 NVIDIA L4 后运行下方单元。每维 12 点，FP64，零初值，不重启。d=3,4,5,6 运行普通 DGMRES 和两种 TT-sDGMRES，d=8 仅运行 KRP 与 TTStack 两种 TT 方法。d=7 使用图 5.1 已保存的数据。容差 1e-8，最多 300 步或 1000 秒。两张固定草图各 480 行，TTStack 块秩 8，最多从 16 个候选方向选择 4 个，历史秩预测随机截断，容差 1e-8，秩上限 200。

记录保留的基向量字节数和求解期间 PyTorch 分配的峰值显存，不含停止后的复核。d=8 禁止展开全维向量，改用二次幂 MPO 在 TT 格式中复核终值。每组结果独立校验。"""
TT_CHECK = """
def tt_precheck(p):
    from engine import stable_norm
    from suite_models import apply_mpo, power_mpo
    b=p['b']
    v=p['action'](p['action'](b))
    one=core.TTN([torch.ones_like(c) for c in b.cores])
    ref=apply_mpo(power_mpo(p['local'],2),b)
    errs=dict(square=stable_norm(core.ttn_axpy(v,ref,-1.,eps=None))/stable_norm(v),
              null_action=stable_norm(p['action'](one))/stable_norm(one))
    if not all(e<2e-11 for e in errs.values()):
        raise ArithmeticError(errs)
    return errs

def tt_verify(p,r):
    from engine import stable_norm
    from suite_models import apply_mpo, power_mpo
    if torch.cuda.is_available(): torch.cuda.synchronize()
    ti=time.perf_counter()
    x=r.pop('_solution')
    g=p['action'](p['b'])
    v=apply_mpo(power_mpo(p['local'],2),x)
    val=stable_norm(core.ttn_axpy(g,v,-1.,eps=None))/stable_norm(g)
    assert math.isfinite(val)
    r.update(tt_check=val, verification_kind='TT: Ab - A^2 x',rel_error=None,
             verification_seconds=time.perf_counter()-ti)
    if abs(val-r['residual'])>max(2.e-10,val*1.e-5):
        r['status']='verification_mismatch'
    if r['status']=='converged' and val>r['config']['tol']:
        r['status']='tolerance_missed'

"""

def bundle():
    with zipfile.ZipFile(ARCHIVE) as z:
        cfg=json.loads(z.read('sources/config.json'))
        files={n[8:]:z.read(n).decode('utf8') for n in z.namelist()
               if n.startswith('sources/') and n.endswith('.py')}
    def edit(name, a, b):
        assert files[name].count(a)==1,(name,a)
        files[name]=files[name].replace(a,b)
    w='suite_worker.py'
    edit(w,'def verify(p,r):',TT_CHECK+'def verify(p,r):')
    edit(w,'audit=precheck(p)',"audit=tt_precheck(p) if job['d']==8 else precheck(p)")
    edit(w,'            full(warm,dict(base,strategy=\'sdgmres16\'))',
         "            if job['d']<8: dense(warm,dict(base,strategy='dgmres'))")
    edit(w,'                verify(p,r)',"""                if job['d']==8:
                    tt_verify(p,r)
                else:
                    verify(p,r)
                    r['verification_kind']='dense stencil'
                r['verified_residual']=r.get('tt_check',r.get('dense_check'))""")
    edit(w,"r['sketch_type']='gaussian_krp'","r['sketch_type']=None if name=='dgmres' else 'gaussian_krp'")
    edit(w,"r['points']=sorted(r['trace']+r.pop('extra_trace'),key=lambda t:t['step'])",
         "r.pop('extra_trace',None)")
    edit(w,"%.6e'%r['dense_check']","%.6e'%r['verified_residual']")
    edit(w,"ArithmeticError((r['residual'],r['dense_check']))","ArithmeticError((r['residual'],r['verified_residual']))")
    edit('suite_models.py','def _dense(tt):',"def _dense(tt):\n    if len(tt.cores)>=8: raise AssertionError('no dense expansion for d=8')")
    # Count core elements in both maps, not the full 480-by-N arrays.
    edit('suite_solver.py',"strategy=strategy,extra_trace=extra_trace",
         "strategy=strategy,sketch_bytes=sum(c.numel()*c.element_size() for m in (S,theta) for c in m.cores),extra_trace=extra_trace")
    for key,s in files.items():
        compile(s,key,'exec')
    return dict(files=files,config=cfg)

def sweep(blob, digest, smoke=False):
    import base64,hashlib,json,sys,subprocess,tempfile,os,zlib
    from pathlib import Path
    data=zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(data).hexdigest()==digest
    payload=json.loads(data)
    if smoke:
        # The archived Colab kernel guards are CUDA-only. Use CPU counterparts for the tiny test.
        for key, text in payload['files'].items():
            if key.endswith(('sketches.py','fused_sketch.py','original_krp.py')):
                payload['files'][key]=text.replace('device.type != "cuda"','device.type != "cpu"').replace('.to("cuda")','.to("cpu")')
    if not smoke:
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).strip()
        print('DEVICE:',gpu,flush=True)
        if 'NVIDIA L4,' not in gpu: raise RuntimeError('L4 required; no run started')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
             PYTHONIOENCODING='utf-8',PYTORCH_ALLOC_CONF='expandable_segments:True')
    collected=[]
    with tempfile.TemporaryDirectory(prefix='neumann_storage_') as tmp:
        root=Path(tmp)
        for name,text in payload['files'].items():
            path=root/name
            assert root.resolve() in path.resolve().parents
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(text,encoding='utf8')
        for d in ([3,8] if smoke else [3,4,5,6,8]):
            methods=['dgmres','krp16','two16'] if d<8 else ['krp16','two16']
            n=(8 if d==3 else 3) if smoke else 12
            c=dict(payload['config'],arms=methods,n=n,d=d,N=n**d)
            if smoke: c.update(device='cpu',maxit=4,period=2,rank_cap=20)
            (root/'config.json').write_text(json.dumps(c),encoding='utf8')
            print('ORDER',d,'N',c['N'],flush=True)
            proc=subprocess.Popen([sys.executable,'-u','-B','suite_worker.py'],cwd=tmp,env=env,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
            seen=[]
            for line in proc.stdout:
                if line.startswith('SUITE_RECORD '):
                    _,case,arm,h,b=line.split()
                    raw=zlib.decompress(base64.b64decode(b))
                    assert hashlib.sha256(raw).hexdigest()==h
                    r=json.loads(raw)
                    assert r['config']['d']==d and r['method']==arm and arm not in seen
                    if not smoke: assert r['env']['gpu']=='NVIDIA L4' and r['peak_allocated_bytes']>0
                    if arm!='dgmres':
                        ranks=r['basis_ranks']
                        used=sum(8*n*sum(i*j for i,j in zip([1]+v,v+[1])) for v in ranks)
                        assert used==r['peak_basis_bytes']
                        if not smoke:
                            assert r['sketch_bytes']==2*480*8*n*(d if arm=='krp16' else 8*(d-1)+1)
                    else:
                        assert r['peak_basis_bytes']==r['arnoldi_steps']*n**d*8
                    seen.append(arm)
                    collected.append(r)
                    print('STORAGE',d,arm,r['status'],r['steps'],r['peak_basis_bytes'],r.get('peak_allocated_bytes'),r['verified_residual'],flush=True)
                    if not smoke: print('STORAGE_DATA',h,b,flush=True)
                elif not line.startswith(('SUITE_CHECK','SUITE_FINISHED','SUITE_DEVICE','SUITE_DONE')):
                    print(line.rstrip(),flush=True)
            if proc.wait()!=0 or seen!=methods: raise RuntimeError((d,seen,methods))
    print('STORAGE_VERIFIED',len(collected),flush=True)
    return collected

def code():
    data=json.dumps(bundle(),ensure_ascii=False,separators=(',',':')).encode()
    return base64.b64encode(zlib.compress(data,9)).decode(),hashlib.sha256(data).hexdigest()

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    blob,h=code()
    meta={'accelerator':'GPU','colab':{'gpuType':'L4','provenance':[],'machine_shape':'hm'},
          'kernelspec':{'name':'python3','display_name':'Python 3'}}
    cell=inspect.getsource(sweep)+'\nresults = sweep(\n    '+repr(blob)+',\n    '+repr(h)+')\n'
    nb={'nbformat':4,'nbformat_minor':0,'metadata':meta,'cells':[
        dict(cell_type='markdown',metadata={'id':'storage-protocol'},source=HEADER.splitlines(True)),
        dict(cell_type='code',metadata={'id':'storage-run'},execution_count=None,outputs=[],source=cell.splitlines(True))]}
    if NB.exists() and json.loads(NB.read_text(encoding='utf8'))['cells'][1]['outputs']:
        raise FileExistsError('Preserving executed notebook')
    NB.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
    print(NB)
    print('sha256',h)

if __name__=='__main__':
    if sys.argv[1:] == ['--check']: sweep(*code(),smoke=True)
    elif sys.argv[1:] == ['--prepare']: prepare()
    else: raise SystemExit('Choose --prepare or --check')
