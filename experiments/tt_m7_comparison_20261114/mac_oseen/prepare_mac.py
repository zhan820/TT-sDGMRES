"""Build a self-contained L4 notebook or run only a small local check."""
from pathlib import Path
import argparse, inspect, sys, tempfile, base64, json, hashlib, zlib, subprocess, re
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'paper_checks'))
import prepare
OUT=prepare.BASE/'mac_oseen'
NAME='TT_MAC_Oseen_L4.ipynb'

def pack(smoke):
    fs=json.loads(zlib.decompress(base64.b64decode(prepare.payload(smoke)[0])))['files']
    for file in ('model.py','audit.py','run_pair.py'):
        fs[file]=(HERE/file).read_text(encoding='utf8')
    for name,source in fs.items():
        compile(source,name,'exec')
    raw=json.dumps(fs,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
    return base64.b64encode(zlib.compress(raw,9)).decode(),hashlib.sha256(raw).hexdigest()

def launch(encoded,digest,smoke,folder):
    from pathlib import Path
    import tempfile, base64, json, zlib, hashlib, os, sys, subprocess
    folder=Path(folder).resolve()
    if not smoke:
        card=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
        print('ACTUAL_GPU',card,flush=True)
        if card!='NVIDIA L4':
            raise RuntimeError('L4 required: no test started.')
    raw=zlib.decompress(base64.b64decode(encoded))
    if hashlib.sha256(raw).hexdigest()!=digest: raise ValueError('Source mismatch')
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             NUMEXPR_NUM_THREADS='1',PYTHONIOENCODING='utf8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    folder.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        for filename,src in json.loads(raw).items():
            path=root/filename
            if root.resolve() not in path.resolve().parents: raise ValueError(filename)
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text(src,encoding='utf8')
        command=[sys.executable,'-B','-u','run_pair.py','check' if smoke else 'run',digest,str(folder)]
        with subprocess.Popen(command,cwd=root,env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,encoding='utf8') as proc:
            for line in proc.stdout: print(line,end='',flush=True)
        if proc.returncode: raise RuntimeError('Worker failed')

def build():
    data,sha=pack(False)
    OUT.mkdir(exist_ok=True,parents=True)
    nb=OUT/NAME
    if nb.exists() and any(c.get('outputs') for c in json.loads(nb.read_bytes())['cells']):
        raise RuntimeError('Saved measurements in notebook')
    cells=[]
    def add(code,markdown=False):
        cell=dict(cell_type='markdown' if markdown else 'code',metadata={'id':'mac'+str(len(cells))},
                  source=code.splitlines(keepends=True))
        if not markdown:
            compile(code,'cell','exec')
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('# TT-sDGMRES · MAC Oseen · L4\n二维 3456 × 3456，含零位的 TT 形状为 12⁷。固定风场 (1,2)，黏性系数 1。直接与递推构造各一次，窗口 2，每 40 步重启。独立复核不计入净求解时间。',True)
    text=inspect.getsource(launch)+"\ndigest="+repr(sha)+"\nencoded=(\n"+'\n'.join(repr(data[i:i+120]) for i in range(0,len(data),120))+"\n)\nlaunch(encoded,digest,False,'mac_oseen')"
    add(text)
    add("""from pathlib import Path
import zipfile
from google.colab import files
with zipfile.ZipFile('mac_oseen_L4.zip','w',zipfile.ZIP_DEFLATED) as z:
    for k in ('direct','w2'):
        p=Path('mac_oseen')/('run_'+k+'.json')
        z.write(p,p.name)
files.download('mac_oseen_L4.zip')""")
    notebook=dict(nbformat=4,nbformat_minor=0,cells=cells,
                  metadata=dict(accelerator='GPU',colab=dict(name=NAME,gpuType='L4',provenance=[]),
                                kernelspec=dict(name='python3',display_name='Python 3')))
    nb.write_text(json.dumps(notebook,ensure_ascii=False),encoding='utf8')
    (OUT/'source.sha256').write_text(sha+'\n')
    print(nb,nb.stat().st_size,sha)

def recover(path):
    import zipfile
    sha=(OUT/'source.sha256').read_text().strip()
    if path.suffix=='.zip':
        with zipfile.ZipFile(path) as z: records=[z.read('run_'+k+'.json') for k in ('direct','w2')]
    else:
        text=path.read_text(encoding='utf-8-sig')
        if path.suffix=='.ipynb':
            text='\n'.join(''.join(o.get('text',[])) for c in json.loads(text)['cells'] for o in c.get('outputs',[]))
        records=[]
        for h,s in re.findall(r'ARCHIVE_ROW ([0-9a-f]{64}) ([A-Za-z0-9+/=]+)',text):
            raw=zlib.decompress(base64.b64decode(s))
            if hashlib.sha256(raw).hexdigest()!=h: raise ValueError('bad row')
            records.append(raw)
    seen=set()
    for raw in records:
        r=json.loads(raw)
        k=r['arm']
        if k not in ('direct','w2') or r['gpu']!='NVIDIA L4' or r['smoke'] or r['source_hash']!=sha or r['shape']!=[12]*7:
            raise ValueError('inconsistent result')
        dest=OUT/('run_'+k+'.json')
        if dest.exists() and json.loads(dest.read_bytes())!=r:
            raise ValueError('existing measurement differs')
        dest.write_bytes(raw)
        seen.add(k)
    if len(seen)!=2: raise RuntimeError('Need both arms')
    subprocess.run([sys.executable,'-B',str(HERE/'report.py'),str(OUT)],check=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    flags=parser.add_mutually_exclusive_group(required=True)
    flags.add_argument('--check',action='store_true')
    flags.add_argument('--build',action='store_true')
    flags.add_argument('--read',type=Path)
    args=parser.parse_args()
    if args.check:
        with tempfile.TemporaryDirectory() as td:
            launch(*pack(True),True,td)
            subprocess.run([sys.executable,'-B',str(HERE/'report.py'),td],check=True)
    elif args.build: build()
    else: recover(args.read)
