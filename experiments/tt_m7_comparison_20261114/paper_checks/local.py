"""Local CPU runner, full measurements only with --run. Never connects to Colab."""
import sys, os, json, tempfile, base64, hashlib, zlib, subprocess
from pathlib import Path
from prepare import OUT, HERE, schedule, payload
DEST=OUT/'local_cpu'

def create(*,performance=False):
    boot=json.loads(zlib.decompress(base64.b64decode(payload(True)[0])))
    fs=boot['files']
    body=fs['worker.py']
    body=body.replace("dev='cpu' if spec['smoke'] else 'cuda'","dev='cpu'")
    body=body.replace("gpu='CPU' if dev=='cpu' else torch.cuda.get_device_name(0)","gpu=spec['gpu']")
    body=body.replace("check=precheck(p)","check=precheck(p) if job['kind']=='diag' else check_local(p)")
    body=body.replace("if dev=='cuda':\n                warm=","if True:\n                warm=")
    body=body.replace("    op=p['A_operator']","    if p['index']==1 and len(p['shape'])==7: return slices_check(p,x)\n    op=p['A_operator']")
    body=body.replace('from bounds_eval import evaluate_bounds','from bounds_eval import evaluate_bounds\nfrom local_check import slices_check,check_local')
    body=body.replace("        print('START',job['id'],flush=True)","        print('START',job['id'],flush=True)")
    body=body.replace('            steps+=k',"""            steps+=k
            if not cfg.get('warm',False):
                print('CYCLE',cfg['id'],steps,'eta %.4e'%actual,'rank',max(ranks),'t %.2f'%(_stamp()-start),flush=True)""")
    body=body.replace('dict(job,m=2,maxit=2,arm=arm)','dict(job,m=2,maxit=2,arm=arm,warm=True)')
    fs['worker.py']=body
    fs['local_check.py']=(HERE/'local_check.py').read_text(encoding='utf8')
    if performance:
        # The Linux reference exponential for the fourth of the 12 points is
        # one ulp below the Windows implementation. The full reference SHA is
        # still checked in worker.py before the first performance measurement.
        line="        starts = [_gauss(n, .35)]*d"
        assert fs['suite_models.py'].count(line)==1
        fs['suite_models.py']=fs['suite_models.py'].replace(line,line+"""
        if n==12 and d==7:
            ref=0.9665446558019467
            if abs(starts[0][3]-ref)>np.spacing(ref):
                raise ArithmeticError('Unexpected value in the 12-point Gaussian')
            starts[0][3]=ref""")
    for name,code in fs.items(): compile(code,name,'exec')
    digest=hashlib.sha256(json.dumps(fs,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    return fs,digest

def go(choices):
    if 0 in choices and 3 in choices:
        go(range(3))
        go(range(3,8))
        return
    model=subprocess.check_output(['powershell.exe','-NoProfile','-Command','(Get-CimInstance Win32_Processor).Name'],
                                  text=True).strip()
    batches=schedule(False)
    device='CPU '+model
    files,checksum=create(performance=3 in choices)
    DEST.mkdir(parents=True,exist_ok=True)
    todo=[]
    for index in choices:
        for j in batches[index]:
            p=DEST/('run_'+j['id']+'.json')
            if p.exists():
                r=json.loads(p.read_bytes())
                if not (r['gpu']==device and r['source_hash']==checksum and all(r[k]==v for k,v in j.items())):
                    raise RuntimeError('Record from another configuration: '+str(p))
            else:
                todo.append(j)
    if not todo:
        print('Verified all saved results for these batches.',flush=True)
        return
    print('Device',device,'single-threaded FP64. Pending',len(todo),checksum,flush=True)
    from datetime import datetime
    log_path=DEST/'progress.log'
    def note(msg):
        print(msg,flush=True)
        with log_path.open('a',encoding='utf8') as f:
            print(datetime.now().isoformat(timespec='seconds'),msg,file=f)
    note('Begin '+device+' FP64, pending '+str(len(todo)))
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             NUMEXPR_NUM_THREADS='1',PYTHONIOENCODING='utf-8')
    with tempfile.TemporaryDirectory(prefix='ttd_local_') as td:
        root=Path(td)
        for name,src in files.items():
            f=root/name
            if root.resolve() not in f.resolve().parents:raise ValueError(name)
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_text(src,encoding='utf8')
        (root/'jobs.json').write_text(json.dumps(dict(jobs=todo,hash=checksum,smoke=False,gpu=device)),encoding='utf8')
        i=0
        with subprocess.Popen([sys.executable,'-B','-u','worker.py'],cwd=td,env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace') as proc:
            for line in proc.stdout:
                if not line.startswith('RESULT '):
                    note(line.strip())
                    continue
                _,h,encoded=line.split()
                body=zlib.decompress(base64.b64decode(encoded))
                r=json.loads(body)
                if not (hashlib.sha256(body).hexdigest()==h and r['source_hash']==checksum and
                        all(r[k]==v for k,v in todo[i].items()) and r['gpu']==device):raise RuntimeError('Record mismatch')
                p=DEST/('run_'+r['id']+'.json')
                p.with_suffix('.part').write_bytes(body)
                p.with_suffix('.part').replace(p)
                i+=1
        if proc.returncode or i!=len(todo): raise RuntimeError('Incomplete job, saved '+str(i))
        note('Saved '+str(i)+' new records.')
    if len(list(DEST.glob('run_*.json')))==97:
        subprocess.run([sys.executable,'-B',str(HERE/'report.py'),str(DEST)],check=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True,action='store_true')
    parser.add_argument('--part',choices=['diag','perf','all'],default='all')
    args=parser.parse_args()
    go(dict(diag=range(3),perf=range(3,8),all=range(8))[args.part])
