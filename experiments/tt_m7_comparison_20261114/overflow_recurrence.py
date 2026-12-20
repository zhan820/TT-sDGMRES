"""Pair the two saved Figure 5.3 runs with Hessenberg construction on L4."""
from pathlib import Path
import argparse, base64, hashlib, json, re, zlib

ROOT = Path(__file__).resolve().parents[2] / 'output/experiments/tt_m7_comparison_20261114'
DIRECT = ROOT / 'overflow_comparison'
OUT = ROOT / 'overflow_recurrence'
NAME = 'Overflow_Recurrence_L4.ipynb'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def make(small):
    # The executed notebook, not a later checkout, fixes the reference code.
    nb = json.loads((DIRECT/'Overflow_Comparison.ipynb').read_text(encoding='utf8'))
    src = ''.join(next(c for c in nb['cells'] if c['cell_type']=='code')['source'])
    blob, token = re.search(r"results=run\('([^']+)','([^']+)'\)",src).groups()
    raw = zlib.decompress(base64.b64decode(blob))
    assert sha(raw)==token=='e43d97b44271192f7afab9ce497ff1f605d44688522d7d5bfae7573be4db7f1c'
    job = json.loads(raw)
    fs=job['files']
    key, = [f for f in fs if f.endswith('/engine.py')]
    s=fs[key]
    head,tail=s.split('        basis=[orth.initialize(g,timer)]')
    candidate,extension=tail.split("            phase='basis_generation'")
    candidate=candidate[candidate.index('            W=np.column_stack(columns)'):].split("            if k==cfg['maxit']: break")[0]
    extension,rest=extension.split('    except Exception as exc:',1)
    extension=extension.replace("            info=orth.steps[-1]", """            info=orth.steps[-1]
            H[info['selected_indices'],j]=info['selected_coefficients']
            H[j+1,j]=wn""").replace('if k%10==0:', 'if (j+1)%10==0:').replace('dict(iteration=k,','dict(iteration=j+1,')
    init="""        basis=[orth.initialize(g,timer)]
        # q1 is normalized in the auxiliary sketch. S and theta are distinct.
        H=np.zeros((cfg['maxit']+2,cfg['maxit']+1))
        SQ=np.empty((cfg['rows'],cfg['maxit']+2),order='F')
        SQ[:,0]=sg/orth.metadata['initial_sketch_norm']
        for j in range(cfg['maxit']+1):
            if j and elapsed()>=cfg['seconds']:
                status='time_limit'; break
            phase='basis_generation'"""
    recur="""            phase='sketched_Hessenberg'
            SQ[:,j+1]=common._as_numpy(S.apply(vi))
            if j==0: continue
            k=j
            # a=1, correction k needs k+1 Arnoldi columns and k+2 stored TT vectors.
            col=SQ[:,:k+2] @ (H[:k+2,:k+1] @ H[:k+1,k-1])
            columns.append(col)
"""
    if small:
        recur+="""            # Independent test of the assembled matrix and an untruncated column.
            explicit=(SQ[:,:k+2] @ H[:k+2,:k+1]) @ H[:k+1,:k]
            np.testing.assert_allclose(np.column_stack(columns),explicit,rtol=1e-9,atol=1e-11)
            if k==1 and cfg['n']==4 and cfg['d']==3:
                ref=common._as_numpy(apply_operator_chain(S,p['operator_cores'],basis[0],2))
                assert la.norm(col-ref)/la.norm(ref)<2e-6
"""
    s=head+init+extension+recur+candidate+'    except Exception as exc:'+rest
    s=s.replace('attempted_iterations=len(columns),',"""attempted_iterations=len(columns),construction='recurrence',
                 arnoldi_steps=len(orth.steps),stored_basis=len(basis),""")
    a=s.index('    """Unrestarted original')
    b=s.index('    out=Path(out)',a)
    fs[key]=s[:a]+'    """Unrestarted q=4 TT-sDGMRES, with fixed primary and auxiliary sketches."""\n'+s[b:]
    compile(fs[key],key,'exec')
    if small:
        job['config'].update(device='cpu',n=4,d=5,N=4**5,maxit=20)
        for f in fs:
            if f.endswith(('/sketches.py','/fused_sketch.py')):
                fs[f]=fs[f].replace('device.type != "cuda"', 'device.type != "cpu"')
    packed=json.dumps(job,separators=(',',':')).encode()
    sha256=sha(packed)
    launcher=src[:src.index('results=run(')]
    launcher=launcher.replace("['dgmres40','tt200','tt343']","['tt200','tt343']").replace("('dgmres40',None),","")
    launcher=launcher.replace("any(x in info for x in ('A100','L4','T4'))","info.split(',')[0].strip()=='NVIDIA L4'")
    launcher=launcher.replace("        assert r['case']=='overflow'", """        assert r['stats']['construction']=='recurrence' and r['stats']['A_fused_layers']==0
        if r['status']=='iteration_limit':
            assert r['steps']==r['maxit'] and r['stats']['stored_basis']==r['steps']+2
        assert r['case']=='overflow'""")
    launcher=launcher.replace('                        if small:continue',"""                        r['source_sha256']=sha
                        if not small:
                            Path('overflow_recurrence_'+label+'.json').write_text(json.dumps(r),encoding='utf8')
                        continue""")
    assert "('dgmres40',None)" not in launcher and "=='NVIDIA L4'" in launcher
    return launcher,base64.b64encode(zlib.compress(packed,9)).decode(),sha256


def build():
    launcher,encoded,digest=make(False)
    code=launcher+'\nsource_digest='+repr(digest)+'\npayload=(\n'+'\n'.join(repr(encoded[i:i+120]) for i in range(0,len(encoded),120))+"""
)
results=run(payload,source_digest)
"""
    export="""import base64,json,zlib,hashlib
from pathlib import Path
rows=[json.loads(Path('overflow_recurrence_'+k+'.json').read_text()) for k in ('tt200','tt343')]
raw=json.dumps(rows,separators=(',',':'),allow_nan=False).encode()
print('QUEUE_RECURRENT',hashlib.sha256(raw).hexdigest(),base64.b64encode(zlib.compress(raw,9)).decode())
"""
    download="""from google.colab import files
Path('overflow_recurrence_L4.json').write_bytes(raw)
files.download('overflow_recurrence_L4.json')
"""
    cells=[dict(cell_type='markdown',metadata={'id':'ovnote'},source=[
        '### 7⁷ 溢出排队模型 · TT-sDGMRES 递推构造\n',
        '仅在 NVIDIA L4 运行首个代码单元，两次运行分别采用秩上限 200 和 343。第二个单元打包实测数据，第三个单元下载。'])]
    for i,part in enumerate((code,export,download)):
        compile(part,'<notebook>','exec')
        cells.append(dict(cell_type='code',execution_count=None,metadata={'id':'ovrec'+str(i)},outputs=[],source=part.splitlines(keepends=True)))
    nb=dict(nbformat=4,nbformat_minor=0,metadata=dict(accelerator='GPU',colab=dict(name=NAME,gpuType='L4',provenance=[]),
                 kernelspec=dict(name='python3',display_name='Python 3')),cells=cells)
    OUT.mkdir(exist_ok=True)
    (OUT/NAME).write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
    print(OUT/NAME,digest)


def read(path):
    text=path.read_text(encoding='utf-8-sig')
    if path.suffix=='.ipynb':
        text='\n'.join(''.join(o.get('text',[])) for c in json.loads(text)['cells'] for o in c.get('outputs',[]))
    if text.lstrip().startswith('['):
        rows=json.loads(text)
    else:
        h,data=re.findall(r'QUEUE_RECURRENT\s+([a-f0-9]{64})\s+([A-Za-z0-9+/=]+)',text)[-1]
        raw=zlib.decompress(base64.b64decode(data))
        assert sha(raw)==h
        rows=json.loads(raw)
    launcher,_,digest=make(False)
    scope={}
    exec(launcher,scope)
    scope['validate'](rows,False)
    old={r['strategy']:r for r in json.loads((DIRECT/'records.json').read_text(encoding='utf8'))}
    for row in rows:
        base=old[row['strategy']]
        assert row['source_sha256']==digest and row['env']['gpu']=='NVIDIA L4'
        assert row['config']==base['config'] and row['problem']==base['problem']
        assert row['env']['dtype']==base['env']['dtype'] and row['env']['threads']==base['env']['threads']
        print(row['strategy'],row['steps'],row['online'],row['dense_check'],row['env'])
        print('same selected directions through direct run:',row['stats']['selected_indices'][:len(base['stats']['selected_indices'])]==base['stats']['selected_indices'])
    (OUT/'records.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--build',action='store_true')
    ap.add_argument('--read',type=Path)
    args=ap.parse_args()
    if args.check:
        launcher,encoded,digest=make(True)
        scope={}
        exec(launcher,scope)
        scope['run'](encoded,digest)
    if args.build:build()
    if args.read:read(args.read)
