"""One overflow TT-sDGMRES experiment. python -B overflow_kr.py --check --prepare
Run the only code cell in Overflow_KR.ipynb on Colab. Download the completed
notebook and call python -B overflow_kr.py --export <downloaded notebook>.
"""
from pathlib import Path
import argparse, base64, csv, hashlib, inspect, json, math, zlib
import sys
_args = sys.argv[:]
import chain_cap_comparison as cap
from chain_cap_comparison import change
from check_overflow_reconstruction import single_check, BLOCKS
sys.argv[:] = _args

OUT=cap.OUT.parent/'overflow_kr_12pow7'
NB=OUT/'Overflow_KR.ipynb'
OP='2d6a0255cddcf327017383591ff484bac3bacdf420052744a284c559f87b3ead'
RHS='18533c5ceb11c371ce74c89487ebc67c9641cfc81940be5f87924b4a24a5ad0f'
HEADER="""## 溢出排队模型 $12^7$ · TT-sDGMRES（按行高斯 KR 草图）
只运行下方单元。先核对 GPU 和小规模 KR 映射，再运行唯一一组正式实验。

* 零初值、双精度、不重启。主草图固定为 480 行，算法种子 20261114。每步只对最近一个基向量作 Frobenius 正交化，保留全部历史列求解草图最小二乘问题。
* 历史秩预测 KRP 截断，构基和解重构的截断容差均为 $10^{-6}$，秩上限分别为 200 和 384。达到上限后继续计算并记录未通过检验的次数。
* 每 10 步、草图残差达标或终止时重构。草图残差和真实相对变换残差均不超过 $10^{-8}$ 时停止。最多 300 步或 1000 秒净时间。
* 净计时计入建基、草图、最小二乘、截断、解重构和必要的真实残差检验。按中间模切片计算残差范数，同一结果用于记录和停机判断。预热、额外诊断和终值独立复核单列。
"""

def check_mapping(p,seed):
    from engine import make_bounded_sketch,apply_operator_chain
    import math
    device=p['b'].device
    S=make_bounded_sketch('ttstack_r1',p['shape'],480,seed+31)
    ref=make_bounded_sketch('kr',p['shape'],480,seed+31)
    assert S.blocks==480 and S.scale==ref.scale
    assert all(torch.equal(t[:,0,:,0],u) for t,u in zip(S.cores,ref.factors))
    dense=torch.einsum('si,sj,sk->sijk',*ref.factors).reshape(480,-1).to(device)/math.sqrt(480)
    S.cores=tuple(t.to(device) for t in S.cores)
    b=p['b']
    op=p['A_operator']
    v=tt.to_dense(b.cores)
    err=[]
    for u,x in ((S.apply(b),v),(apply_operator_chain(S,p['operator_cores'],b,2),op@(op@v))):
        target=dense@x
        err.append(float(torch.linalg.vector_norm(u-target)/torch.linalg.vector_norm(target)))
    assert max(err)<1.e-11,err
    print("KR_CHECK",err,flush=True)
    return err

def build(small):
    obj=cap.payload(small)
    f=obj['files']
    f.update(obj['recent'])
    eng,=obj['recent']
    change(f,eng,"S=make_bounded_sketch('otts_r8'","S=make_bounded_sketch('ttstack_r1'")
    change(f,eng,"    final=rounder(seed+1000003,cfg['rank_cap'])",
           "    final=rounder(seed+1000003,cfg['solution_cap'])")
    change(f,eng,"def solve(p,cfg,arm,repeat,out):",BLOCKS+"\ndef solve(p,cfg,arm,repeat,out):")
    single_check(f,eng)
    change(f,eng,"        orth=RecentTTOrthogonalizer()",
           """        assert S.blocks==480 and S.block_rank==1 and abs(S.scale-1/math.sqrt(480))<1.e-15
        orth=RecentTTOrthogonalizer()""")
    change(f,eng,"Unrestarted original q=4 basis", "Unrestarted rowwise KR, last-vector orthogonalization")
    w='chain_runner.py'
    change(f,w,"def worker(case,strategy,gpu):",inspect.getsource(check_mapping)+"\ndef worker(case,strategy,gpu):")
    change(f,w,"    precheck(warm)","    precheck(warm)\n    errors=check_mapping(warm,cfg['seeds'][0])")
    change(f,w,"    audit=precheck(p)",f"""    if not small:
        assert p['metadata']['operator_hash']=={OP!r} and p['metadata']['rhs_hash']=={RHS!r}
    audit=precheck(p)
    audit['explicit_KR']=errors
    print("START",case,strategy,cfg['N'],cfg['rows'],cfg['rank_cap'],cfg['solution_cap'],flush=True)""")
    change(f,w,"    r.update(case=case,strategy=strategy,","    r.update(sketch='gaussian_rowwise_kr',window=1,case=case,strategy=strategy,")
    change(f,w,"print('CAPPED_RECORD'", "print('OVERFLOW_RECORD'")
    cfg=dict(obj['config'],solution_cap=16 if small else 384)
    for k,s in f.items(): compile(s,k,'exec')
    return dict(files=f,config=cfg)

def run_kr(blob,sha):
    import base64,subprocess,sys,tempfile,zlib,hashlib,os,json,math
    from pathlib import Path
    raw=zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(raw).hexdigest()==sha
    pkg=json.loads(raw)
    c=pkg['config']
    small=c['device']=='cpu'
    gpu='CPU check'
    if not small:
        info=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).strip()
        print('DEVICE',info,flush=True)
        gpu=info.split(',')[0].strip()
        assert '\n' not in info and any(model in gpu for model in ('A100','L4','T4')),gpu
        assert (c['n'],c['d'],c['rank_cap'],c['solution_cap'],c['maxit'])==(12,7,200,384,300)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_THREADING_LAYER='SEQUENTIAL',PYTHONUTF8='1',PYTORCH_ALLOC_CONF='expandable_segments:True')
    if small: env['CUDA_VISIBLE_DEVICES']=''
    record=None
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for name,src in pkg['files'].items():
            path=folder/name
            assert folder.resolve() in path.resolve().parents
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text(src,encoding='utf8')
        (folder/'config.json').write_text(json.dumps(c),encoding='utf8')
        cmd=[sys.executable,'-B','-u','chain_runner.py','overflow','kr_recent1',gpu]
        with subprocess.Popen(cmd,cwd=tmp,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8') as proc:
            for line in proc.stdout:
                if not line.startswith('OVERFLOW_RECORD '):
                    print(line,end='',flush=True)
                    continue
                _,name,strategy,digest,packed=line.split()
                buf=zlib.decompress(base64.b64decode(packed))
                assert hashlib.sha256(buf).hexdigest()==digest and record is None
                record=json.loads(buf)
                if not small: print(line,end='',flush=True)
            assert proc.wait()==0 and record
    r=record
    assert r['case']=='overflow' and r['strategy']=='kr_recent1' and r['method']=='tt_sdgmres'
    assert all(v==[i] for i,v in enumerate(r['stats']['selected_indices']))
    assert abs(r['residual']-r['dense_check'])<5.e-10
    assert r['env']['gpu']==gpu and all(math.isfinite(t['residual']) for t in r['trace'])
    assert max(t.get('rank',0) for t in r['trace'])<=c['rank_cap']
    assert max(t.get('solution_rank',0) for t in r['trace'])<=c['solution_cap']
    assert r['status'] in ('iteration_limit','time_limit','converged'),r['status']
    best=min(r['trace'],key=lambda t:t['residual'])
    print('KR_DONE',gpu,r['status'],r['steps'],'seconds',r['online'],'residual',r['residual'],
          'dense',r['dense_check'],'best',best['step'],best['residual'],'basisMiB',r['peak_basis_bytes']/2**20,
          'peakMiB',r['peak_allocated_bytes']/2**20,'forced',r['stats']['local_round_stats']['forced_calls'],
          r['stats']['final_round_stats']['forced_calls'],flush=True)

def code(small):
    raw=json.dumps(build(small),ensure_ascii=False,separators=(',',':')).encode()
    packed=base64.b64encode(zlib.compress(raw,9)).decode()
    return inspect.getsource(run_kr)+"\nrun_kr("+repr(packed)+","+repr(hashlib.sha256(raw).hexdigest())+")\n"

def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    src=code(False)
    compile(src,'gpu','exec')
    cells=[dict(cell_type='markdown',metadata={'id':'kr-header'},source=HEADER.splitlines(True)),
           dict(cell_type='code',metadata={'id':'kr-overflow'},source=src.splitlines(True),outputs=[],execution_count=None)]
    doc=dict(nbformat=4,nbformat_minor=0,metadata=dict(accelerator='GPU',
        colab=dict(gpuType='A100',provenance=[]),kernelspec=dict(name='python3',display_name='Python 3')),cells=cells)
    if NB.exists():
        assert not json.loads(NB.read_text(encoding='utf8'))['cells'][1]['outputs']
    NB.write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding='utf8')
    print(NB)

def export(path):
    doc=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    cell,=[x for x in doc['cells'] if x['cell_type']=='code']
    assert ''.join(cell['source']).strip()==code(False).strip()
    txt=''.join(''.join(x.get('text',[])) for x in cell['outputs'])
    assert 'KR_DONE' in txt
    line,=[s for s in txt.splitlines() if s.startswith('OVERFLOW_RECORD ')]
    _,name,st,h,b=line.split()
    raw=zlib.decompress(base64.b64decode(b))
    assert hashlib.sha256(raw).hexdigest()==h
    r=json.loads(raw)
    c=r['config']
    assert name==r['case']=='overflow' and st==r['strategy']=='kr_recent1'
    assert r['problem']['operator_hash']==OP and r['problem']['rhs_hash']==RHS
    assert (c['n'],c['d'],c['rank_cap'],c['solution_cap'],c['rows'],c['maxit'])==(12,7,200,384,480,300)
    assert r['env']['gpu'] in txt and abs(r['residual']-r['dense_check'])<5e-10
    rows=r['trace']
    assert all(t['seconds']>s['seconds'] and t['step']>s['step'] for s,t in zip(rows,rows[1:]))
    assert rows[-1]['residual']==r['residual']
    for t in (rows[-1],min(rows,key=lambda t:t['residual']),next((x for x in rows if x['residual']<=.01),{})):print(t)
    (OUT/'record.json').write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf8')
    with (OUT/'trace.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[-1]))
        w.writeheader()
        w.writerows(rows)
    NB.write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding='utf8')
    print(txt[txt.rindex('KR_DONE'):][:400])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--export',type=Path)
    args=parser.parse_args()
    if args.check: exec(code(True),{})
    if args.prepare: prepare()
    if args.export: export(args.export)
