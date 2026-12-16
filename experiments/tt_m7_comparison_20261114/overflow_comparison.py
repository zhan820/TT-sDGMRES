"""Reproduce Fig. 5.3 for seven queues of capacity six.
python -B overflow_comparison.py --check --prepare
Run the single cell of Overflow_Comparison.ipynb on one Colab GPU.
python -B overflow_comparison.py --export <executed-notebook>
python -B plot_overflow_comparison.py --small
"""
from pathlib import Path
import argparse,base64,csv,inspect,json,re,sys,zlib
_args=sys.argv[:]
import chain_cap_comparison as cap
from chain_cap_comparison import packed,digest,change
sys.argv[:]=_args

OUT=cap.OUT.parent/'overflow_comparison'
NB=OUT/'Overflow_Comparison.ipynb'
CELL='overflow-comparison'
HEADER="""# 图 5.3 · 七队列溢出模型
连接一张 GPU，执行下方单元。每队容量 6，含空队共 7 个状态。总规模 7⁷ = 823543。顾客遇到满队列依次向后转移。外部到达率从 1.2 到 0.7 等距递减，服务率均为 1。右端为末队列已满的指示函数。

- 每组在同一张 GPU 上运行一次，先预热并独立核对算子。双精度、零初值、上限 300 个修正方向或净求解时间 1000 秒。
- DGMRES(40) 全正交化，每 40 个修正方向重启。两个 TT-sDGMRES 均不重启，固定主、辅助 TTStack 草图，各 480 行、块秩 8，按辅助最小二乘系数从全部历史基中选取至多 4 个方向。算法种子 20261114。
- 历史秩预测随机截断，构基与解重构容差均为 10⁻⁶。两组 TT 秩上限分别为 200 和 343。若达到秩上限时仍未通过截断检验，记录后继续计算。
- 每 10 个修正方向和终止时记录真实相对变换残差 ‖A(b−Ax)‖₂/‖Ab‖₂。停止容差 10⁻⁸，TT 方法同时检查相对草图残差。净计时含在线求解检查，另计预热、额外残差观测和独立复核。
"""

def worker(case,strategy,gpu):
    cfg=json.loads((root/'config.json').read_text())
    device=cfg['device']
    small=device=='cpu'
    ordinary=strategy=='dgmres40'
    if small:
        assert cfg['n']<=4 and cfg['maxit']<=20
    else:
        assert gpu==torch.cuda.get_device_name() and (cfg['n'],cfg['d'],cfg['N'])==(7,7,7**7)
        assert ordinary or cfg['rank_cap'] in (200,343)
    cfg.update(round_eps=1.e-6,solution_eps=1.e-6)
    if ordinary:
        cfg['restart']=40
    warm=build(case,4,3,device)
    precheck(warm)
    base=dict(cfg,n=4,d=3,N=64,maxit=5)
    check=baseline(warm,base,'dgmres',smoke=True) if ordinary else tensor(warm,base)
    assert abs(check['dense_check']-check['residual'])<5e-10
    if not ordinary:
        (root/'tt_history').rename(root/'warm_history')
    del check,warm
    gc.collect()
    if not small:
        torch.cuda.empty_cache()
    p=build(case,cfg['n'],cfg['d'],device)
    audit=precheck(p)
    assert max(audit.values())<2.e-11
    assert p['metadata']['params']['capacity']==cfg['n']-1
    gc.collect()
    if not small:
        torch.cuda.empty_cache()
    print('QUEUE_READY',strategy,p['metadata']['N'],max(audit.values()),flush=True)
    r=baseline(p,cfg,'dgmres',smoke=small) if ordinary else tensor(p,cfg)
    r.update(case=case,strategy=strategy,problem=p['metadata'],config=cfg,precheck=audit,
             round_eps=None if ordinary else cfg['round_eps'],rank_cap=None if ordinary else cfg['rank_cap'],
             maxit=cfg['maxit'],seconds_limit=cfg['seconds'],
             env=dict(gpu=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,
                      dtype=str(p['b'].dtype),threads=torch.get_num_threads()))
    raw=json.dumps(r,allow_nan=False,separators=(',',':')).encode()
    print('Q53_RECORD',strategy,hashlib.sha256(raw).hexdigest(),base64.b64encode(zlib.compress(raw,9)).decode(),flush=True)

def payload(small=False):
    pkg=cap.payload(small)
    f=pkg['files']
    base=cap.old.full_payload('cpu' if small else 'cuda')['files']
    for k in ('baseline_pkg/solver.py','compare_baselines.py','fast_dgmres.py'):
        f[k]=base[k]
    change(f,'compare_baselines.py','dims != (12,)*7','dims != (7,)*7')
    change(f,'compare_baselines.py',"('H100','L4')","('A100','L4','T4')")
    change(f,'compare_baselines.py','12^7 chain problem on A100','7^7 chain problem on a supported GPU')
    key='chain_runner.py'
    f[key]=f[key].split('def worker(case,strategy,gpu):')[0]+inspect.getsource(worker)+"\nif __name__=='__main__':\n    torch.inference_mode()(worker)(*sys.argv[1:])\n"
    cfg=pkg['config']
    if small:
        cfg.update(n=4,d=5,N=4**5,maxit=20)
    else:
        cfg.update(n=7,d=7,N=7**7)
    for name,src in f.items():
        compile(src,name,'exec')
    return dict(files=f,config=cfg)

def validate(rs,small):
    import math
    assert [r['strategy'] for r in rs]==['dgmres40','tt200','tt343']
    assert all(r['env']==rs[0]['env'] and r['problem']==rs[0]['problem'] for r in rs)
    for r in rs:
        assert r['case']=='overflow' and r['problem']['index']==1
        assert r['problem']['shape']==([4]*5 if small else [7]*7)
        assert r['status'] in ('iteration_limit','converged','time_limit')
        assert abs(r['dense_check']-r['residual'])<5.e-10 and math.isfinite(r['dense_check'])
        assert r['trace'][0]['residual']==1. and r['trace'][0]['step']==0
        tt=r['method']=='tt_sdgmres'
        if tt:
            assert r['seed']==20261114 and r['config']['restart'] is None
            assert r['round_eps']==r['config']['solution_eps']==1.e-6
            assert all(len(cols)<=4 for cols in r['stats']['selected_indices'])
            assert max(t.get('rank',0) for t in r['trace'])<=r['rank_cap']
        else:
            assert r['settings']['m']==40 and r['method']=='dgmres'
        if not small:
            assert r['maxit']==300 and r['seconds_limit']==1000. and r['config']['tol']==1.e-8
            if tt:
                assert r['rank_cap']==int(r['strategy'][2:]) and r['config']['rows']==480
        steps=[t['step'] if tt else t['step']-t['cycle'] for t in r['trace']]
        assert steps[-1]==(r['steps'] if tt else r['correction_directions'])
        assert all(a<b for a,b in zip(steps,steps[1:]))
        assert all(a['seconds']<b['seconds'] for a,b in zip(r['trace'],r['trace'][1:]))
        assert all(math.isfinite(t['residual']) and t['residual']>=0 for t in r['trace'])
        if r['status']=='converged': assert r['dense_check']<=1.e-8
    print('Q53_VERIFIED',rs[0]['env']['gpu'],len(rs),flush=True)

def run(blob,sha):
    import base64,hashlib,json,os,subprocess,sys,tempfile,zlib
    from pathlib import Path
    raw=zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(raw).hexdigest()==sha
    job=json.loads(raw)
    c=job['config']
    small=c['device']=='cpu'
    def device():
        if small: return 'CPU'
        info=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).strip()
        assert '\n' not in info and any(x in info for x in ('A100','L4','T4')),info
        print('Q53_GPU',info,flush=True)
        return info.split(',')[0].strip()
    gpu=device()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MKL_THREADING_LAYER='SEQUENTIAL',
            PYTHONIOENCODING='utf-8',PYTORCH_ALLOC_CONF='expandable_segments:True')
    if small:env['CUDA_VISIBLE_DEVICES']=''
    results=[]
    for strategy,limit in [('dgmres40',None),('tt200',8 if small else 200),('tt343',16 if small else 343)]:
        assert device()==gpu
        cfg=dict(c,rank_cap=limit)
        print('Q53_START',strategy,c['N'],flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for k,text in job['files'].items():
                path=folder/k
                assert folder.resolve() in path.resolve().parents
                path.parent.mkdir(exist_ok=True,parents=True)
                path.write_text(text,encoding='utf8')
            (folder/'config.json').write_text(json.dumps(cfg),encoding='utf8')
            cmd=[sys.executable,'-u','-B','chain_runner.py','overflow',strategy,gpu]
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=tmp,env=env,text=True,encoding='utf8',errors='replace') as proc:
                r=None
                for line in proc.stdout:
                    if line.startswith('CAPPED_RECORD '):continue
                    if line.startswith('Q53_RECORD '):
                        _,label,h,b=line.split()
                        record=zlib.decompress(base64.b64decode(b))
                        assert hashlib.sha256(record).hexdigest()==h and label==strategy
                        r=json.loads(record)
                        if small:continue
                    if line.startswith('TT_CHECK') and int(line.split()[1])%50:continue
                    print(line,end='',flush=True)
                assert proc.wait()==0 and r is not None
            results.append(r)
            print('Q53_DONE',strategy,r['status'],r.get('correction_directions',r['steps']),
                  'sec=%.6f'%r['online'],'rho=%.6e'%r['dense_check'],'MiB=%.3f'%(r['peak_basis_bytes']/2**20),flush=True)
    validate(results,small)
    return results

def source(small=False):
    blob=packed(payload(small))
    h=digest(zlib.decompress(base64.b64decode(blob)))
    src=inspect.getsource(validate)+'\n'+inspect.getsource(run)+'\nresults=run('+repr(blob)+','+repr(h)+')\n'
    compile(src,CELL,'exec')
    return src

def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    if NB.exists() and json.loads(NB.read_bytes())['cells'][-1]['outputs']:
        raise RuntimeError('The notebook already has measurements')
    nb=dict(nbformat=4,nbformat_minor=0,metadata=dict(accelerator='GPU',colab=dict(gpuType='A100',provenance=[]),
            kernelspec=dict(name='python3',display_name='Python 3')),cells=[
            dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=HEADER.splitlines(True)),
            dict(cell_type='code',metadata=dict(id=CELL),source=source().splitlines(True),outputs=[],execution_count=None)])
    NB.write_bytes(json.dumps(nb,ensure_ascii=False,indent=1).encode())
    print(NB)

def read_runs(raw):
    import hashlib
    cell=json.loads(raw)['cells'][-1]
    assert cell['metadata']['id']==CELL and ''.join(cell['source']).strip()==source().strip()
    logs=''.join(''.join(o.get('text',[])) for o in cell['outputs'])
    rs=[]
    for name,h,b in re.findall(r'Q53_RECORD (\w+) ([0-9a-f]{64}) ([A-Za-z0-9+/=]+)',logs):
        data=zlib.decompress(base64.b64decode(b,validate=True))
        assert hashlib.sha256(data).hexdigest()==h
        r=json.loads(data)
        assert r['strategy']==name
        rs.append(r)
    assert 'Q53_VERIFIED' in logs and len(rs)==3
    validate(rs,False)
    return rs

def export(path):
    raw=Path(path).read_bytes()
    rs=read_runs(raw)
    curves=[]
    table=[]
    for r in rs:
        pts=[]
        for t in r['trace']:
            k=t['step']
            if r['method']=='dgmres':
                k-=t['cycle']
                assert k==max(t['cycle']-1,0)*r['settings']['m']+t['correction_dim']
            pts.append(dict(method=r['strategy'],step=k,seconds=t['seconds'] if k else 0.,
                            residual=t['residual'],basis_max_rank=t.get('rank'),
                            solution_rank=t.get('solution_rank'),kind=t.get('kind')))
        assert abs(pts[-1]['residual']-r['dense_check'])<5e-10
        assert pts[-1]['seconds']<=r['online']+1e-7
        curves.extend(pts)
        best=min(pts,key=lambda p:p['residual'])
        p40=next((p for p in pts if p['step']==40),{})
        row=dict(method=r['strategy'],gpu=r['env']['gpu'],status=r['status'],
                 seconds_40=p40.get('seconds'),residual_40=p40.get('residual'),
                 rank_40=p40.get('basis_max_rank'))
        for d in (2,3,4,5,6,7,8):
            hit=next((p for p in pts if p['residual']<=10.**(-d)),{})
            row['k_1e-'+str(d)]=hit.get('step')
            row['seconds_1e-'+str(d)]=hit.get('seconds')
        row.update(best_k=best['step'],best_residual=best['residual'],
                   last_k=pts[-1]['step'],last_seconds=pts[-1]['seconds'],online_seconds=r['online'],
                   last_residual=r['dense_check'],peak_basis_MiB=r['peak_basis_bytes']/2**20,
                   peak_rank=r.get('peak_rank'),forced_basis_rounds=r.get('stats',{}).get('local_round_stats',{}).get('forced_calls'))
        table.append(row)
    if NB.exists() and NB.read_bytes()!=raw and json.loads(NB.read_bytes())['cells'][-1]['outputs']:
        raise RuntimeError('Working notebook already has measurements. Re-export from that file.')
    if not NB.exists() or NB.read_bytes()!=raw:
        NB.write_bytes(raw)
    (OUT/'records.json').write_text(json.dumps(rs,ensure_ascii=False,indent=2),encoding='utf-8')
    for fn,rows in [('trace.csv',curves),('summary.csv',table)]:
        with (OUT/fn).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (OUT/'README.md').write_text(HEADER+'\n实测设备为 '+rs[0]['env']['gpu']+'。图和表均由已执行笔记本中的三份记录生成。每份记录经过 SHA-256 校验。横轴按修正方向计数，在初值处统一从零计时，后续时间保持实测值。每个检查点的时间及残差见 trace.csv，各阈值下首次观测到的步数与时间见 summary.csv，空值表示未观测到或不适用。online_seconds 为全部净求解时间，last_seconds 为末次残差记录时刻。峰值基存储量包含设备与主机两端的基向量。\n\n在项目根目录复现图表\n\n'+'~~~\npython -B experiments/tt_m7_comparison_20261114/overflow_comparison.py --export output/experiments/tt_m7_comparison_20261114/overflow_comparison/Overflow_Comparison.ipynb\npython -B experiments/tt_m7_comparison_20261114/plot_overflow_comparison.py --small\n~~~\n\n旧 12⁷ 数据来自上一级目录的 chains_four 和 chains_cap_12pow7，旧 overflow.tex 只对应原 12⁷ 绘图，不用于当前稿件。\n',encoding='utf-8')
    return rs

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--export',type=Path)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if args.check:exec(source(True),{})
    if args.prepare:prepare()
    if args.export:export(args.export)
