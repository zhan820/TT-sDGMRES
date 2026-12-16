"""Non-restarted TT-sDGMRES on the two 12^7 Markov models. Appends to the existing notebook."""
import sys, json, tempfile, subprocess, csv, zlib, base64, math
from pathlib import Path
if '--l4' not in sys.argv:
    # Selection of the previous, archived solver sources only.
    sys.argv.append('--l4')
import compare_chains as old
from compare_chains import NB, digest, packed, emit, CASES
CELL='chain-limits-tt300'
OUT=old.OUT.parent/'chain_limits'
TESTS={'base':(1.e-8,256),'loose':(1.e-6,256),'high':(1.e-8,512),'both':(1.e-6,512)}
TITLE=r"""## 不重启 TT-sDGMRES 的截断容差与秩上限

只运行下一单元。优先 A100，无法分配时依次申请 L4、T4。先核对实际分配的卡型，在同一张卡上重测原参数和三种调整，问题、初值、随机种子沿用前一节。每个模型有 $12^7$ 个状态。保留全部历史基，每步根据辅助草图最小二乘系数选取最多 4 个方向。两份固定 TTStack 映射各 480 行，块秩 8。

|试验|基向量相对截断容差|TT 秩上限|
|---|---:|---:|
|base|$10^{-8}$|256|
|loose|$10^{-6}$|256|
|high|$10^{-8}$|512|
|both|$10^{-6}$|512|

解重构容差固定为 $10^{-8}$。草图残差与真实相对变换残差 $\|A(b-Ax_k)\|_2/\|Ab\|_2$ 均不超过 $10^{-8}$ 才判定收敛。单组最多 300 步或 1000 秒净求解时间，先到即停，在运算边界检查时间。取消原来 512 MiB 的基存储上限。若随机截断在秩上限下未通过检验，记录最后可重构的解和失败位置。计时包括草图、选基、截断、重构和停止检查，另记额外诊断时间，最后用全向量复核残差。
"""

def payload(device='cuda'):
    p=old.payload(device)
    p['methods']=list(TESTS)
    p['settings']=TESTS
    p['config'].update(maxit=300,seconds=1000.,basis_bytes=None,solution_eps=1.e-8,restart=None)
    files=p['files']
    engine=next(k for k in files if k.endswith('/engine.py'))
    def mod(name,src,dst,count=1):
        assert files[name].count(src)==count,(src,files[name].count(src))
        files[name]=files[name].replace(src,dst)
    mod(engine,"final.sum_round(xs,weights,cfg['round_eps'])","final.sum_round(xs,weights,cfg['solution_eps'])")
    mod(engine,"final.sum_round(used,weights,cfg['round_eps'])","final.sum_round(used,weights,cfg['solution_eps'])")
    mod(engine,"if sum(v.storage*8 for v in basis)+vi.storage*8>cfg['basis_bytes']:",
        "if cfg['basis_bytes'] is not None and sum(v.storage*8 for v in basis)+vi.storage*8>cfg['basis_bytes']:")
    mod(engine,"        if k and k%20==0: print('TT_CHECK',k,row['true_transformed_residual'],row['max_tt_rank'],round(elapsed(),3),flush=True)",
        """        row['basis_rank']=max((max(v.ranks) for v in basis),default=0)
        row['basis_bytes']=sum(v.storage*8 for v in basis)
        row['solution_rank']=max(xx.ranks)
        if k and (k%20==0 or event=='terminal_candidate' or k==10):
            print('TT_CHECK',k,'rel',format(row['true_transformed_residual'],'.5g'),'sk',format(sketch_residual,'.4g'),'rank',row['basis_rank'],'sec',round(elapsed(),3),'MiB',round(row['basis_bytes']/2**20,1),flush=True)""")
    mod(engine,"            phase='image_sketch'","""            if j and elapsed()>=cfg['seconds']:
                status='time_limit'; break
            phase='image_sketch'""")
    mod(engine,"            phase='basis_generation'","""            if elapsed()>=cfg['seconds']:
                status='time_limit'; break
            phase='basis_generation'""")
    mod(engine,"    if columns and (not hist or hist[-1]['iteration']<len(columns)):",
        """    if status!='time_limit' and columns and (not hist or hist[-1]['iteration']<len(columns)) and (not failure or 'rank cap' in failure['error'] and failure['phase']=='basis_generation'):""")
    mod(engine,"            add_record(len(columns),'terminal_candidate',x,sk)",
        """            peak_rank=max(peak_rank,max(x.ranks))
            add_record(len(columns),'terminal_candidate',x,sk)""")
    mod(engine,"            basis.append(vi)","""            basis.append(vi)
            del av
            if k%10==0: del f""")
    # Save the full history of scalar diagnostics; retain only the current tensor in memory.
    mod(engine,"        saved.append((k,event,[g.detach().cpu().numpy().copy() for g in xx.cores]))","        saved[:]=[(k,event,[g.detach().cpu().numpy().copy() for g in xx.cores])]")
    mod(engine,"    np.savez_compressed(out/'candidate_tt_cores.npz',**{\n        f'k{k}_{event}_core{mu}':g for k,event,cores in saved for mu,g in enumerate(cores)})","")
    name='chain_runner.py'
    mod(name,"        if 'rank cap' in fail['error']:\n            status='rank_cap'",
        """        if 'rank cap' in fail['error']:
            status='rank_cap'
        elif 'out of memory' in fail['error'].lower():
            status='gpu_memory_limit'
            torch.cuda.empty_cache()""")
    mod(name,"kind=e['event'],rank=e['max_tt_rank']","kind=e['event'],rank=e['basis_rank'],solution_rank=e['solution_rank'],basis_bytes=e['basis_bytes']")
    mod(name,"    if status=='converged' or status=='iteration_limit':","    if status in ('converged','iteration_limit'):")
    mod(name,"    return dict(method='tt_sdgmres',status=status,steps=trace[-1]['step'],online=s['online_seconds'],",
        """    if fail: print('TT_LIMIT',fail['phase'],fail['error'][:240],flush=True)
    return dict(method='tt_sdgmres',status=status,steps=trace[-1]['step'],online=s['online_seconds'],""")
    files[name]=files[name][:files[name].index('@torch.inference_mode()')]+WORKER
    for k,src in files.items(): compile(src,k,'exec')
    return p

WORKER=r"""
@torch.inference_mode()
def main(case,small):
    cfg=json.loads((root/'config.json').read_text())
    tests=json.loads((root/'settings.json').read_text())
    device='cpu' if small else 'cuda'
    gpu='cpu' if small else torch.cuda.get_device_name()
    if not small:
        assert any(t in gpu for t in ('A100','L4','T4')) and gpu==sys.argv[3]
    print('LIMIT_DEVICE',case,gpu,flush=True)
    warm=build(case,4,3,device)
    print('WARM_MAP',precheck(warm),flush=True)
    w=tensor(warm,dict(cfg,n=4,d=3,N=64,maxit=100,seconds=1000.))
    assert w['status']=='converged' and w['dense_check']<=cfg['tol']
    print('WARM_READY',case,w['status'],w['dense_check'],flush=True)
    (root/'tt_history').rename(root/'warm_history')
    del warm,w
    p=build(case,4 if small else 12,3 if small else 7,device)
    audit=precheck(p)
    print('TEST_MAP',case,audit,flush=True)
    for method,(eps,cap) in tests.items():
        gc.collect()
        if not small: torch.cuda.empty_cache()
        opts=dict(cfg,round_eps=eps,rank_cap=cap)
        if small: opts.update(n=4,d=3,N=64,maxit=14)
        print('LIMIT_START',case,method,eps,cap,opts['maxit'],opts['seconds'],flush=True)
        try:
            r=tensor(p,opts)
            r.update(case=case,method=method,problem=p['metadata'],precheck=audit,round_eps=eps,rank_cap=cap,
                     config={k:opts[k] for k in ('maxit','seconds','solution_eps','tol','rows','basis_bytes','restart')},
                     env=dict(gpu=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,
                              dtype=str(p['b'].dtype),threads=torch.get_num_threads()))
            raw=json.dumps(r,separators=(',',':'),allow_nan=False).encode()
            if small:
                assert r['steps']==14 and r['status']=='iteration_limit'
            else:
                print('LIMIT_RECORD',case,method,hashlib.sha256(raw).hexdigest(),
                      base64.b64encode(zlib.compress(raw,9)).decode(),flush=True)
            print('LIMIT_END',case,method,r['status'],r['steps'],r['online'],r['residual'],r['peak_rank'],flush=True)
            del r
        except Exception:
            import traceback
            traceback.print_exc()
            print('LIMIT_ERROR',case,method,flush=True)
            if small: raise
        finally:
            if (root/'tt_history').exists(): (root/'tt_history').rename(root/method)
if __name__=='__main__':
    main(sys.argv[1],sys.argv[2]=='--tiny')
"""

LAUNCH=r"""
def run_limits(blob,sha):
    import subprocess,sys,json,tempfile,zlib,hashlib,base64,os
    from pathlib import Path
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
    print('GPU:',gpu,flush=True)
    if not any(t in gpu for t in ('A100','L4','T4')): raise RuntimeError('Unexpected GPU: '+gpu)
    raw=zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(raw).hexdigest()==sha
    obj=json.loads(raw)
    failed=[]
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_THREADING_LAYER='SEQUENTIAL',
             PYTORCH_ALLOC_CONF='expandable_segments:True')
    for case in ('overflow','markov'):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for path,src in obj['files'].items():
                dest=folder/path
                assert folder in dest.resolve().parents
                dest.parent.mkdir(exist_ok=True,parents=True)
                dest.write_text(src,encoding='utf8')
            for key in ('config','audit','settings'):
                (folder/(key+'.json')).write_text(json.dumps(obj[key]),encoding='utf8')
            ok=[]
            with subprocess.Popen([sys.executable,'-B','-u','chain_runner.py',case,'--gpu',gpu],cwd=tmp,env=env,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
                for line in proc.stdout:
                    print(line,end='',flush=True)
                    if line.startswith('LIMIT_END '): ok.append(line.split()[2])
                proc.wait()
            failed.extend((case,m) for m in obj['methods'] if m not in ok)
    print('LIMITS_FINISHED',failed,flush=True)
"""

def code():
    raw=packed(payload())
    sha=digest(zlib.decompress(base64.b64decode(raw)))
    src=LAUNCH+'\nrun_limits('+repr(raw)+','+repr(sha)+')\n'
    compile(src,CELL,'exec')
    return src

def check():
    print('compiled',len(code()))
    obj=payload('cpu')
    for case in CASES:
        with tempfile.TemporaryDirectory() as tmp:
            emit(Path(tmp),obj)
            (Path(tmp)/'settings.json').write_text(json.dumps(TESTS),encoding='utf8')
            subprocess.run([sys.executable,'-B','-u','chain_runner.py',case,'--tiny'],cwd=tmp,check=True)

def append():
    data=NB.read_bytes()
    old.inspect(data)
    doc=json.loads(data)
    assert doc['cells'][-1]['metadata']['id']==old.CELL
    doc['cells'].extend([dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=TITLE.splitlines(True)),
                         dict(cell_type='code',metadata=dict(id=CELL),source=code().splitlines(True),
                              outputs=[],execution_count=None)])
    doc['metadata']['colab']['gpuType']='A100'
    raw=json.dumps(doc,ensure_ascii=False,indent=1).encode()
    assert json.loads(raw)['cells'][:-2]==json.loads(data)['cells']
    assert NB.read_bytes()==data
    tmp=NB.with_suffix('.ipynb.tmp')
    tmp.write_bytes(raw)
    tmp.replace(NB)
    print(len(doc['cells']),digest(raw))

if __name__=='__main__' and '--check' in sys.argv: check()
if __name__=='__main__' and '--append' in sys.argv: append()

def decode(cell):
    lines=''.join(''.join(o.get('text',[])) for o in cell['outputs']).splitlines()
    result=[]
    for line in lines:
        if not line.startswith('LIMIT_RECORD '):continue
        _,case,method,check,blob=line.split()
        raw=zlib.decompress(base64.b64decode(blob))
        assert digest(raw)==check
        r=json.loads(raw)
        assert (r['case'],r['method'])==(case,method)
        assert r['env']['dtype']=='torch.float64' and r['problem']['N']==12**7
        assert r['config']==dict(maxit=300,seconds=1000.,solution_eps=r['config']['solution_eps'],tol=1.e-8,rows=480,basis_bytes=None,restart=None)
        assert r['seed']==20261114 and max(r['precheck'].values())<2.e-12
        assert abs(r['residual']-r['dense_check'])<5.e-10
        assert abs(r['online']+r['extra']-r['wall'])<.01
        assert r['status']!='converged' or max(r['residual'],r['dense_check'],r['sketch_residual'])<=1.e-8
        stats=r['stats']
        assert r['steps']==stats['last_completed_iteration']<=stats['attempted_iterations']<=300
        assert not stats['m7_calls']
        hist=r['trace']
        assert hist[0]['step']==0 and hist[0]['residual']==1.
        assert all(t['seconds']>=0 and math.isfinite(t['residual']) and t['residual']>0 for t in hist)
        assert all(u['step']<v['step'] and u['seconds']<v['seconds'] for u,v in zip(hist,hist[1:]))
        assert hist[-1]['step']==r['steps'] and hist[-1]['residual']==r['residual']
        result.append(r)
    return result,lines

def inspect(data,partial=False):
    doc=json.loads(data)
    cell,=[c for c in doc['cells'] if c['metadata']['id']==CELL]
    assert ''.join(cell['source']).strip()==code().strip()
    rec,lines=decode(cell)
    if not partial:
        assert 'LIMITS_FINISHED []' in lines and len(rec)==2*len(TESTS)
        assert {(r['case'],r['method']) for r in rec}=={(c,m) for c in CASES for m in TESTS}
        assert len({r['env']['gpu'] for r in rec})==1
        prev=old.inspect(data)
        for r in rec:
            assert (r['round_eps'],r['rank_cap'])==TESTS[r['method']]
            assert r['config']['solution_eps']==1.e-8
            ref=next(v for v in prev if v['case']==r['case'] and v['method']=='tt_sdgmres')
            for field in ('operator_hash','rhs_hash'):assert r['problem'][field]==ref['problem'][field]
    return rec

def write_files(rec,folder,sha,cell):
    summary,trace,hits=[],[],[]
    for r in rec:
        key=dict(case=r['case'],method=r['method'])
        stats=r['stats']
        fail=stats.get('failure') or {}
        row=dict(**key,gpu=r['env']['gpu'],status=r['status'],directions=r['steps'],
            attempted=stats['attempted_iterations'],round_eps=r['round_eps'],rank_cap=r['rank_cap'],solution_eps=r['config']['solution_eps'],
            **{k:r[k] for k in ('online','extra','wall','verification_seconds','residual','dense_check','sketch_residual')},
            peak_basis_MiB=r['peak_basis_bytes']/2**20,gpu_peak_allocated_GiB=r['peak_allocated_bytes']/2**30,
            peak_rank=r['peak_rank'],basis_rank=r['trace'][-1].get('rank'),solution_rank=r['trace'][-1].get('solution_rank'),
            expansions=stats['local_round_stats']['basis_expansions'],failure_phase=fail.get('phase'),
            reason=fail.get('error'))
        summary.append(row)
        for t in r['trace']:
            trace.append(dict(**key,directions=t['step'],seconds=t['seconds'],residual=t['residual'],
                sketch_residual=t.get('sketch_residual'),kind=t['kind'],rank=t.get('rank'),
                solution_rank=t.get('solution_rank'),basis_MiB=t.get('basis_bytes',0)/2**20))
        for exponent in range(1,9):
            level=10.**-exponent
            t=next((z for z in r['trace'] if z['residual']<=level),{})
            hits.append(dict(**key,threshold=level,directions=t.get('step'),seconds=t.get('seconds'),residual=t.get('residual')))
        print(r['case'],r['method'],r['status'],r['steps'],round(r['online'],3),r['residual'],round(row['peak_basis_MiB'],2),row['basis_rank'],row['solution_rank'])
    folder.mkdir(exist_ok=True,parents=True)
    for name,rows in [('summary',summary),('trace',trace),('first_observed',hits)]:
        with (folder/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (folder/'manifest.json').write_text(json.dumps(dict(notebook_sha256=sha,cell=cell,runs=rec),indent=2,ensure_ascii=False),encoding='utf8')

def export(data):
    rec=inspect(data)
    write_files(rec,OUT,digest(data),CELL)

if __name__=='__main__' and '--export' in sys.argv:export(NB.read_bytes())


