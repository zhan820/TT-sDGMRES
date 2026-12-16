"""Prepare the portable 20^20 benchmark. Default command runs only a CPU smoke test."""
import argparse, base64, hashlib, inspect, json, zlib
from pathlib import Path
import sys

# The historical Colab loader adds --l4 to argv. It must not select our GPU.
_args=sys.argv[:]
try:
    import four_suite
finally:
    sys.argv[:]=_args

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parents[1]/'output'/'experiments'/ROOT.name/'highdim'
SEEDS=[20261114,20261115,20261116,20261117,20261118]


def bundle(small, n=6, d=4):
    files=four_suite.payload(small)['files']
    rr='experiments/rounding_comparison_20261016/random_round.py'
    old='prev = self.previous.get(shape)'
    assert files[rr].count(old)==1
    files[rr]=files[rr].replace(old,old+" if getattr(self, 'history', True) else None")
    # Use the paper's two16 strategy, changing only the BTTS block rank from 8 to 16.
    src=files['suite_solver.py']
    for before,after in [
        ("make_bounded_sketch('otts_r8',","make_bounded_sketch('otts_r16',"),
        ("        trim_map(m, rows)","        assert m.block_rank == 16 and m.rows == rows == 480")]:
        if src.count(before)!=1:
            raise RuntimeError("Recheck suite_solver compatibility: "+before)
        src=src.replace(before,after)
    def change(old,new):
        nonlocal src
        if src.count(old)!=1:
            raise ValueError(old)
        src=src.replace(old,new)
    change("    for rr in (local, final):", """    for rr in (local, final):
        rr.history=cfg['history']""")
    change("    columns = []","""    columns = []
    replay=[]
    saved=None
    iterations=[]
    def snapshot():
        return (None if final.generator is None else final.generator.get_state(),
                dict(final.previous))""")
    change("solution_rank=max(x.ranks), n_checks", "solution_rank=max(x.ranks), solution_ranks=list(x.ranks), n_checks")
    change("        if k % period == 0 or sk <= tol", """        iterations.append(dict(step=k,seconds=elapsed(),sketch_residual=sk,
                               basis_rank=max(basis[j].ranks)))
        if k % period == 0 or sk <= tol""")
    change("            actual = checkpoint(k, 'solver_check')","""            actual = checkpoint(k, 'solver_check')
            iterations[-1]['seconds']=trace[-1]['seconds']
            saved=None""")
    change("                status = 'converged'\n                break\n        if elapsed() >= seconds:", """                status = 'converged'
                break
        else:
            if saved is None:
                saved=snapshot()
            replay.append((k,iterations[-1]['seconds'],sk,y.copy(),saved))
        if elapsed() >= seconds:""")
    change("    return dict(method='tt_sdgmres', strategy=strategy,", """    iterations[-1]['seconds']=online
    mark=_stamp()
    known={t['step'] for t in trace}
    points=list(trace)
    for it,ts,estimate,coeffs,(state,previous) in replay:
        if it in known:
            continue
        rr=factory(seed+1000003,cap)
        rr.history=cfg['history']
        rr.stats.update(forced_splits=0,forced_calls=0,at_limit_calls=0)
        rr.previous=dict(previous)
        if state is not None:
            rr.generator=torch.Generator(device=original['b'].device)
            rr.generator.set_state(state)
        xx=rr.sum_round(basis[:it],coeffs.tolist(),solution_eps)
        val=true_residual(original,xx,original_gn)
        points.append(dict(step=it,seconds=ts,sketch_residual=estimate,
                           residual=val,kind='offline',solution_rank=max(xx.ranks),
                           solution_ranks=list(xx.ranks),last_basis_rank=max(basis[it-1].ranks)))
        del xx
    points.sort(key=lambda t:t['step'])
    assert len(points)==len(columns)+1
    return dict(method='tt_sdgmres', strategy=strategy,iterations=iterations,points=points,
                replay_s=_stamp()-mark,peak_basis_rank=peak_basis_rank,peak_solution_rank=peak_solution_rank,""")
    files['suite_solver.py']=src
    files['highdim_worker.py']=(ROOT/'highdim_worker.py').read_text(encoding='utf-8')
    if small and n**d>100_000:
        raise ValueError("CPU smoke tests only")
    cfg=dict(device='cpu' if small else 'cuda', smoke=small, d=d if small else 20,n=n if small else 20,
             cases=['neumann','repair'],strategy='two16',sample_seed=20261214,
             variants=['select_history','recent_history','select_fixed','recent_fixed'],
             seeds=SEEDS[:1] if small else SEEDS,maxit=80 if small else 300,period=10,seconds=1000.,
             tol=1.e-6,round_eps=1.e-10,solution_eps=1.e-10,rank_cap=600,restart=None)
    for key,code in files.items():
        compile(code,key,'exec')
    raw=json.dumps(dict(files=files,config=cfg),ensure_ascii=False).encode()
    return base64.b64encode(zlib.compress(raw,9)).decode(),hashlib.sha256(raw).hexdigest()


def execute(blob,digest,output,card=None,cases=None,seeds=None,variants=None):
    import base64, hashlib, json, os, subprocess, sys, tempfile, zlib
    from pathlib import Path
    raw=zlib.decompress(base64.b64decode(blob))
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise RuntimeError("Wrong payload")
    app=json.loads(raw)
    cfg=app['config']
    if not cfg['smoke']:
        import torch
        if not card or not torch.cuda.is_available():
            raise RuntimeError('Select the requested GPU before the formal run.')
        model=torch.cuda.get_device_name()
        print('Allocated:',model,flush=True)
        if card.upper() not in model.upper():
            raise RuntimeError('Requested '+card+' but got '+model)
        cfg['card']=card
    if cases is not None:
        assert cases and set(cases)<=set(cfg['cases'])
        cfg['cases']=cases
    if seeds is not None:
        assert seeds and all(type(i)==int for i in seeds)
        cfg['seeds']=seeds
    if variants is not None:
        assert variants and set(variants)<=set(cfg['variants'])
        cfg['variants']=variants
    out=Path(output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
             PYTHONIOENCODING='utf-8',PYTORCH_ALLOC_CONF='expandable_segments:True')
    rows=[]
    with tempfile.TemporaryDirectory(prefix='tt20_') as name:
        root=Path(name).resolve()
        for k,v in app['files'].items():
            p=(root/k).resolve()
            if root not in p.parents:
                raise ValueError(k)
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_text(v,encoding='utf-8')
        (root/'config.json').write_text(json.dumps(cfg),encoding='utf-8')
        with subprocess.Popen([sys.executable,'-B','-u','highdim_worker.py'],cwd=root,env=env,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8') as child:
            for line in child.stdout:
                if not line.startswith('RESULT '):
                    print(line,end='',flush=True)
                    continue
                result=json.loads(line[7:])
                result['source_sha256']=digest
                path=out/(result['case']+'_'+result['variant']+'_'+str(result['seed'])+'.json')
                path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
                print('END',result['case'],result['variant'],result['seed'],result['status'],
                      result.get('steps'),result.get('online'),result.get('residual'),
                      result.get('peak_rank'),result.get('error',''),flush=True)
                rows.append(result)
            if child.wait()!=0:
                raise RuntimeError("Solver process failed")
    if len(rows)!=len(cfg['cases'])*len(cfg['seeds'])*len(cfg['variants']):
        raise RuntimeError('Missing cases')
    return rows


def structured(blob):
    """Repair only. Keep the constant, all one-site linear terms and adjacent bilinears."""
    import base64, hashlib, json, zlib
    app=json.loads(zlib.decompress(base64.b64decode(blob)))
    code="""
def filter_tt(t):
    import torch
    from engine import core
    n,d=t.shape[0],t.d
    u=t.cores[0].new_ones(n)/n**.5
    v=torch.arange(n,device=u.device,dtype=u.dtype)-(n-1)/2
    v=v/torch.linalg.vector_norm(v)
    G=[torch.einsum('aib,ic->cab',g,torch.stack((u,v),1)) for g in t.cores]
    L=[u.new_ones((1,1))]
    for g in G:
        L.append(L[-1]@g[0])
    R=[None]*d+[L[0]]
    for i in range(d-1,-1,-1):
        R[i]=G[i][0]@R[i+1]
    left=[L[i]@G[i][1] for i in range(d)]
    lin=torch.cat([left[i]@R[i+1] for i in range(d)]).view(d)
    adj=torch.cat([left[i]@G[i+1][1]@R[i+2] for i in range(d-1)]).view(d-1)
    const=L[-1].reshape(())
    scale=torch.linalg.vector_norm(torch.cat((lin,adj,const.view(1)))).clamp_min(1e-280)
    C=u.new_zeros((d,3,n,3))
    C[:,0,:,0]=C[:,2,:,2]=u
    C[:,0,:,1]=v
    C[:,0,:,2]=(lin/scale)[:,None]*v
    C[1:,1,:,2]=(adj/scale)[:,None]*v
    C[0,0,:,2]+=(const/scale)*u
    return core.TTN([(C[0,:1]*scale).contiguous(),*C[1:-1].unbind(0),C[-1,:,:,2:].contiguous()])
"""
    files=app['files']
    key='experiments/rounding_comparison_20261016/random_round.py'
    part="            return out\n        except Exception:"
    assert files[key].count(part)==1
    files[key]=files[key].replace(part,"            return filter_tt(out)\n        except Exception:")+code
    app['config'].update(cases=['repair'],invariant_filter='constant+linear+adjacent',filter_stage='after_krp')
    raw=json.dumps(app,ensure_ascii=False).encode()
    return base64.b64encode(zlib.compress(raw,9)).decode(),hashlib.sha256(raw).hexdigest()


def fullspan(filtered):
    """Use the local factor itself if a saturated random sample loses directions."""
    import base64,hashlib,json,zlib
    app=json.loads(zlib.decompress(base64.b64decode(filtered)))
    files=app['files']
    key='experiments/rounding_comparison_20261016/random_round.py'
    pos="                    if self.max_rank != cap:"
    assert files[key].count(pos)==1
    files[key]=files[key].replace(pos,"""                    if z.shape[1]==cap and cap!=self.max_rank:
                        q=torch.linalg.qr(z,mode='reduced').Q
                        st=self.stats
                        st['full_span_qr']=st.get('full_span_qr',0)+1
                        err=float(torch.linalg.vector_norm(z-q@(q.T@z)))
                        zscale=max(float(torch.linalg.vector_norm(z)),1e-290)
                        if not math.isfinite(err) or err>1e-12*zscale:
                            raise RandomRoundFailure('Failed full-column QR')
                        estimate=float(torch.linalg.vector_norm(checks-q@(q.T@checks)))/math.sqrt(v)
                        break
"""+pos)
    k='suite_solver.py'
    files[k]=files[k].replace("kind='offline',solution_rank","kind='offline',full_span_qr=rr.stats.get('full_span_qr',0),solution_rank")
    app['config']['full_span_qr']=True
    raw=json.dumps(app,ensure_ascii=False).encode()
    return base64.b64encode(zlib.compress(raw,9)).decode(),hashlib.sha256(raw).hexdigest()


def summarize(records, path):
    import csv
    items=[]
    for r in records:
        check=r['verification']
        config=r['config']
        items.append(dict(case=r['case'],variant=r['variant'],n=config['n'],d=config['d'],seed=r['seed'],
                          hardware=r['hardware'],steps=r['steps'],true_rel=r['residual'],
                          dense_rel=check['dense_rel'],independent_tt_rel=check['audit_rel'],
                          solution_rel=check['solution_rel'],null_rel=check['null_rel'],
                          peak_rank=r['peak_rank'],solution_rank=r['trace'][-1]['solution_rank'],
                          verified_success=r['verified_success']))
    with path.open('w',encoding='utf-8-sig',newline='') as target:
        writer=csv.DictWriter(target,fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def tighten(source):
    import base64,hashlib,json,zlib
    app=json.loads(zlib.decompress(base64.b64decode(source)))
    app['config']['tol']=1.e-7
    raw=json.dumps(app,ensure_ascii=False).encode()
    return base64.b64encode(zlib.compress(raw,9)).decode(),hashlib.sha256(raw).hexdigest()


def notebook():
    data,sha=bundle(False)
    def cell(kind,text,idx):
        obj=dict(cell_type=kind,metadata={},source=text.splitlines(True),id=idx)
        if kind=='code':
            obj.update(execution_count=None,outputs=[])
            compile(text,idx,'exec')
        return obj
    header="""# A100 · TT-sDGMRES · 20²⁰
Neumann–Poisson 点源和可修复设备组。只在 A100 上执行，零初值，FP64，不重启。主草图为 480 行 BTTS，块秩 16。秩上限 600，TT 截断容差 1e-10，真实和草图相对变换残差均需达到 1e-6，每次最多 300 步或 1000 秒。
比较两个因素。select 用辅助 BTTS 从至多 16 个方向中选 4 个，recent 用最近一个方向。history 按历史秩预测初始采样列数，fixed 每次从至多 32 列开始，两者均按需扩充。
两例各做五轮，按种子轮换版本次序。每步记录基向量所有 TT 秩和净求解时间，每 10 步或草图达标时重构。非检查步在计时结束后回放重构，另计复核时间。
维修模型在随机截断后投影到常数、单组线性和相邻双线性项的张成空间。随机校验在局部列数上限处未通过时，对该局部矩阵做全列 QR。此处理不使用参考解。未投影的失败诊断不在复现流程中重复运行。
对 recent_fixed 单独补测 1e-7 停止容差。两个批次分别保存到 a100 和 strict。下半部分的独立实验加入两个带预条件的算例，结果单独归档到 preconditioned。"""
    init="CARD = 'A100'\nimport torch\nassert torch.cuda.is_available(), 'No CUDA device'\nprint('ALLOCATED', torch.cuda.get_device_name(),flush=True)\nassert CARD in torch.cuda.get_device_name(), 'A100 required'\n"+inspect.getsource(execute)+"\nblob="+repr(data)+"\nsha="+repr(sha)+"\n"
    init+="from pathlib import Path\nimport zipfile,hashlib,json,tempfile\n"
    init+="folder=Path(tempfile.mkdtemp(prefix='tt20_runs_'))\nprint(folder)\n"
    init+=inspect.getsource(structured)+"\n"+inspect.getsource(fullspan)+"\n"+inspect.getsource(tighten)
    init+="\nrepair,sha_repair=fullspan(structured(blob)[0])\nprint(sha,sha_repair)\n"
    cells=[cell('markdown',header,'intro'),cell('code',init,'setup')]
    cells.append(cell('code',"""results_N=execute(blob,sha,folder/'a100',card=CARD,cases=['neumann'])
""",'neumann'))
    cells.append(cell('code',"""results_R=execute(repair,sha_repair,folder/'a100',card=CARD,cases=['repair'])
""",'repair'))
    cells.append(cell('code',"""strict_runs=[]
for source,case in [(repair,'repair'),(blob,'neumann')]:
    strict_runs+=execute(*tighten(source),folder/'strict',card=CARD,cases=[case],variants=['recent_fixed'])
""",'strict'))
    cells.append(cell('code',"""from google.colab import files
archive=folder/'tt20_a100.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for group in ('a100','strict'):
        records=sorted((folder/group).glob('*.json'))
        print(group,len(records),'verified',sum(json.loads(f.read_text())['verified_success'] for f in records))
        for f in records:
            z.write(f,arcname=f.relative_to(folder).as_posix())
print('SHA256',hashlib.sha256(archive.read_bytes()).hexdigest())
files.download(str(archive))
""",'export'))
    from pc20 import pc_cells
    cells.extend(pc_cells())
    path=OUT/'TT_sDGMRES_20pow20.ipynb'
    path.write_text(json.dumps(dict(cells=cells,metadata={'accelerator':'GPU','colab':{'gpuType':'A100'},'kernelspec':{'name':'python3','display_name':'Python 3'}},
                                   nbformat=4,nbformat_minor=5),ensure_ascii=False,indent=1),encoding='utf-8')
    print(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true',help='only export a portable notebook')
    a=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.prepare:
        notebook()
    else:
        records=[]
        for n,d in [(6,4),(5,7),(3,10)]:
            print("CPU check",n,d,flush=True)
            raw,sha=bundle(True,n,d)
            check_dir=OUT/'smoke600'/f'{n}pow{d}'
            records.extend(execute(raw,sha,check_dir,cases=['neumann']))
            records.extend(execute(*fullspan(structured(raw)[0]),check_dir,cases=['repair']))
        summarize(records,OUT/'smoke600'/'summary.csv')
        if not all(r['verified_success'] for r in records):
            raise RuntimeError('Small check did not reach the requested tolerance')
