"""Prepare, check and retrieve two L4 comparisons using the archived solvers."""
import sys, json, math, zlib, base64, csv, tempfile, subprocess
from pathlib import Path
import compare_sdgmres as sd
from compare_sdgmres import NB,digest,packed,emit,HERE

OUT=sd.OUT.parent/'chains_L4'
CELL='chains-q4-l4'
CASES=('markov','overflow')
METHODS=('tt_sdgmres','fast_dgmres','dgmres','sdgmres')
TITLE=r"""## 七维马尔可夫链和溢出排队系统

在 L4 上只运行下方单元。两个模型均取 $A=-Q$，$Q$ 为行生成矩阵。每个分量有 12 个状态，共 $12^7$ 个状态。马尔可夫链的右端项为处于末状态的分量比例，溢出排队模型取末队已满的指示函数。

四种方法均用双精度和零初值，最多使用 160 个修正方向。两种 DGMRES 每 40 个方向重启。两种 sDGMRES 不重启，使用相同的两份固定 TTStack 映射，每份 480 行、块秩 8，每步选 4 个方向。TT 截断相对容差为 $10^{-8}$，秩上限 256，基存储上限 512 MiB。收敛要求 $\|A(b-Ax)\|_2/\|Ab\|_2\le 10^{-8}$，草图法还需通过草图检验。初始化、求解器自身的停止检查、重构与基转移计时，额外诊断和求解后复核另计。使用全向量重新计算各终值。达到资源上限时保留最后一次成功重构的解。
"""

def payload(device='cuda'):
    obj=sd.payload(device)
    obj['methods']=list(METHODS)
    obj['config'].update(problem_seed=20261121,repeats=1,seeds=[20261114],
      policy='No M7. KRP predictive TT rounding. See notebook instructions.',
      timing='Online includes setup and acceptance. Extra diagnostics and independent verification excluded.',
      stopping='True relative transformed residual <= 1e-8. Sketch methods additionally check model.')
    f=obj['files']
    f['chain_runner.py']=(HERE/'chain_runner.py').read_text(encoding='utf8')
    f['fast_stencil.py']=(HERE/'chain_stencil.py').read_text(encoding='utf8')
    f['chain_models.py']=(HERE.parent/'ch5_three_cases_time'/'models.py').read_text(encoding='utf8').replace('import source_tt as tt','from engine import core as tt')
    def fix(name,a,b):
        assert f[name].count(a)==1,(name,a)
        f[name]=f[name].replace(a,b)
    name='compare_baselines.py'
    fix(name,"p['metadata']['family'] != 'neumann'","p['metadata']['family'] not in ('markov','overflow')")
    fix(name,"p['metadata']['problem_seed'] != 102","p['metadata']['problem_seed'] != 20261121")
    fix(name,"    assert p['metadata']['operator'] == 'Neumann path-graph Kronecker sum / (4*d)'","")
    fix(name,'max_cycles=20','max_cycles=4')
    fix(name,"stencil = NeumannOperator(dims, [1.]*len(dims), p['b'].cores[0])","stencil = p['A_operator']")
    fix(name,"ref = tt.to_dense(p['reference'].cores)\n    rel_error = float(norm(x-ref)/norm(ref))","rel_error = None")
    name='full_sdgmres.py'
    fix(name,"p['metadata']['family']=='neumann'","p['metadata']['family'] in ('markov','overflow')")
    fix(name,"A = NeumannOperator(shape,[1.]*len(shape),b)","A = p['A_operator']")
    fix(name,"ref = tt.to_dense(p['reference'].cores)\n    err = float(norm(x-ref)/norm(ref))","err = None")
    name=next(k for k in f if k.endswith('/engine.py'))
    src=f[name]
    f[name]=src[:src.index('    m7=M7Action(action')]+"""    assert arm=='plain'
    from types import SimpleNamespace
    m7=SimpleNamespace(calls=0,logs=[])
"""+src[src.index('    def add_record('):]
    fix(name,"x=p['constant'].scaled(0.)","x=p['b'].scaled(0.)")
    fix(name,"        hist.append(row)","        hist.append(row)\n        if k and k%20==0: print('TT_CHECK',k,row['true_transformed_residual'],row['max_tt_rank'],round(elapsed(),3),flush=True)")
    for k,src in f.items(): compile(src,k,'exec')
    return obj

LAUNCHER=r"""
def run_chains(blob,sha):
    import subprocess,sys,json,tempfile,zlib,hashlib,base64,os
    from pathlib import Path
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
    print('GPU:',gpu,flush=True)
    if gpu!='NVIDIA L4': raise RuntimeError('No solver started. Required L4, assigned '+gpu)
    raw=zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(raw).hexdigest()==sha
    obj=json.loads(raw)
    failed=[]
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_THREADING_LAYER='SEQUENTIAL')
    for case in ('markov','overflow'):
        for method in obj['methods']:
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                for path,src in obj['files'].items():
                    dest=folder/path
                    assert folder in dest.resolve().parents
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    dest.write_text(src,encoding='utf8')
                for key in ('config','audit'):
                    (folder/(key+'.json')).write_text(json.dumps(obj[key]),encoding='utf8')
                with subprocess.Popen([sys.executable,'-B','-u','chain_runner.py',case,method,'--l4'],cwd=tmp,env=env,
                                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
                    for line in proc.stdout:
                        print(line,end='',flush=True)
                    proc.wait()
                if proc.returncode:
                    failed.append((case,method))
                    print('CHAIN_FAILED',case,method,flush=True)
    print('CHAINS_FINISHED',failed,flush=True)
"""

def code():
    raw=packed(payload())
    sha=digest(zlib.decompress(base64.b64decode(raw)))
    src=LAUNCHER+'\nrun_chains('+repr(raw)+','+repr(sha)+')\n'
    compile(src,CELL,'exec')
    return src

def check():
    print('Bundle',len(code()))
    obj=payload('cpu')
    for case in CASES:
        for method in METHODS:
            with tempfile.TemporaryDirectory() as tmp:
                emit(Path(tmp),obj)
                subprocess.run([sys.executable,'-B','-u','chain_runner.py',case,method,'--tiny'],cwd=tmp,check=True)

def append():
    data=NB.read_bytes()
    sd.inspect(data)
    doc=json.loads(data)
    assert doc['cells'][-1]['metadata']['id']==sd.CELL
    doc['cells'].extend([dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),
                             source=TITLE.splitlines(True)),
                         dict(cell_type='code',metadata=dict(id=CELL),source=code().splitlines(True),
                             outputs=[],execution_count=None)])
    raw=json.dumps(doc,ensure_ascii=False,indent=1).encode()
    assert json.loads(raw)['cells'][:-2]==json.loads(data)['cells']
    assert NB.read_bytes()==data
    tmp=NB.with_suffix('.ipynb.tmp')
    tmp.write_bytes(raw)
    tmp.replace(NB)
    print(len(doc['cells']),digest(raw))

if __name__=='__main__' and '--check' in sys.argv: check()
if __name__=='__main__' and '--append' in sys.argv: append()

def inspect(data,partial=False):
    doc=json.loads(data)
    cell,=[c for c in doc['cells'] if c['metadata']['id']==CELL]
    assert ''.join(cell['source']).strip()==code().strip()
    lines=''.join(''.join(o.get('text',[])) for o in cell['outputs']).splitlines()
    rec=[]
    for line in lines:
        if not line.startswith('RESULT_CHAIN '): continue
        _,case,method,sha,blob=line.split()
        raw=zlib.decompress(base64.b64decode(blob))
        assert digest(raw)==sha
        r=json.loads(raw)
        assert (r['case'],r['method'])==(case,method)
        assert r['env']['gpu']=='NVIDIA L4' and r['env']['dtype']=='torch.float64'
        assert r['problem']['N']==12**7 and r['problem']['index']==1
        assert max(r['precheck'].values())<2.e-12
        assert abs(r['residual']-r['dense_check'])<5.e-10
        assert abs(r['wall']-r['online']-r['extra'])<.01
        if r['status']=='converged':
            assert max(r['residual'],r['dense_check'],r.get('sketch_residual',0.))<=1e-8
        if method=='sdgmres':
            assert r['selection']['q']==4 and r['sketch']['seeds']==[20261145,20261173]
            assert r['peak_basis_bytes']==8*12**7*r['steps']
        if method=='tt_sdgmres':
            assert r['seed']==20261114 and not r['stats']['m7_calls']
        tr=r['trace']
        assert tr[0]['step']==0 and tr[0]['residual']==1.
        assert all(t['seconds']>=0 and math.isfinite(t['residual']) and t['residual']>0 for t in tr)
        assert all(u['step']<v['step'] and u['seconds']<v['seconds'] for u,v in zip(tr,tr[1:]))
        rec.append(r)
    if not partial:
        assert 'CHAINS_FINISHED []' in lines and len(rec)==8
        assert {(r['case'],r['method']) for r in rec}=={(c,m) for c in CASES for m in METHODS}
        for c in CASES:
            for k in ['operator_hash','rhs_hash']:
                assert len({r['problem'][k] for r in rec if r['case']==c})==1
    return rec

def export(data):
    rec=inspect(data)
    summary,trace,hits=[],[],[]
    for r in rec:
        key=dict(case=r['case'],method=r['method'])
        done=0
        local=[]
        for t in r['trace']:
            at=done+t['correction_dim'] if 'cycles' in r else t['step']
            if t['kind']=='solver_check': done=at
            local.append(dict(**key,directions=at,seconds=t['seconds'],residual=t['residual'],
                              sketch_residual=t.get('sketch_residual'),kind=t['kind'],rank=t.get('rank')))
        trace.extend(local)
        dirs=r.get('correction_directions',r['steps'])
        assert at==dirs and dirs<=160 and abs(local[-1]['residual']-r['residual'])<1.e-12
        for exponent in range(1,9):
            threshold=10.**-exponent
            row=next((t for t in local if t['residual']<=threshold),{})
            hits.append(dict(**key,threshold=threshold,directions=row.get('directions'),
                             seconds=row.get('seconds'),residual=row.get('residual')))
        row=dict(**key,gpu=r['env']['gpu'],status=r['status'],directions=dirs,
                 attempted=r.get('stats',{}).get('attempted_iterations',dirs),
                 **{k:r[k] for k in ('online','extra','wall','verification_seconds','residual','dense_check')},
                 sketch_residual=r.get('sketch_residual'),peak_basis_MiB=r['peak_basis_bytes']/2**20,
                 gpu_peak_allocated_GiB=r['peak_allocated_bytes']/2**30,peak_rank=r['peak_rank'],
                 host_basis_MiB=r.get('memory',{}).get('host_basis_bytes',0)/2**20)
        summary.append(row)
        print(key,row['status'],dirs,round(row['online'],3),row['residual'],round(row['peak_basis_MiB'],2))
    OUT.mkdir(exist_ok=True,parents=True)
    for name,rows in [('summary',summary),('trace',trace),('first_observed',hits)]:
        with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (OUT/'manifest.json').write_text(json.dumps(dict(notebook_sha256=digest(data),cell=CELL,
        code_sha256=digest(code().encode()),runs=rec),indent=2,ensure_ascii=False),encoding='utf8')

    report(rec,summary,trace,hits)

def report(rec,summary,trace,hits):
    order=['dgmres','fast_dgmres','sdgmres','tt_sdgmres']
    labels=['DGMRES(40) 原版','DGMRES(40) 优化版','sDGMRES','TT-sDGMRES']
    status={'converged':'达标','cycle_limit':'重启周期用完','rank_cap':'TT 截断未通过秩上限检验','iteration_limit':'方向数用完','basis_storage_limit':'基存储上限'}
    text=['# 七维马尔可夫链与溢出排队模型的数值结果','',TITLE.split('\n\n',1)[1].strip().replace('在 L4 上只运行下方单元。','实际用卡为 NVIDIA L4，每组运行一次。'),'',
          '马尔可夫链含相邻分量的同步转移，速率为 0.1。各分量局部生灭速率在 [1, 2] 内独立抽取，种子为 20261121。溢出排队系统包含 7 条队列，容量均为 11，到达率从 1.2 到 0.7 等距递减，服务率为 1。满队的到达流转入下游第一个未满队列。两个算子的 MPO 内秩分别为 4 和 3。','',
          '![累计求解时间](chains_time.png)','', '![修正方向数](chains_directions.png)','',
          '曲线只连接实际检查点。两种 DGMRES 的主要差别是正交化、算子作用和小问题求解的实现，按修正方向作图时可能重合。每周期 40 个修正方向需要 41 个 Arnoldi 步。两种草图法在每步选出系数绝对值最大的 4 个已有方向，固定使用种子 20261145 和 20261173。','']
    def table(headers):
        text.extend(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)])
    if all(r['status']!='converged' for r in summary):
        text[2:2]=['本轮 8 组均未达到指定容差。比较速度时应在相同残差阈值下看首次观测时间。TT 法在两个模型中均因基向量压缩受限而提前停止。图中蓝色三角标明其最后一次成功重构的解。','']
    for case,title in zip(CASES,['相互作用马尔可夫链','溢出排队模型']):
        rows={r['method']:r for r in summary if r['case']==case}
        text.extend(['## '+title,''])
        table(['方法','修正方向','净时间 / s','额外诊断 / s','真实相对变换残差','基存储 / MiB','停止原因'])
        for method,label in zip(order,labels):
            r=rows[method]
            text.append(f"| {label} | {r['directions']} | {r['online']:.3f} | {r['extra']:.3f} | {r['residual']:.5e} | {r['peak_basis_MiB']:.2f} | {status.get(r['status'],r['status'])} |")
        r=rows['tt_sdgmres']
        t=next(z for z in rec if z['case']==case and z['method']=='tt_sdgmres')
        num=r['directions']
        full=8*(12**7)*num/2**20
        size=r['peak_basis_MiB']
        text.extend(['',f'同样保存 {num} 支基向量时，全向量格式需要 {full:.2f} MiB，TT 格式实测为 {size:.2f} MiB，前者是后者的 {full/size:.1f} 倍。表中的基存储只计算基向量的数值，含转存到主存的部分。总显存分配峰值另见 summary.csv。',''])
        threshold=next((10.**-e for e in range(8,0,-1) if all(v['residual']<=10.**-e for v in rows.values())),None)
        if threshold:
            times={h['method']:h['seconds'] for h in hits if h['case']==case and h['threshold']==threshold}
            txt='，'.join(f'{l} 为 {times[m]:.3f} 秒' for m,l in zip(order,labels))
            text.extend([f'在全部方法均达到的最小十进制阈值 {threshold:g} 下，首次实测达标时间分别为以下数值。{txt}。各方法的检查时刻有差异。',''])
        if r['status']=='rank_cap':
            s=t['stats']
            assert s['failure']['phase']=='basis_generation' and s['attempted_iterations']==num
            text.extend([f"第 {num+1} 支基向量的随机压缩在秩上限 256 下未通过误差检验。已保存向量的最大 TT 秩为 {r['peak_rank']}。原始诊断如下。",'',chr(96)+s['failure']['error']+chr(96),''])
        text.extend(['### 相同修正方向数下的比较',''])
        table(['方向数']+[l+'（秒，残差）' for l in labels])
        def samples(m):return {x['directions']:x for x in trace if x['case']==case and x['method']==m}
        for k in sorted(set.intersection(*(set(samples(m)) for m in order))-{0}):
            point=[samples(m)[k] for m in order]
            text.append('| '+str(k)+' | '+' | '.join(f"{x['seconds']:.3f}，{x['residual']:.4e}" for x in point)+' |')
        text.append('')
    text.extend(['## 计时与数据','',
        '净时间包含求解器所需的草图构造、基向量处理、解重构及收敛检查。额外诊断单独记录。编译、预热和求解后全向量复核未计入净时间。TT 触及上限时，末次候选解的重构计入净时间，额外的残差复核计入诊断。各终值已用全向量复算。两个正式算例均无给定精确解，因此报告真实相对变换残差，不能据此判断零空间分量或相对解误差。','',
        'summary.csv 汇总终值。trace.csv 保存逐点数据。first_observed.csv 给出首次观测到残差低于各阈值的时间，空白表示无达标记录。manifest.json 包含参数、原始记录、校验值和停止诊断。','',
        '在项目根目录运行 python -B experiments/tt_m7_comparison_20261114/compare_chains.py --l4 --export 可从已保存的笔记本提取数据，再运行 python -B experiments/tt_m7_comparison_20261114/plot_chains.py 生成两组图。'])
    (OUT/'README.md').write_text('\n'.join(text)+'\n',encoding='utf8')

if __name__=='__main__' and '--export' in sys.argv: export(NB.read_bytes())


