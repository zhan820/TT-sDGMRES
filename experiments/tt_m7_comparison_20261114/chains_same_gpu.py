"""Rerun the four solvers on one assigned device, no archived samples in any curve."""
import json, sys, csv, base64, zlib, math, tempfile, subprocess
from pathlib import Path
import chains_four_a100 as base
from chains_four_a100 import old, ceiling, NB, digest, packed, emit, CASES
CELL = 'chains-four-same-gpu'
OUT = base.OUT.parent/'chains_four'
METHODS = base.METHODS+('tt_sdgmres',)
TITLE = r"""## 两个七维算例的四方法同卡对比（H100，缺卡时用 L4）

单独运行下方单元。在同一 GPU 上重新求解两个 $12^7$ 问题，所有曲线均来自本次实测。每组使用双精度、零初值，至多 300 个修正方向或 1000 秒净求解时间，在运算边界检查时间。真实相对变换残差为 $\|A(b-Ax_k)\|_2/\|Ab\|_2$，容差 $10^{-8}$，两种草图法还要求草图残差达标。

原版和优化版 DGMRES 每 40 个修正方向重启。全向量 sDGMRES 和 TT-sDGMRES 均不重启，使用相同的两份固定 TTStack 草图（各 480 行、块秩 8），每步选至多 4 个历史方向。马尔可夫链的基与解截断容差均为 $10^{-8}$，秩上限 512。溢出排队模型均为 $10^{-6}$，秩上限 1728。

净时间包含初始化、构造草图、选基、基传输、截断、重构、求解所需的残差检查。额外诊断和求解完成后的全向量复核单列。各方法在独立进程中依次执行。计时包含显存不足时对历史基的无损分批读写。两幅图均只连实测点。"""
def change(files,key,a,b):
    assert files[key].count(a)==1,(key,a)
    files[key]=files[key].replace(a,b)

def full_payload(device):
    obj=base.payload(device)
    f=obj['files']
    for name in ['compare_baselines.py','chain_runner.py']:
        f[name]=f[name].replace("'A100' not in torch.cuda.get_device_name(device)","not any(t in torch.cuda.get_device_name(device) for t in ('H100','L4'))").replace("'A100' not in torch.cuda.get_device_name()","not any(t in torch.cuda.get_device_name() for t in ('H100','L4'))").replace('NVIDIA A100','NVIDIA H100 or L4')
    name='full_sdgmres.py'
    change(f,name,"if capacity<80: raise RuntimeError('Insufficient A100 memory')","""if 'L4' in torch.cuda.get_device_name(b.device): capacity=min(58,int((free-5*2**30)//(b.numel()*b.element_size())))
        if capacity<32: raise RuntimeError('Insufficient free GPU memory')""")
    change(f,name,"        self.host_mode = 'unused'","""        self.host_mode = 'unused'
        self.disk_bytes=0
        self.host_budget=10**18
        if b.is_cuda:
            from pathlib import Path
            from psutil import virtual_memory
            available=virtual_memory().available
            for fn,used in [('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory.current'),
                            ('/sys/fs/cgroup/memory/memory.limit_in_bytes','/sys/fs/cgroup/memory/memory.usage_in_bytes')]:
                try: available=min(available,int(Path(fn).read_text())-int(Path(used).read_text()))
                except (ValueError,OSError): pass
            self.host_budget=max(0,available-7*2**30)
            print('HOST_BUDGET_GiB',round(self.host_budget/2**30,2),flush=True)""")
    a=f[name].index('                try:\n                    slab')
    b=f[name].index('            target = ',a)
    f[name]=f[name][:a]+"""                nbytes=size[0]*size[1]*self.buf.element_size()
                if nbytes>self.host_budget:
                    path='slab_%d.bin'%self.off
                    slab=torch.from_file(path,shared=True,size=size[0]*size[1],dtype=self.buf.dtype).view(size)
                    self.disk_bytes+=nbytes
                else:
                    self.host_budget-=nbytes
                    try:
                        slab=torch.empty(size,dtype=self.buf.dtype,pin_memory=use_pin,device='cpu')
                    except RuntimeError:
                        slab=torch.empty(size,dtype=self.buf.dtype,device='cpu')
                self.slabs.append(slab)
                self.host_mode='file_backed' if self.disk_bytes else ('pinned' if all(h.is_pinned() for h in self.slabs) else 'includes_pageable')
"""+f[name][b:]
    change(f,name,"cpu_capacity_bytes=host_capacity,","cpu_capacity_bytes=host_capacity,file_backed_bytes=store.disk_bytes,")
    return obj

def tt_payload(case,device,spill=False):
    obj=(ceiling.main if case=='markov' else ceiling).payload(device)
    obj['methods']=['tt_sdgmres']
    if case=='markov': obj['settings']={'tt_sdgmres':(1.e-8,512)}
    else:
        obj['settings']={'overflow':{'tt_sdgmres':(1.e-6,1728,1.e-6)}}
        if spill:
            from chain_tt_spill import add_spill
            add_spill(obj)
    f=obj['files']
    k='chain_runner.py'
    change(f,k,"('A100','L4','T4')","('H100','L4')")
    change(f,k,"r.update(case=case,method=method,","r.update(case=case,method=method,maxit=opts['maxit'],seconds_limit=opts['seconds'],spill="+repr(spill)+",")
    change(f,k,"print('LIMIT_RECORD'","print('RESULT_CHAIN'")
    return obj

def bundle(device='cuda'):
    obj=full_payload(device)
    cases={}
    for key,case in [('markov','markov'),('overflow','overflow'),('overflow_L4','overflow')]:
        alt=tt_payload(case,device,spill=(key=='overflow_L4'))
        cases[key]={k:alt[k] for k in ('settings','config')}
        cases[key]['files']={k:src for k,src in alt['files'].items() if src!=obj['files'].get(k)}
        cases[key]['remove']=[k for k in obj['files'] if k not in alt['files']]
    obj['tt']=cases
    obj['methods']=list(METHODS)
    for q in [obj,*cases.values()]:
        for k,s in q['files'].items():compile(s,k,'exec')
    return obj

LAUNCH=r"""
def run_all_four(blob,sha):
    import subprocess, sys, json, tempfile, zlib, hashlib, base64, os, time
    from pathlib import Path
    def smi(fields):
        return subprocess.check_output(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader'],text=True).strip()
    gpu=smi('name')
    print('GPU:',gpu,smi('memory.total'),flush=True)
    if not ('H100' in gpu or gpu=='NVIDIA L4'):
        raise RuntimeError('No solver started. H100 or L4 required, assigned '+gpu)
    raw=zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(raw).hexdigest()==sha
    obj=json.loads(raw)
    device=smi('uuid')
    failed=[]
    fresh=[]
    for case in ('markov','overflow'):
        for method in obj['methods']:
            assert smi('uuid')==device
            tt=(method=='tt_sdgmres')
            env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_THREADING_LAYER='SEQUENTIAL')
            source=obj['files'].copy()
            opts=obj
            if tt:
                key='overflow_L4' if case=='overflow' and gpu=='NVIDIA L4' else case
                opts=obj['tt'][key]
                source.update(opts['files'])
                for name in opts['remove']: source.pop(name)
                env['PYTORCH_ALLOC_CONF']='expandable_segments:True'
            print('START_FRESH',case,method,gpu,flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                for path,src in source.items():
                    dest=folder/path
                    assert folder in dest.resolve().parents
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    dest.write_text(src,encoding='utf8')
                for key in ('config','audit','settings'):
                    if key in opts or key=='audit':
                        (folder/(key+'.json')).write_text(json.dumps(opts[key] if key in opts else obj[key]),encoding='utf8')
                command=[sys.executable,'-B','-u','chain_runner.py',case]+(['--gpu',gpu] if tt else [method,'--gpu'])
                entry=None
                with subprocess.Popen(command,cwd=tmp,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
                    for line in proc.stdout:
                        if line.startswith('RESULT_CHAIN '):
                            _,c,m,h,tok=line.split()
                            buf=zlib.decompress(base64.b64decode(tok))
                            assert (c,m)==(case,method) and hashlib.sha256(buf).hexdigest()==h
                            entry=json.loads(buf)
                            assert entry['env']['gpu']==gpu and entry['method']==method
                            print(line,end='',flush=True)
                        elif not line.startswith(('STEP ','PROBE ','CHECK ')) or line.startswith('CHECK '):
                            print(line,end='',flush=True)
                    proc.wait()
                if proc.returncode or entry is None:
                    failed.append((case,method))
                    print('CHAIN_FAILED',case,method,flush=True)
                else:
                    fresh.append(entry)
                    print('MEASURED',case,method,entry['status'],entry.get('correction_directions',entry['steps']),
                          'net',round(entry['online'],4),'residual',entry['residual'],flush=True)
    assert smi('uuid')==device
    print('FOUR300_FINISHED',failed,flush=True)
    if not failed:
        draw_four300(fresh)
        print('FIGURES_READY',flush=True)
"""
def code():
    raw=packed(bundle())
    sha=digest(zlib.decompress(base64.b64decode(raw)))
    preview=base.PREVIEW.replace("'A100' in r['env']['gpu']","('H100' in r['env']['gpu'] or r['env']['gpu']=='NVIDIA L4')")
    src=LAUNCH+preview+'\nrun_all_four('+repr(raw)+','+repr(sha)+')\n'
    compile(src,CELL,'exec')
    return src

def prepare():
    data=NB.read_bytes()
    doc=json.loads(data)
    assert doc['cells'][-1]['metadata']['id'] in (base.CELL,CELL)
    assert not doc['cells'][-1]['outputs']
    if doc['cells'][-1]['metadata']['id']==base.CELL:
        assert ''.join(doc['cells'][-1]['source']).strip()==base.code().strip()
    assert len(base.tt_records(data))==2
    doc['metadata']['colab'].update(gpuType='H100',machine_shape='hm')
    doc['cells'][-2:]=[dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=TITLE.splitlines(True)),
                       dict(cell_type='code',metadata=dict(id=CELL),source=code().splitlines(True),outputs=[],execution_count=None)]
    raw=json.dumps(doc,ensure_ascii=False,indent=1).encode()
    assert json.loads(raw)['cells'][:-2]==json.loads(data)['cells'][:-2] and data==NB.read_bytes()
    tmp=NB.with_suffix('.ipynb.tmp')
    tmp.write_bytes(raw)
    tmp.replace(NB)
    print('NOTEBOOK',digest(raw),len(raw))

if __name__=='__main__' and '--prepare' in sys.argv: prepare()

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
        assert ('H100' in r['env']['gpu'] or r['env']['gpu']=='NVIDIA L4') and r['env']['dtype']=='torch.float64'
        assert r['problem']['N']==12**7 and r['problem']['index']==1
        assert max(r['precheck'].values())<2.e-12
        assert abs(r['residual']-r['dense_check'])<5.e-10
        assert abs(r['wall']-r['online']-r['extra'])<.01
        if r['status']=='converged':
            assert max(r['residual'],r['dense_check'],r.get('sketch_residual',0.))<=1e-8
        if method=='sdgmres':
            assert r['selection']['q']==4 and r['sketch']['seeds']==[20261145,20261173]
            assert r['peak_basis_bytes']==8*12**7*r['steps']
            assert r['seed']==20261114 and r['sketch']['rows']==480
            assert sum(r['memory'][n+'_basis_bytes'] for n in ('host','gpu'))==r['peak_basis_bytes']
        assert (r['maxit'],r['seconds_limit'])==(300,1000.)
        assert r['status'] in ['iteration_limit','time_limit','converged','breakdown','basis_breakdown','rank_cap','gpu_memory_limit','tolerance_missed']
        if method=='tt_sdgmres':
            assert r['seed']==20261114 and not r['stats']['m7_calls']
            assert r['config']['rows']==480 and r['config']['restart'] is None
            assert (r['rank_cap'],r['round_eps'])==((512,1.e-8) if case=='markov' else (1728,1.e-6))
            assert r['round_eps']==r['config']['solution_eps']
        if method in ['dgmres','fast_dgmres']:
            assert r['settings']['m']==40 and r['settings']['max_directions']==300
        if r['status']=='iteration_limit':
            assert r.get('correction_directions',r['steps'])==300
        r.update(session='same_gpu',source_sha256=sha)
        tr=r['trace']
        assert tr[0]['step']==0 and tr[0]['residual']==1.
        assert all(t['seconds']>=0 and math.isfinite(t['residual']) and t['residual']>0 for t in tr)
        assert all(u['step']<v['step'] and u['seconds']<v['seconds'] for u,v in zip(tr,tr[1:]))
        rec.append(r)
    if not partial:
        assert 'FOUR300_FINISHED []' in lines and len(rec)==8
        assert {(r['case'],r['method']) for r in rec}=={(c,m) for c in CASES for m in METHODS}
        assert len({r['env']['gpu'] for r in rec})==1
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
            local.append(dict(**key,gpu=r['env']['gpu'],directions=at,seconds=t['seconds'],residual=t['residual'],
                              sketch_residual=t.get('sketch_residual'),kind=t['kind'],rank=t.get('rank')))
        trace.extend(local)
        dirs=r.get('correction_directions',r['steps'])
        assert at==dirs and dirs<=300 and abs(local[-1]['residual']-r['residual'])<1.e-12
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
                 host_basis_MiB=r.get('memory',r.get('stats',{})).get('host_basis_bytes',0)/2**20)
        row.update(source_session=r['session'],source_method=r.get('source_method',r['method']),
                   steps_raw=r['steps'],basis_GiB=r['peak_basis_bytes']/2**30,
                   staging_seconds=r.get('memory',{}).get('transfer_and_staging_seconds'),
                   file_backed_bytes=r.get('memory',{}).get('file_backed_bytes',0),
                   rank_cap=r.get('rank_cap'),round_eps=r.get('round_eps'),
                   best_residual=min(v['residual'] for v in local))
        assert abs(r['residual']-r['dense_check'])<5.e-10
        assert abs(r['wall']-r['extra']-r['online'])<.01
        assert all(a['directions']<b['directions'] for a,b in zip(local,local[1:]))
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
    version=json.loads(data)['metadata']['colab'].get('runtime_attributes',{}).get('runtime_version','默认')
    write_report(summary,trace,hits,rec,version)

def write_report(summary,trace,hits,rec,version):
    names={'dgmres':'DGMRES(40) 原版','fast_dgmres':'DGMRES(40) 优化版',
           'sdgmres':'全向量 sDGMRES','tt_sdgmres':'TT-sDGMRES'}
    reasons={'iteration_limit':'步数上限','time_limit':'时间上限','converged':'达到容差',
             'rank_cap':'秩上限','gpu_memory_limit':'显存上限','basis_breakdown':'基生成中断'}
    env=rec[0]['env']
    lines=['# 七维马尔可夫链与溢出排队模型的同卡对比','',
          f"各组在同一张 {env['gpu']} 上顺序运行一次。使用 Colab {version}、PyTorch {env['torch']}、CUDA {env['cuda']}、双精度、零初值。", '',
          TITLE.split('\n\n',1)[1].replace('单独运行下方单元。',''), '',
          '横轴为累计净求解时间，纵轴为原空间中的真实相对变换残差。曲线从共同的初值出发，依次连接实测点。表中各时间列单位均为秒。','',
          '![累计时间与真实残差](chains_time.png)','']
    for c,title in [('markov','相互作用马尔可夫链'),('overflow','溢出排队模型')]:
        lines.extend(['## '+title,'',
            '| 方法 | 修正方向 | 净时间 | 额外诊断 | 独立复核 | 终值残差 | 最低实测残差 | 基存储 / GiB | 停止原因 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---|'])
        rows={r['method']:r for r in summary if r['case']==c}
        for m,label in names.items():
            r=rows[m]
            lines.append(f"| {label} | {r['directions']} | {r['online']:.3f} | {r['extra']:.3f} | {r['verification_seconds']:.3f} | {r['residual']:.5e} | {r['best_residual']:.5e} | {r['basis_GiB']:.3f} | {reasons.get(r['status'],r['status'])} |")
        lines.extend(['','各残差阈值的首次实测时间如下。空缺表示记录中没有达到该阈值的点。此表只按真实残差统计，草图法的正式停止判据还包含草图残差。','',
           '| 方法 | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ | $10^{-5}$ | $10^{-6}$ | $10^{-7}$ | $10^{-8}$ |',
           '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for m,label in names.items():
            sec=[t['seconds'] for t in hits if t['case']==c and t['method']==m and t['threshold']<=.01]
            lines.append('| '+label+' | '+' | '.join('—' if x is None else f'{x:.3f}' for x in sec)+' |')
        lines.append('')
        full=rows['sdgmres']
        if full['staging_seconds'] is not None:
            lines.extend([f"全向量 sDGMRES 的基向量转存与调入耗时 {full['staging_seconds']:.2f} 秒，占净求解时间的 {full['staging_seconds']/full['online']:.1%}。该时间已计入相应的选基和重构步骤。",''])
        if rows['sdgmres']['file_backed_bytes']>0:
            lines.extend([f"全向量 sDGMRES 为历史方向分配了 {rows['sdgmres']['file_backed_bytes']/2**30:.2f} GiB 的文件映射，读写开销计入净时间。",''])
        if rows['tt_sdgmres']['host_basis_MiB']>0:
            lines.extend([f"TT-sDGMRES 将 {rows['tt_sdgmres']['host_basis_MiB']/1024:.2f} GiB 的历史基无损转存至主存。",''])
    diff=max(abs(r['residual']-r['dense_check']) for r in rec)
    lines.extend(['## 核验与数据','',f'八组共 {len(trace)} 个真实残差记录。终值与独立全向量复核的最大绝对差为 {diff:.3e}。同一算例的四组算子哈希值和右端项哈希值分别一致。','',
        '单组达到上限时，以最后一次完成重构并核实的解为准。时间在运算边界检查。基存储统计每个基向量所需的字节数。主机侧存储已包含文件映射部分，映射大小与实际读写量是两个量。显存峰值单列在汇总数据中。','',
        '两种 DGMRES 的额外探针只记录轨迹，相关时间单列。两种草图法每 10 步及草图残差达标时重构并检验，计入净时间。TT 的独立诊断另计。轨迹记录各次采样的时间戳，表中净时间包含停止前完整开销。','',
        '![修正方向和真实残差](chains_directions.png)','',
        '[汇总](summary.csv) · [实测轨迹](trace.csv) · [首次达标时间](first_observed.csv) · [原始记录](manifest.json)',''])
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf8')


if __name__=='__main__' and '--export' in sys.argv: export(NB.read_bytes())


