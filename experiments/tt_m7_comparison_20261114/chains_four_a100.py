# -*- coding: utf-8 -*-
"""Complete the 300-direction A100 comparison with three full-vector solvers."""
import sys,json,math,base64,zlib,subprocess,csv,tempfile
from pathlib import Path
# Use the original chain solver implementations as the starting point.
import chain_ceiling as ceiling
from chain_limits import NB, digest, packed, emit, CASES, old
OUT=old.OUT.parent/'chains_four_A100'
CELL='chains-four-300-a100'
METHODS=('fast_dgmres','dgmres','sdgmres')
TITLE=r"""## 两个七维算例的四方法对比（A100，300 步）

仅运行下方单元。补测原版 DGMRES(40)、优化 DGMRES(40) 与全向量 sDGMRES。TT-sDGMRES 采用本笔记本前面三节中同一型号 A100 上已保存的两条 300 步轨迹。马尔可夫链取秩上限 512，基与解截断容差 $10^{-8}$。溢出排队取秩上限 1728，两处截断容差 $10^{-6}$，采用分块重构与残差计算。

规模 $12^7$，FP64，零初值。停止阈值为 $\|A(b-Ax)\|_2/\|Ab\|_2 \le 10^{-8}$，草图法还要求草图相对残差达标。各方法在达到 300 个修正方向或 1000 秒净求解时间时停止。原版和优化版每 40 个方向重启，末周期至多使用剩余方向。两种草图法均不重启，采用同一对固定的 480 行 TTStack 草图、同一选择策略（至多 4 个方向）。全向量 sDGMRES 依据可用显存决定缓存大小，更早的方向无损保存在主存。基向量转移、必要的真实残差检查和重构计入净时间。额外采样和终值复核分开记录。"""

def payload(device='cuda'):
    obj=old.payload(device)
    obj['methods']=list(METHODS)
    obj['config'].update(maxit=300,seconds=1000.,tol=1.e-8,period=10,
        policy='MGS and optimized DGMRES(40); unrestarted sDGMRES, sketch-select q=4; no TT compression.',
        timing='Online includes setup, reconstruction, host staging and all solver checks. Extra probes and post-verification excluded.')
    f=obj['files']
    def fix(k,src,dst):
        assert f[k].count(src)==1,(k,src)
        f[k]=f[k].replace(src,dst)
    k='compare_baselines.py'
    fix(k,"torch.cuda.get_device_name(device) != 'NVIDIA L4'","'A100' not in torch.cuda.get_device_name(device)")
    fix(k,'original 12^7 problem on L4','12^7 chain problem on A100')
    fix(k,'max_cycles=4,',"max_cycles=cfg['maxit'], max_directions=cfg['maxit'],")
    fix(k,"time_limit_seconds=1200.","time_limit_seconds=cfg['seconds']")
    k='baseline_pkg/solver.py'
    prev=digest(f[k].encode())
    target="    for cycle in range(cycles_limit if not converged else 0):"
    fix(k,target,target+"""
        mc=min(m,config['max_directions']-stats['total_correction_directions'])
        if mc<=0:
            status='iteration_limit'
            break""")
    fix(k,"for j0 in range(m+a):","for j0 in range(mc+a):")
    fix(k,"k = min(j, m)","k = min(j, mc)")
    fix(k,"check_now = model_stop or k == m or broken or timed_out","check_now = model_stop or k == mc or broken or timed_out")
    fix(k,"        if timed_out:\n            status = 'time_limit'","""        if timed_out or elapsed()>=time_limit:
            status = 'time_limit'
            break
        if stats['total_correction_directions']>=config['max_directions']:
            status='iteration_limit'""")
    fix('compare_baselines.py',prev,digest(f[k].encode()))
    k='fast_dgmres.py'
    target="    for c in range(config['max_cycles']):"
    fix(k,target,target+"""
        mc=min(m,config['max_directions']-directions)
        if mc<=0:
            status='iteration_limit'
            break""")
    fix(k,"for j in range(1,m+2):","for j in range(1,mc+2):")
    fix(k,"k = min(j,m)","k = min(j,mc)")
    fix(k,"or k == m or timed_out","or k == mc or timed_out")
    fix(k,"        if timed_out:\n            status = 'time_limit'","""        if timed_out or elapsed()>=config['time_limit_seconds']:
            status = 'time_limit'
            break
        if directions>=config['max_directions']:
            status='iteration_limit'""")
    k='full_sdgmres.py'
    fix(k,"    store = BasisStore(b, 6 if tiny else 58,limit)","""    capacity=6
    if not tiny:
        free,total=torch.cuda.mem_get_info(b.device)
        capacity=min(256,int((free-8*2**30)//(b.numel()*b.element_size())))
        if capacity<80: raise RuntimeError('Insufficient A100 memory')
        print('BASIS_RING',capacity,'rows',round(free/2**30,2),'GiB free',flush=True)
    store = BasisStore(b,capacity,limit)""")
    k='chain_runner.py'
    fix(k,"torch.cuda.get_device_name()!='NVIDIA L4'","'A100' not in torch.cuda.get_device_name()")
    fix(k,"NVIDIA L4 required","NVIDIA A100 required")
    fix(k,"    r.update(case=case,problem=p['metadata'],precheck=audit,", "    r.update(case=case,problem=p['metadata'],precheck=audit,maxit=cfg['maxit'],seconds_limit=cfg['seconds'],")
    for k,src in f.items():compile(src,k,'exec')
    return obj


PREVIEW = r"""
def draw_four300(runs):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, LogLocator
    import csv, math
    styles={'dgmres':('DGMRES(40), original','#454545','--','s'),
            'fast_dgmres':('DGMRES(40), optimized','#b3482b','-','.'),
            'sdgmres':('sDGMRES','#12669b',(0,(5,1.6)),'D'),
            'tt_sdgmres':('TT-sDGMRES','#168063','-.','^')}
    panels={'markov':'Interacting Markov chain','overflow':'Overflow queue'}
    assert len(runs)==8 and len({(r['case'],r['method']) for r in runs})==8
    points={}
    print('Case, method, directions, net_s, extra_s, true_relative_transformed_residual')
    for c in panels:
        group=[r for r in runs if r['case']==c]
        for key in ['operator_hash','rhs_hash']:
            assert len({r['problem'][key] for r in group})==1
        for r in group:
            assert 'A100' in r['env']['gpu'] and r['env']['dtype']=='torch.float64'
            assert abs(r['residual']-r['dense_check'])<5.e-10
            assert abs(r['online']+r['extra']-r['wall'])<.01
            done=0
            xy=[]
            for t in r['trace']:
                i=done+t['correction_dim'] if 'cycles' in r else t['step']
                if t['kind']=='solver_check': done=i
                xy.append((t['seconds'],i,t['residual']))
            assert i==r.get('correction_directions',r['steps']) and i<=300
            assert xy[0][1:]==(0,1.) and math.isclose(xy[-1][-1],r['residual'],rel_tol=1e-7)
            points[c,r['method']]=xy
            print(c,r['method'],i,round(r['online'],4),round(r['extra'],4),'%.7e'%r['residual'])
    with open('chains_measured.csv','w',newline='') as fh:
        w=csv.writer(fh)
        w.writerow(['case','method','seconds','directions','residual'])
        for (c,m),xy in points.items():
            w.writerows((c,m,*v) for v in xy)
    with plt.rc_context({'font.family':'serif','font.size':10,'axes.linewidth':.8,
                         'xtick.direction':'in','ytick.direction':'in','path.simplify':False}):
        for axis,xlabel,name in [(0,'Cumulative solve time (s)','time'),(1,'Correction directions','directions')]:
            fig,axs=plt.subplots(1,2,figsize=(9.2,4.75))
            fig.subplots_adjust(left=.096,right=.98,top=.76,bottom=.15,wspace=.24)
            for j,(ax,(c,title)) in enumerate(zip(axs,panels.items())):
                ax.set(yscale='log',xlabel=xlabel,title='('+chr(97+j)+') '+title)
                if not j: ax.set_ylabel('True relative transformed residual')
                for k,(m,(entry,color,ls,mrk)) in enumerate(styles.items()):
                    xy=points[c,m]
                    ax.plot([0]+[v[axis] for v in xy],[1.]+[v[2] for v in xy],
                            label=entry,color=color,ls=ls,lw=1.35,marker=mrk,ms=4.4,
                            mfc=color if mrk=='.' else 'white',mew=.85,zorder=4 if k==0 else 2,
                            markevery=sorted(set(list(range(3+k,len(xy),7))+[len(xy)])))
                ax.set_xlim(left=0)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=axis==1))
                ax.yaxis.set_major_locator(LogLocator(base=10,numticks=14))
                ax.grid(which='major',axis='y',lw=.4,ls=':',color='.7')
                ax.plot(0.,1.,'ko',ms=3.7,zorder=6,clip_on=False)
            fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=2)
            for ext in ('pdf','png'):
                fig.savefig('chains_'+name+'.'+ext,dpi=220)
            plt.show()
            plt.close(fig)
"""
def preview_source():
    # Only the checked TT measurements are carried into the standalone cell.
    fields=('case','method','problem','env','residual','dense_check','online','extra','wall','trace','steps')
    archived=[{k:r[k] for k in fields} for r in tt_records(NB.read_bytes())]
    return packed(archived)

def code():
    src=old.LAUNCHER.replace('run_chains','run_four300').replace("if gpu!='NVIDIA L4':","if 'A100' not in gpu:").replace('Required L4','Required A100').replace('CHAINS_FINISHED','FOUR300_FINISHED').replace("'--l4'","'--a100'")
    raw=packed(payload())
    sha=digest(zlib.decompress(base64.b64decode(raw)))
    src=src.replace("    failed=[]","    failed=[]\n    fresh=[]")
    src=src.replace("                        print(line,end='',flush=True)","""                        print(line,end='',flush=True)
                        if line.startswith('RESULT_CHAIN '):
                            _,c,m,h,tok=line.split()
                            buf=zlib.decompress(base64.b64decode(tok))
                            assert (c,m)==(case,method) and hashlib.sha256(buf).hexdigest()==h
                            fresh.append(json.loads(buf))""")
    src=src.replace("    print('FOUR300_FINISHED'", "    if not failed:\n        draw_four300(fresh+json.loads(zlib.decompress(base64.b64decode("+repr(preview_source())+"))))\n    print('FOUR300_FINISHED'")
    src+=PREVIEW+'\nrun_four300('+repr(raw)+','+repr(sha)+')\n'
    compile(src,CELL,'exec')
    return src

def tt_records(data):
    previous=ceiling.main.inspect(data)
    markov,=[r for r in previous if r['case']=='markov' and r['method']=='high']
    overflow,=ceiling.inspect(data)
    result=[]
    for r in (markov,overflow):
        assert r['steps']==300 and r['config']['seconds']==1000. and r['seed']==20261114
        assert r['env']['gpu']=='NVIDIA A100-SXM4-80GB'
        result.append(dict(r,source_method=r['method'],method='tt_sdgmres',session='archived_A100'))
    return result

def check():
    print(len(code()))
    assert len(tt_records(NB.read_bytes()))==2
    with tempfile.TemporaryDirectory() as tmp:
        emit(Path(tmp),payload('cpu'))
        subprocess.run([sys.executable,'-u','-B','-c',"""
from chain_runner import build, baseline, run_full, precheck,json
cfg=json.load(open('config.json'))
for case in ['markov','overflow']:
    p=build(case,6,4,'cpu')
    print(case,precheck(p))
    for method in ('dgmres','fast_dgmres','sdgmres'):
        cfg['maxit']=47
        cfg['seconds']=1000.
        r=run_full(p,cfg,True) if method=='sdgmres' else baseline(p,cfg,method,smoke=True)
        tr=r['trace']
        assert r['status']=='iteration_limit' and tr[-1]['kind']=='solver_check'
        assert r.get('correction_directions',r['steps'])==47 and abs(tr[-1]['residual']-r['dense_check'])<5.e-12
        if method!='sdgmres':
            assert [(t['cycle'],t['correction_dim']) for t in tr if t['kind']=='solver_check']==[(1,40),(2,7)]
            assert r['steps']==49
        print('PASS',case,method,'short final cycle / limit',r['steps'],r['residual'])
        cfg['seconds']=1.e-10
        r=run_full(p,cfg,True) if method=='sdgmres' else baseline(p,cfg,method,smoke=True)
        assert r['status']=='time_limit'
        print('PASS',case,method,'time limit')
"""],cwd=tmp,check=True)

def append():
    data=NB.read_bytes()
    tt_records(data)
    doc=json.loads(data)
    assert doc['cells'][-1]['metadata']['id']==ceiling.CELL
    doc['cells'].extend([dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=TITLE.splitlines(True)),
                         dict(cell_type='code',metadata=dict(id=CELL),source=code().splitlines(True),outputs=[],execution_count=None)])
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
        assert 'A100' in r['env']['gpu'] and r['env']['dtype']=='torch.float64'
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
        assert r['status'] in ['iteration_limit','time_limit','converged','breakdown']
        if r['status']=='iteration_limit':
            assert r.get('correction_directions',r['steps'])==300
        r.update(session='new_A100',source_sha256=sha)
        tr=r['trace']
        assert tr[0]['step']==0 and tr[0]['residual']==1.
        assert all(t['seconds']>=0 and math.isfinite(t['residual']) and t['residual']>0 for t in tr)
        assert all(u['step']<v['step'] and u['seconds']<v['seconds'] for u,v in zip(tr,tr[1:]))
        rec.append(r)
    if not partial:
        assert 'FOUR300_FINISHED []' in lines and len(rec)==6
        assert {(r['case'],r['method']) for r in rec}=={(c,m) for c in CASES for m in METHODS}
        rec.extend(tt_records(data))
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
                 host_basis_MiB=r.get('memory',{}).get('host_basis_bytes',0)/2**20)
        row.update(source_session=r['session'],source_method=r.get('source_method',r['method']),
                   steps_raw=r['steps'],basis_GiB=r['peak_basis_bytes']/2**30,
                   staging_seconds=r.get('memory',{}).get('transfer_and_staging_seconds'),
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

if __name__=='__main__' and '--export' in sys.argv: export(NB.read_bytes())


