"""Overflow L4 comparison at 12**7 with 30 corrections per restart.

python -B overflow_restart.py --check --prepare
Upload Overflow_Restart30_L4.ipynb to Colab and run all on one L4.
python -B overflow_restart.py --export PATH_TO_DOWNLOADED_NOTEBOOK
python -B plot_overflow_restart.py
"""
import argparse, base64, csv, hashlib, inspect, json, math, zlib
from pathlib import Path
import overflow_chan as orig

OUT=orig.OUT.parent/'overflow_restart_12pow7'
NB=OUT/'Overflow_Restart30_L4.ipynb'
ARMS=('sdgmres30','kr30','chan30')
HEADER=r"""## 七维溢出排队模型 · 三组重启实验

按顺序运行，只有实际设备为 **NVIDIA L4** 才会进入正式实验。$12^7$ 个状态，原始溢出率和右端。双精度，零初值，30 个修正方向一周期，每组最多 300 步或净求解 1000 秒。每 10 步和终止时复核 $\|A(b-Ax)\|_2/\|Ab\|_2$，要求它与相对草图残差都不超过 $10^{-8}$。

1. 全向量 sDGMRES(30)，与旧实验相同的两份 480 行 TTStack 草图、块秩 8、选择至多 4 个历史方向。
2. TT-sDGMRES(30)，480 行 KR 主草图，仅对最近一个向量作正交化。
3. TT-sDGMRES(30) 加 [Chan 自由队列预条件](https://raymondhonfu.github.io/paper/queue2.pdf#page=3)，其余同第二组。群逆通过 20 项指数和近似，保留实际使用的预条件方向，最后对完整链作常数校正。

两组 TT 的基秩上限 400，解秩上限 768，Chan 版给常数校正预留一阶。截断容差 $10^{-6}$，主草图在重启时保留。每周期以最新 TT 解为起点，丢弃旧的方向和最小二乘列，按原算子重新计算草图右端。仅给构基分支压缩重启残差。净时间计入重启、预条件、重构和必要的残差检查。额外诊断、终值校正和参考解核对分列。"""

def solve(p,cfg):
    seed=cfg['seeds'][0]
    use=cfg['strategy']=='chan30'
    b=p['b'];device=b.device
    if device.type=='cuda':
        torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    start=_stamp()
    offline=0.
    def elapsed():return _stamp()-start-offline
    act=p['action'];op=p['operator_cores'];m=cfg['restart']
    local=rounder(seed,cfg['rank_cap'])
    rr=rounder(seed+8111,cfg['rank_cap'])
    final=rounder(seed+1000003,cfg['solution_cap']-int(use))
    S=make_bounded_sketch('ttstack_r1',p['shape'],cfg['rows'],seed+31,max_workspace_bytes=64*1024**2)
    S.cores=tuple(t.to(device) for t in S.cores); S.metadata['device']=str(device)
    assert S.blocks==480 and S.block_rank==1
    def scol(v):return common._as_numpy(apply_operator_chain(S,op,v,2))
    ps=dict(seconds=0.,setup_seconds=0.,peak_rank=0)
    if use:
        t=_stamp()
        chan,prr,ps,stationary,one=chan_map(p,cfg['rank_cap'],seed)
        ps['setup_seconds']=_stamp()-t
    g=act(b);gn=stable_norm(g)
    sg0=common._as_numpy(S.apply(g));sgn=float(la.norm(sg0))
    setup=elapsed()
    trace=[dict(step=0,cycle=0,within=0,seconds=0.,residual=1.,sketch_residual=1.,kind='initial')]
    cycles=[];peakbytes=0;peakrank=0;peakx=0;selected=[];maxdefect=0.
    anchor=None;x=b.scaled(0.);status='iteration_limit';k=0;attempted=0;restart_seconds=0.
    while k<cfg['maxit']:
        if k and elapsed()>=cfg['seconds']:
            status='time_limit';break
        t0=_stamp();cycle=len(cycles)+1
        if not k:
            sg=sg0
            first=act(chan(b)) if use else g
        else:
            anchor=x
            # The least-squares RHS uses the actual previous iterate. It is
            # independent of the extra compression used only for the next seed.
            sg=sg0-scol(anchor)
            if cfg['device']=='cpu':
                direct=common._as_numpy(S.apply(act(rc)))
                assert la.norm(sg-direct)<1.e-9*sgn,(cycle,la.norm(sg-direct))
            if use:
                rc=rr.sum_round([rc,one],[1.,-float(core.ttn_inner(stationary,rc))],cfg['round_eps'])
                first=rr.round(act(chan(rc)),cfg['round_eps'])
            else:
                # Round the product with the original residual. Capping rc first
                # keeps the intermediate A product from exceeding GPU workspace.
                one=core.TTN([torch.ones((1,n,1),dtype=b.dtype,device=device) for n in b.shape])
                rc=rr.sum_round([rc,one],[1.,-float(core.ttn_inner(one,rc))/math.prod(b.shape)],cfg['round_eps'])
                first=rr.round(act(rc),cfg['round_eps'])
            del rc
        nf=stable_norm(first)
        if nf==0:
            status='basis_breakdown';break
        v=first.scaled(1./nf)
        if max(v.ranks)>cfg['rank_cap']:
            v=rr.round(v,cfg['round_eps']);v=v.scaled(1./stable_norm(v))
        del first
        if k:restart_seconds+=_stamp()-t0
        base_k=k;basis=[v];Z=[];columns=[]
        orth=RecentTTOrthogonalizer();timer=common._Timer()
        cycles.append(dict(cycle=cycle,base=k,initial_true=trace[-1]['residual'],
                           rhs_relative=float(la.norm(sg)/sgn),first_rank=max(v.ranks)))
        span=min(m,cfg['maxit']-base_k)
        for j in range(span):
            k=base_k+j+1;attempted=k
            z=chan(basis[j]) if use else basis[j]
            Z.append(z)
            columns.append(scol(z))
            W=np.column_stack(columns)
            y,_,ls_rank,svs=la.lstsq(W,sg,cond=None,check_finite=False,lapack_driver='gelsd')
            sk=float(la.norm(W@y-sg)/sgn)
            assert len(y)==len(Z)==len(basis)==j+1
            peakrank=max(peakrank,max(basis[j].ranks))
            store=8*(sum(t.storage for t in basis)+(sum(t.storage for t in Z) if use else 0))
            peakbytes=max(peakbytes,store)
            check=(k%cfg['period']==0 or j+1==span or sk<=cfg['tol'] or elapsed()>=cfg['seconds'])
            if check:
                xs=Z+([anchor] if anchor is not None else [])
                weights=y.tolist()+([1.] if anchor is not None else [])
                x=final.sum_round(xs,weights,cfg['solution_eps'])
                del xs
                peakx=max(peakx,max(x.ranks))
                rc=core.ttn_axpy(b,act(x),-1.,eps=None)
                rel=image_norm(op,rc)/gn
                assert math.isfinite(rel) and math.isfinite(sk)
                row=dict(step=k,cycle=cycle,within=j+1,seconds=elapsed(),residual=rel,
                      sketch_residual=sk,kind='restart' if j+1==span else 'check',
                      rank=peakrank,solution_rank=max(x.ranks),basis_bytes=store,
                      last_basis_rank=max(basis[-1].ranks),ls_rank=int(ls_rank),
                      forced_calls=local.stats['forced_calls'],final_forced_calls=final.stats['forced_calls'],
                      restart_forced=rr.stats['forced_calls'],chan_forced=prr.stats['forced_calls'] if use else 0,
                      chan_seconds=ps['setup_seconds']+ps['seconds'],restart_seconds=restart_seconds,
                      sv_ratio=float(svs[-1]/svs[0]) if svs[0] else 0.)
                trace.append(row)
                if j+1==span or k<=30 or k%60==0:
                    print('R30_CHECK',cfg['strategy'],k,format(rel,'.7g'),format(sk,'.4g'),
                          round(row['seconds'],3),row['last_basis_rank'],max(x.ranks),flush=True)
                if max(rel,sk)<=cfg['tol']:
                    status='converged';break
                if elapsed()>=cfg['seconds']:
                    status='time_limit';break
                if j+1==span:break
                del rc
            av=act(z)
            vi,wn=orth(av,basis,local,cfg['round_eps'],'pure_rr',timer)
            if vi is None:
                status='basis_breakdown';break
            info=orth.steps[-1]
            assert info['selected_indices']==[j]
            selected.append(k)
            if k%10==0:
                t=_stamp()
                f=exact_sum([av,basis[j],vi],[1.,-info['selected_coefficients'][0],-wn])
                maxdefect=max(maxdefect,stable_norm(f)/max(stable_norm(av),1e-300))
                del f
                offline+=_stamp()-t
            basis.append(vi);del av,vi
        cycles[-1].update(end=k)
        del Z,basis,z,v,columns
        if status!='iteration_limit':break
    online=elapsed()
    assert trace[-1]['step']==attempted and trace[-1]['step']>0
    trace[-1].update(seconds=online,kind='solver_check')
    peak=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0
    if use: ps['round_stats']=dict(prr.stats)
    stats=dict(chan=ps,setup_seconds=setup,online_seconds=online,offline_audit_seconds=offline,
               max_arnoldi_relative_defect=maxdefect,restart_seconds=restart_seconds,
               cycles=cycles,local_round_stats=dict(local.stats),final_round_stats=dict(final.stats),
               restart_round_stats=dict(rr.stats),orthogonalization_steps=selected,
               max_solution_rank=peakx,peak_basis_rank=peakrank)
    return dict(method='tt_sdgmres',strategy=cfg['strategy'],status=status,steps=attempted,online=online,
                extra=offline,wall=online+offline,peak_basis_bytes=peakbytes,peak_allocated_bytes=peak,
                peak_rank=peakrank,stats=stats,trace=trace,window=1,sketch='gaussian_rowwise_kr',
                preconditioner='Chan_II_free_generator_group_inverse' if use else None,
                residual=trace[-1]['residual'],sketch_residual=trace[-1]['sketch_residual']),x

def worker():
    cfg=json.loads((root/'config.json').read_text());device=cfg['device']
    small=device=='cpu'
    if not small: assert 'L4' in torch.cuda.get_device_name()
    warm=build('overflow',4,3,device)
    precheck(warm);check_mapping(warm,cfg['seeds'][0])
    wc=dict(cfg,n=4,d=3,N=64,maxit=6,restart=3,period=3)
    check,u=solve(warm,wc)
    def verify(p,x,r):
        op=p['A_operator'];norm=torch.linalg.vector_norm
        b=tt.to_dense(p['b'].cores);y=tt.to_dense(x.cores)
        rho=float(norm(op@(b-op@y))/norm(op@b))
        assert abs(rho-r['residual'])<5.e-10,(rho,r['residual'])
        return rho
    verify(warm,u,check)
    assert check['steps']==6 and len(check['stats']['cycles'])==2
    del check,u,warm
    gc.collect()
    if not small:torch.cuda.empty_cache()
    p=build('overflow',cfg['n'],cfg['d'],device)
    if not small:
        assert p['metadata']['operator_hash']==OP and p['metadata']['rhs_hash']==RHS
    audit=precheck(p)
    print('RESTART_START',cfg['strategy'],cfg['N'],cfg['restart'],cfg['rank_cap'],cfg['solution_cap'],flush=True)
    gc.collect()
    if not small:torch.cuda.empty_cache()
    r,x=solve(p,cfg)
    ti=_stamp();rho=verify(p,x,r)
    r.update(dense_check=rho,verification_seconds=_stamp()-ti,config=cfg,problem=p['metadata'],
             case='overflow',precheck=audit,env=dict(gpu='cpu' if small else torch.cuda.get_device_name(),
             torch=str(torch.__version__),cuda=torch.version.cuda,dtype=str(p['b'].dtype)))
    print('R30_SOLVED',cfg['strategy'],r['steps'],rho,r['online'],r['peak_allocated_bytes']/2**30,flush=True)
    if cfg['strategy']=='chan30':
        diag=precision_audit(p,x)
        assert diag['rank_centered']<=cfg['solution_cap'] and abs(rho-diag['centered_residual'])<5.e-10
        r.update(precision=diag,rel_error=diag['relative_error_centered'] if diag['reference_accepted'] else None,
                 seconds_with_center=r['online']+diag['center_seconds'])
    raw=json.dumps(r,allow_nan=False,separators=(',',':')).encode()
    print('R30_RECORD','overflow',cfg['strategy'],hashlib.sha256(raw).hexdigest(),base64.b64encode(zlib.compress(raw,9)).decode(),flush=True)

def build_tt(small,arm):
    obj=orig.prev.original_build(small)
    cfg=obj['config']
    cfg.update(rank_cap=12 if small else 400,solution_cap=16 if small else 768,
               restart=7 if small else 30,period=5 if small else 10,round_eps=1e-6,
               solution_eps=1e-6,strategy=arm)
    f=obj['files'];eng,=[k for k in f if k.endswith('/engine.py')]
    chan=inspect.getsource(orig.chan_map).replace('return apply,rr,stats','return apply,rr,stats,stationary,one')
    f[eng]=f[eng].split('def solve(p,cfg,arm,repeat,out):')[0]+chan+'\n'+inspect.getsource(solve)
    src=f['chain_runner.py'].split('def worker(case,strategy,gpu):')[0]
    src=src.split('def tensor(p,cfg):')[0]+src[src.index('def check_mapping('):]
    f['chain_runner.py']=src+'\n'+inspect.getsource(orig.prev.precision_audit)+f'\nOP={orig.base.OP!r}\nRHS={orig.base.RHS!r}\n'+inspect.getsource(worker)+'\nif __name__=="__main__": torch.inference_mode()(worker)()\n'
    for k,s in f.items():compile(s,k,'exec')
    return obj

def run_tt_restart(blob,sha):
    import base64,subprocess,sys,tempfile,zlib,hashlib,os,json
    from pathlib import Path
    raw=zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(raw).hexdigest()==sha
    obj=json.loads(raw)
    cfg=obj['config'];small=cfg['device']=='cpu'
    if not small:
        info=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).strip()
        print('DEVICE',info,flush=True)
        assert 'L4' in info and '\n' not in info
        assert (cfg['n'],cfg['d'],cfg['rank_cap'],cfg['solution_cap'],cfg['maxit'],cfg['restart'])==(12,7,400,768,300,30)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_THREADING_LAYER='SEQUENTIAL',PYTHONUTF8='1',PYTORCH_ALLOC_CONF='expandable_segments:True')
    if small:env['CUDA_VISIBLE_DEVICES']=''
    r=None
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for name,src in obj['files'].items():
            path=folder/name
            assert folder.resolve() in path.resolve().parents
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text(src,encoding='utf8')
        (folder/'config.json').write_text(json.dumps(cfg),encoding='utf8')
        with subprocess.Popen([sys.executable,'-B','-u','chain_runner.py'],cwd=tmp,env=env,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8') as proc:
            for line in proc.stdout:
                if not line.startswith('R30_RECORD '):print(line,end='',flush=True);continue
                _,case,arm,h,enc=line.split()
                buf=zlib.decompress(base64.b64decode(enc))
                assert hashlib.sha256(buf).hexdigest()==h and r is None
                r=json.loads(buf)
                if not small:print(line,end='',flush=True)
            assert proc.wait()==0 and r
    assert r['status'] in ('converged','iteration_limit','time_limit')
    cycles=r['stats']['cycles']
    assert all(cy['end']-cy['base']==cfg['restart'] for cy in cycles[:-1])
    assert all(t.get('within',0)<=cfg['restart'] for t in r['trace'])
    assert max(r['stats']['peak_basis_rank'],r['stats']['chan']['peak_rank'])<=cfg['rank_cap']
    assert r['stats']['max_solution_rank']<=cfg['solution_cap']
    if small:assert len(cycles)==3 and r['steps']==20
    print('R30_DONE',r['strategy'],r['env']['gpu'],r['steps'],len(cycles),r['residual'],r['online'],flush=True)

def source(arm,small):
    if arm=='sdgmres30':
        import overflow_restart_dense as dense
        return dense.code(small)
    raw=json.dumps(build_tt(small,arm),ensure_ascii=False,separators=(',',':')).encode()
    return inspect.getsource(run_tt_restart)+'\nrun_tt_restart('+repr(base64.b64encode(zlib.compress(raw,9)).decode())+','+repr(hashlib.sha256(raw).hexdigest())+')\n'

def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    cells=[dict(cell_type='markdown',metadata={'id':'restart-note'},source=HEADER.splitlines(True))]
    for arm in ARMS:
        src=source(arm,False)
        compile(src,arm,'exec')
        cells.append(dict(cell_type='code',metadata={'id':'restart-'+arm},source=src.splitlines(True),outputs=[],execution_count=None))
    doc=dict(nbformat=4,nbformat_minor=0,metadata=dict(accelerator='GPU',colab=dict(gpuType='L4',provenance=[]),
        kernelspec=dict(name='python3',display_name='Python 3')),cells=cells)
    if NB.exists():assert not any(c.get('outputs') for c in json.loads(NB.read_text(encoding='utf8'))['cells'])
    NB.write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding='utf8')
    print(NB)
def export(path):
    doc=json.loads(path.read_text(encoding='utf-8-sig'))
    cells=[c for c in doc['cells'] if c['cell_type']=='code']
    assert len(cells)==3
    records=[]
    for arm,c in zip(ARMS,cells):
        assert ''.join(c['source']).strip()==source(arm,False).strip()
        txt=''.join(''.join(o.get('text',[])) for o in c['outputs'])
        prefix='DENSE' if arm=='sdgmres30' else 'R30'
        line,=[x for x in txt.splitlines() if x.startswith(prefix+'_RECORD ')]
        _,case,name,h,enc=line.split()
        raw=zlib.decompress(base64.b64decode(enc))
        assert hashlib.sha256(raw).hexdigest()==h and prefix+'_DONE' in txt
        r=json.loads(raw);tr=r['trace']
        assert case=='overflow' and name==arm and 'L4' in r['env']['gpu']
        assert r['problem']['operator_hash']==orig.base.OP and r['problem']['rhs_hash']==orig.base.RHS
        assert r['steps']==tr[-1]['step']<=300 and abs(r['residual']-r['dense_check'])<5.e-10
        assert all(t['step']>s['step'] and t['seconds']>s['seconds'] for s,t in zip(tr,tr[1:]))
        records.append(r)
    for arm,r in zip(ARMS,records):
        (OUT/(arm+'.json')).write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
        best=min(r['trace'],key=lambda t:t['residual'])
        print(arm,r['status'],r['steps'],r['online'],r['residual'],best['step'],best['residual'])
    items=[]
    for arm,r in zip(ARMS,records):
        tr=r['trace']; cfg=r['config']
        assert cfg['restart']==30 and cfg['maxit']==300 and cfg['seconds']==1000.
        assert tr[0]['step']==0 and tr[0]['residual']==1. and tr[0]['seconds']==0.
        for t in tr[1:]:
            assert t['cycle']==(t['step']-1)//30+1 and t.get('within',t.get('correction_dim'))==(t['step']-1)%30+1
        assert all(any(t['step']==k for t in tr) for k in range(30,r['steps']+1,30))
        if arm=='sdgmres30':
            assert r['selection']['q']==4 and not r['memory']['loaded_rows']
        else:
            assert cfg['rank_cap']==400 and cfg['solution_cap']==768 and r['window']==1
            assert all(t['rank']<=400 and t['solution_rank']<=768 for t in tr[1:])
        best=min(tr,key=lambda t:t['residual'])
        row=dict(method=arm,gpu=r['env']['gpu'],status=r['status'],cycles=tr[-1]['cycle'],
                 steps=r['steps'],net_seconds=r['online'],residual=r['residual'],
                 dense_check=r['dense_check'],sketch_residual=r['sketch_residual'],
                 best_step=best['step'],best_seconds=best['seconds'],best_residual=best['residual'],
                 peak_basis_MiB=r['peak_basis_bytes']/2**20,peak_gpu_MiB=r['peak_allocated_bytes']/2**20,
                 center_seconds=r.get('precision',{}).get('center_seconds'),with_center=r.get('seconds_with_center'))
        for j in range(2,9):
            first=next((t for t in tr if t['residual']<=10.**(-j)),{})
            row[f'step_1e-{j}']=first.get('step')
            row[f'seconds_1e-{j}']=first.get('seconds')
        items.append(row)
    with (OUT/'summary.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
    with (OUT/'trace.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        cols=['method','step','seconds','residual']+sorted(set().union(*(t.keys() for r in records for t in r['trace']))-{'method','step','seconds','residual'})
        writer=csv.DictWriter(fp,fieldnames=cols);writer.writeheader()
        for arm,r in zip(ARMS,records):
            for t in r['trace']:writer.writerow(dict(t,method=arm))
    NB.write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding='utf8')
if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--check',action='store_true')
    pa.add_argument('--prepare',action='store_true')
    pa.add_argument('--export',type=Path)
    args=pa.parse_args()
    if args.check:
        for arm in ARMS[1:]:exec(source(arm,True),{})
    if args.prepare:prepare()
    if args.export:export(args.export)
