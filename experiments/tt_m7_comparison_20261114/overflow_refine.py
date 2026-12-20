"""Ablate solution TT recompression and outer refinement for the overflow case.
Run --check on toy grids, --prepare to build Colab, --export NOTEBOOK to verify.
The generated GPU jobs share the Chan solver in overflow_restart.py.
"""
import argparse, base64, csv, hashlib, inspect, json, math, zlib
from pathlib import Path
import overflow_restart as prior

OUT=prior.OUT.parent/'overflow_refine_12pow7'
NB=OUT/'Overflow_Refine_L4.ipynb'
ARMS={'sol8':1e-8,'sol10':1e-10,'sol12':1e-12,'ir12':1e-12}
HEADER=r"""## 七维溢出排队模型 · 解重构精度与外层迭代修正

正式实验用 NVIDIA L4、FP64、$12^7$ 个状态。按顺序独立运行下列四组，基础组取前一次 L4 实验的 chan30.json。零初值，每周期最多 30 个方向，总计最多 300 步或净求解时间 1000 秒。沿用 Chan 自由队列右预条件、固定 480 行按行 KR 草图、窗口 1、基秩上限 400、解秩上限 768（常数校正预留一阶）。构基与预条件截断容差均为 $10^{-6}$。

前三组沿用原来的整体重构，解重构容差依次为 $10^{-8},10^{-10},10^{-12}$。第四组先将本轮修正单独按 $10^{-6}$ 压缩，再与本轮起点按 $10^{-12}$ 合并。若候选解未优于当前周期起点，额外按 $10^{-10}$ 重算一次修正量，保留更好的候选解。各周期内的小问题相对于同一个起点构造。每次检测只保留真实残差更小的解，周期结束后以保留解重新构基。

每 10 步、周期末、草图估计达标或时间用尽时检查。用 $\|A(b-Ax)\|_2/\|Ab\|_2$ 和相对草图小问题残差同时达到 $10^{-8}$ 判停。构基、预条件、重启、解重构、候选比较与必要的残差检查计时。额外诊断、终值复核、常数校正及独立参考解另计。输出同时保留原始候选值、实际保留解和重构前后的草图残差。"""

def edit(s,a,b):
    if s.count(a)!=1:raise ValueError((a,s.count(a)))
    return s.replace(a,b)

# For a saturated natural rank, QR of the *exact* range avoids
# ill-conditioning from a square random test at very tight tolerances.
# This changes neither the user cap nor the ordinary randomized path.
SAFE_RANGE="""if not getattr(self,'exact_natural',False):
                            raise RandomRoundFailure(f'KRP validation failed at natural rank {cap} on split {k}: {estimate} > {threshold}')
                        if not (math.isfinite(estimate) and threshold > 0.):
                            raise RandomRoundFailure('invalid estimate on natural split')
                        self.stats['natural_qr']=self.stats.get('natural_qr',0)+1
                        if z.shape[0]==cap:
                            q=torch.eye(cap,dtype=z.dtype,device=z.device)
                        elif z.shape[1]==cap:
                            q=torch.linalg.qr(z,mode='reduced').Q
                        else:
                            assert math.prod(shape[k+1:])==cap
                            right=[]
                            for term in xs:
                                tail=term.cores[-1].squeeze(-1)
                                for h in reversed(term.cores[k+1:-1]):
                                    tail=(h.reshape(-1,h.shape[2])@tail).reshape(h.shape[0],-1)
                                right.append(tail)
                            q=torch.linalg.qr(z@torch.cat(right,dim=0),mode='reduced').Q
                            del right,tail
                        estimate=float(torch.linalg.vector_norm(checks-q@(q.T@checks)))
                        if not math.isfinite(estimate):raise RandomRoundFailure('nonfinite natural QR')
                        self.stats['natural_over_tol']=self.stats.get('natural_over_tol',0)+int(estimate>threshold)
                        break"""

def candidate(b,act,op,gn,final,delta,Z,y,anchor,cfg,ceps):
    if delta is None:
        xs=Z+([anchor] if anchor is not None else [])
        weights=y.tolist()+([1.] if anchor is not None else [])
        x=final.sum_round(xs,weights,cfg['solution_eps'])
        dr=0
    else:
        dx=delta.sum_round(Z,y.tolist(),ceps)
        dr=max(dx.ranks)
        x=dx if anchor is None else final.sum_round([anchor,dx],[1.,1.],cfg['solution_eps'])
    rc=core.ttn_axpy(b,act(x),-1.,eps=None)
    rho=image_norm(op,rc)/gn
    assert math.isfinite(rho)
    return x,rc,rho,dr

# Use streamed full-vector arithmetic only as a diagnostic after a cycle.
# Do not assemble the large unrounded TT sum, or an explicit A^2 tensor.
def direct_before(p,anchor,Z,y):
    from compare_baselines import tt
    op=p['A_operator']
    b=tt.to_dense(p['b'].cores)
    x=torch.zeros_like(b) if anchor is None else tt.to_dense(anchor.cores).clone()
    for z,alpha in zip(Z,y):
        x.add_(tt.to_dense(z.cores),alpha=float(alpha))
    norm=torch.linalg.vector_norm
    return float(norm(op@(b-op@x))/norm(op@b))

CHECK="""                cand,cr,rho,dr=candidate(b,act,op,gn,final,delta,Z,y,anchor,cfg,1.e-6)
                rho0=rho;retry=None;correction_eps=1.e-6 if ir else None
                peakx=max(peakx,max(cand.ranks))
                if ir and rho>=cycles[-1]['initial_true'] and elapsed()<cfg['seconds']:
                    trial,trc,retry,trank=candidate(b,act,op,gn,final,delta,Z,y,anchor,cfg,1.e-10)
                    peakx=max(peakx,max(trial.ranks))
                    if retry<rho:
                        cand,cr,rho,dr=trial,trc,retry,trank
                        correction_eps=1.e-10
                    del trial,trc
                accepted=not ir or rho<incumbent
                if accepted:
                    x=cand;incumbent=rho;incstep=k;incsk=sk
                rel=incumbent
                if accepted:
                    rc=cr
                elif j+1==span or elapsed()>=cfg['seconds']:
                    rc=core.ttn_axpy(b,act(x),-1.,eps=None)
                else:
                    rc=None
                assert math.isfinite(rel) and math.isfinite(sk)
                tdiag=_stamp()
                applied=sg0-scol(cand)
                post=float(la.norm(applied)/sgn)
                gap=float(la.norm(applied-(sg-W@y))/sgn)
                if accepted: incpost=post
                pre=None
                if j+1==span or (accepted and max(rel,sk)<=cfg['tol']):
                    pre=direct_before(p,anchor,Z,y)
                offline+=_stamp()-tdiag
                row=dict(step=k,cycle=cycle,within=j+1,seconds=elapsed(),residual=rel,
                      initial_candidate=rho0,retry_candidate=retry,candidate_residual=rho,
                      correction_eps=correction_eps,correction_rank=dr,candidate_rank=max(cand.ranks),
                      accepted=accepted,selected_step=incstep,model_before=sk,model_after=post,
                      true_before=pre,relative_sketch_change=gap,retained_sketch=incpost,"""

def build(small,arm):
    obj=prior.build_tt(small,'chan30')
    cfg=obj['config']
    cfg.update(strategy=arm,solution_eps=ARMS[arm],refinement=arm=='ir12')
    f=obj['files']
    rnd,=[k for k in f if k.endswith('/random_round.py')]
    f[rnd]=edit(f[rnd],"raise RandomRoundFailure(f'KRP validation failed at natural rank {cap} on split {k}: {estimate} > {threshold}')",SAFE_RANGE)
    eng,=[k for k in f if k.endswith('/engine.py')]
    src=f[eng]
    src=edit(src,"use=cfg['strategy']=='chan30'","use=True;ir=cfg['refinement']")
    src=edit(src,'    S=make_bounded_sketch(\'ttstack_r1\',p[\'shape\'],cfg[\'rows\'],seed+31,max_workspace_bytes=64*1024**2)',"""    final.exact_natural=True
    delta=rounder(seed+410137,cfg['solution_cap']-1) if ir else None
    if ir:delta.exact_natural=True
    incumbent=incsk=incpost=1.;incstep=0
    S=make_bounded_sketch('ttstack_r1',p['shape'],cfg['rows'],seed+31,max_workspace_bytes=64*1024**2)""")
    start=src.index('                xs=Z+([anchor]')
    end=src.index("                      sketch_residual=sk,kind=",start)
    src=src[:start]+CHECK+'\n'+src[end:]
    src=edit(src,'sketch_residual=sk,kind=', 'sketch_residual=incsk,kind=')
    src=edit(src,"                if j+1==span or k<=30 or k%60==0:", """                del cand,cr
                if j+1==span or k<=30 or k%10==0 or max(rel,incsk)<=cfg['tol']:""")
    src=edit(src,"                if max(rel,sk)<=cfg['tol']:","                if max(rel,incsk)<=cfg['tol']:")
    src=edit(src,"    if use: ps['round_stats']=dict(prr.stats)","    if use: ps['round_stats']=dict(prr.stats)")
    src=edit(src,'    stats=dict(chan=ps,setup_seconds=setup,',"""    stats=dict(chan=ps,correction_round_stats=dict(delta.stats) if ir else None,setup_seconds=setup,""")
    f[eng]=src+'\n'+inspect.getsource(candidate)+'\n'+inspect.getsource(direct_before)
    f['chain_runner.py']=edit(f['chain_runner.py'],"    if cfg['strategy']=='chan30':","    if cfg['strategy'] in ('sol8','sol10','sol12','ir12'):")
    for k,s in f.items():compile(s,k,'exec')
    return obj

def source(arm,small):
    raw=json.dumps(build(small,arm),ensure_ascii=False,separators=(',',':')).encode()
    return inspect.getsource(prior.run_tt_restart)+'\nrun_tt_restart('+repr(base64.b64encode(zlib.compress(raw,9)).decode())+','+repr(hashlib.sha256(raw).hexdigest())+')\n'

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    cells=[dict(cell_type='markdown',metadata={'id':'refinement-note'},source=HEADER.splitlines(True))]
    for arm in ARMS:
        src=source(arm,False)
        compile(src,arm,'exec')
        cells.append(dict(cell_type='code',metadata={'id':'refine-'+arm},source=src.splitlines(True),outputs=[],execution_count=None))
    doc=dict(nbformat=4,nbformat_minor=0,metadata=dict(accelerator='GPU',colab=dict(gpuType='L4',provenance=[]),
        kernelspec=dict(name='python3',display_name='Python 3')),cells=cells)
    if NB.exists():assert not any(c.get('outputs') for c in json.loads(NB.read_text(encoding='utf8'))['cells'])
    NB.write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding='utf8')
    print(NB)

def verify(arm,r,baseline):
    cfg=r['config'];tr=r['trace'];stats=r['stats'];pr=r['precision']
    assert (r['strategy'],r['method'],r['case'])==(arm,'tt_sdgmres','overflow')
    assert 'L4' in r['env']['gpu'] and r['env']['dtype']==baseline['env']['dtype']
    for key in ('operator_hash','rhs_hash','index','N','shape'):
        assert r['problem'][key]==baseline['problem'][key]
    assert cfg['solution_eps']==ARMS[arm] and cfg['refinement']==(arm=='ir12')
    for k in ('n','d','N','rank_cap','rows','problem_seed','seeds','maxit','seconds','tol','restart','period','solution_cap','round_eps'):
        assert cfg[k]==baseline['config'][k],k
    assert r['preconditioner']==baseline['preconditioner'] and r['sketch']==baseline['sketch'] and r['window']==1
    assert r['status'] in ('converged','time_limit','iteration_limit')
    assert r['steps']==tr[-1]['step']<=cfg['maxit'] and tr[-1]['residual']==r['residual']
    assert tr[-1]['seconds']==r['online'] and tr[0]['seconds']==tr[0]['step']==0 and tr[0]['residual']==1.
    assert max(stats['peak_basis_rank'],stats['chan']['peak_rank'])<=400
    assert stats['max_solution_rank']<=767 and pr['rank_centered']<=768
    assert abs(r['dense_check']-r['residual'])<5e-10 and abs(pr['centered_residual']-r['dense_check'])<5e-10
    assert (r['status']=='converged')==(max(r['residual'],r['sketch_residual'])<=cfg['tol'])
    if r['status']=='iteration_limit': assert r['steps']==300
    if r['status']=='time_limit':assert r['online']>=cfg['seconds']
    seen={0:tr[0]}
    for prev,t in zip(tr,tr[1:]):
        assert prev['step']<t['step'] and prev['seconds']<t['seconds']
        assert t['cycle']==(t['step']-1)//30+1 and t['within']==(t['step']-1)%30+1
        assert t['solution_rank']<=767 and t['rank']<=400
        if t['within']==30:assert t['true_before'] is not None
        if arm=='ir12':
            assert t['residual']==min(t['candidate_residual'],prev['residual'])
        else:
            assert t['accepted'] and t['retry_candidate'] is None
        seen[t['step']]=t
        assert seen[t['selected_step']]['residual']==t['residual']
    for cycle in stats['cycles'][1:]:
        prev=seen[cycle['base']]
        assert prev['within']==30 and cycle['initial_true']==prev['residual']
        assert abs(cycle['rhs_relative']-prev['retained_sketch'])<1.e-10
    return r

def export(path,partial=False):
    doc=json.loads(path.read_text(encoding='utf-8-sig'))
    cells=[c for c in doc['cells'] if c['cell_type']=='code']
    assert len(cells)==len(ARMS)
    baseline=json.loads((prior.OUT/'chan30.json').read_text(encoding='utf8'))
    runs={'chan30':baseline}
    for arm,c in zip(ARMS,cells):
        assert ''.join(c['source']).strip()==source(arm,False).strip(),arm
        txt=''.join(''.join(o.get('text',[])) for o in c.get('outputs',[]))
        if partial and 'R30_DONE '+arm not in txt:continue
        assert not any(o.get('output_type')=='error' for o in c['outputs'])
        assert 'R30_DONE '+arm+' NVIDIA L4' in txt
        line,=[x for x in txt.splitlines() if x.startswith('R30_RECORD ')]
        _,case,name,h,enc=line.split()
        raw=zlib.decompress(base64.b64decode(enc))
        assert case=='overflow' and name==arm and hashlib.sha256(raw).hexdigest()==h
        runs[arm]=verify(arm,json.loads(raw),baseline)
    for arm,r in list(runs.items())[1:]:
        (OUT/(arm+'.json')).write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    rows=[];series=[]
    for arm,r in runs.items():
        s=r['stats'];trace=r['trace'];pr=r['precision'];f=s['final_round_stats']
        corr=s.get('correction_round_stats') or {}
        best=min(trace,key=lambda t:t['residual'])
        row=dict(arm=arm,eps=r['config']['solution_eps'],gpu=r['env']['gpu'],status=r['status'],steps=r['steps'],
                 cycles=len(s['cycles']),net_s=r['online'],residual=r['residual'],dense_check=r['dense_check'],
                 model_rel=r['sketch_residual'],best_rho=best['residual'],first_best_step=best['step'],
                 best_s=best['seconds'],center_s=pr['center_seconds'],net_with_center_s=r['seconds_with_center'],
                 rel_error_centered=r['rel_error'],reference_s=pr['reference_seconds'],reference_rho=pr['ref_residual'],
                 ref_accepted=pr['reference_accepted'],extra_s=r['extra'],verify_s=r['verification_seconds'],
                 basis_GiB=r['peak_basis_bytes']/2**30,gpu_GiB=r['peak_allocated_bytes']/2**30,
                 basis_rank=s['peak_basis_rank'],max_x_rank=s['max_solution_rank'],last_centered_rank=pr['rank_centered'],
                 update_forced=f['forced_calls'],update_count=f['calls'],update_seconds=f['seconds'],
                 correction_forced=corr.get('forced_calls',0),correction_count=corr.get('calls',0),correction_s=corr.get('seconds',0.),
                 qr_fallback=f.get('natural_qr',0)+corr.get('natural_qr',0),
                 qr_over_tol=f.get('natural_over_tol',0)+corr.get('natural_over_tol',0),
                 rejected=sum(not t.get('accepted',True) for t in trace),retried=sum(t.get('retry_candidate') is not None for t in trace))
        for j in range(3,9):
            first=next((t for t in trace if t['residual']<=10.**-j),{})
            row[f'step_1e-{j}']=first.get('step')
            row[f'sec_1e-{j}']=first.get('seconds')
        rows.append(row)
        for t in trace:
            series.append(dict(arm=arm,**t))
        print(arm,r['status'],r['steps'],r['residual'],r['online'],best['step'],best['residual'],r['rel_error'])
    for fname,data in [('summary.csv',rows),('trace.csv',series)]:
        with (OUT/fname).open('w',newline='',encoding='utf-8-sig') as fp:
            wr=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for item in data for k in item)))
            wr.writeheader();wr.writerows(data)
    if not partial:
        assert len(runs)==5
        NB.write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--export',type=Path)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    if a.check:
        for arm in ARMS:exec(source(arm,True),{})
    if a.prepare:prepare()
    if a.export:export(a.export,a.partial)
