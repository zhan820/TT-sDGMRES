"""Neumann 12^7, three matched sketch variants. See HEADER for the run protocol."""
import argparse, base64, inspect, json, re, zlib, zipfile
from pathlib import Path
import neumann_pair as pair
from neumann_pair import NB, change, digest, packed, save, fs

CELL='neumann-krp-vs-ttstack'
OUT=pair.OUT.parent/'neumann_sketches_12pow7'
HEADER=r"""## Neumann–Poisson，比较全向量 sDGMRES 及两种 TT 草图

只运行下一单元，在同一张 GPU 上顺序求解。沿用上次 $12^7$ 问题与中心高斯右端。
FP64、零初值、不重启，最多 300 步或 1000 秒，停止容差 $10^{-8}$。
每 10 步、草图残差达标或达到上限时重构解，草图与真实相对变换残差都达标才停止。

- sdgmres16 为全向量 sDGMRES，使用正交 TTStack。
- krp16 为 TT-sDGMRES，主、辅助草图都用按行高斯 Khatri–Rao 积。每行是七个独立高斯向量的 Kronecker 积除以 $\sqrt{480}$。
- two16 为 TT-sDGMRES，主、辅助草图均用 60 个独立块、块秩 8 的正交 TTStack。

三种方法的主、辅助草图均为 480 行，按同一规则抽取至多 16 列再选至多 4 列。两种 TT 方法均用历史秩预测的随机截断，容差 $10^{-8}$、秩上限 200。
净时间包括建基、草图、截断、重构与必要的停止检验。计时结束后用保存的系数和基复算其余各步的残差，不改变在线流程。补算、谱解核对及预热不计入净时间。
"""

def payload(small=False):
    obj=pair.payload(small)
    c,f=obj['config'],obj['files']
    c.update(arms=['sdgmres16','krp16','two16'])
    w,s,d='suite_worker.py','suite_solver.py','pair_full.py'
    change(f,w,"            dense(warm,dict(base,strategy='dgmres'))",
                "            tensor(warm,dict(base,strategy='krp16'),build_projection)")
    change(f,w,"        audit=precheck(p)", """        audit=precheck(p)
        from check_kr import audit_kr
        audit.update(audit_kr(dev,job['seed']))""")
    f['check_kr.py']=inspect.getsource(audit_kr)
    change(f,w,"                verify(p,r)", """                verify(p,r)
                r['sketch_type']='gaussian_krp' if name=='krp16' else 'orthogonal_ttstack_r8'
                r['points']=sorted(r['trace']+r.pop('extra_trace'),key=lambda t:t['step'])""")
    change(f,s,'    arm = settings(strategy)',"    arm = settings('two16' if strategy=='krp16' else strategy)")
    change(f,s,"make_bounded_sketch('otts_r8', p['shape'], 480, seed + offset,",
                "make_bounded_sketch('ttstack_r1' if strategy=='krp16' else 'otts_r8', p['shape'], 480, seed + offset,")
    change(f,s,"        trim_map(m, rows)","        assert m.rows==rows==480")
    # Preserve measured online checks. Reconstruct all other iterates AFTER stopping.
    # Only the reconstruction RNG and rank predictor are needed to replay a prefix.
    change(f,s,'    columns = []',"""    columns = []
    replay=[]
    saved=None
    def snapshot():
        return (final.generator.get_state() if final.generator is not None else None,
                dict(final.previous))""")
    change(f,s,"            actual = checkpoint(k, 'solver_check')",
                "            actual = checkpoint(k, 'solver_check')\n            saved=None")
    change(f,s,"                status = 'converged'\n                break\n        if elapsed() >= seconds:",
           """                status = 'converged'
                break
        else:
            if saved is None:
                saved=snapshot()
            replay.append((k,elapsed(),sk,y.copy(),saved))
        if elapsed() >= seconds:""")
    change(f,s,"    return dict(method='tt_sdgmres', strategy=strategy,",
           """    extra_trace=[]
    audit_clock=_stamp()
    known={t['step'] for t in trace}
    for it,ts,estimate,coeffs,(state,previous) in replay:
        if it in known:
            continue
        rr=factory(seed+1000003,cap)
        rr.stats.update(forced_splits=0,forced_calls=0,at_limit_calls=0)
        rr.previous=dict(previous)
        if state is not None:
            rr.generator=torch.Generator(device=original['b'].device)
            rr.generator.set_state(state)
        z=rr.sum_round(basis[:it],coeffs.tolist(),solution_eps)
        val=true_residual(original,z,original_gn)
        extra_trace.append(dict(step=it,seconds=ts,sketch_residual=estimate,
                                residual=val,kind='offline',solution_rank=max(z.ranks)))
    audit_s=_stamp()-audit_clock
    return dict(method='tt_sdgmres', strategy=strategy,extra_trace=extra_trace,audit_s=audit_s,""")
    change(f,d,'assert len(y)==len(self.items)','assert 0<len(y)<=len(self.items)')
    change(f,d,'        for i,B in self.entries:', '        for i,B in self.entries:\n            if i>=len(y): break')
    change(f,d,'    columns=[]','    replay=[]\n    columns=[]')
    change(f,d,"                status='converged'\n                break\n        if _stamp()-start>=cfg['seconds']:",
                """                status='converged'
                break
        else:
            replay.append((k,_stamp()-start,sk,y.copy()))
        if _stamp()-start>=cfg['seconds']:""")
    change(f,d,'    return dict(status=status,steps=k,online=online,',"""    audit_clock=_stamp()
    known={t['step'] for t in trace}
    extra_trace=[]
    for it,ts,estimate,coeffs in replay:
        if it in known: continue
        z=store.reconstruct(coeffs)
        val=float(norm(apply(b-apply(z))))/gn
        extra_trace.append(dict(step=it,seconds=ts,residual=val,sketch_residual=estimate,kind='offline'))
        del z
    audit_s=_stamp()-audit_clock
    return dict(status=status,steps=k,online=online,extra_trace=extra_trace,audit_s=audit_s,""")
    for key,text in f.items():
        compile(text,key,'exec')
    return obj


def audit_kr(dev,seed):
    import torch, math
    from engine import make_bounded_sketch,apply_operator_chain
    from suite_models import _dense,build,power_mpo
    small=build('poisson',5,3,dev)
    b=small['b']
    checks={}
    for offset in [31,59]:
        m=make_bounded_sketch('ttstack_r1',small['shape'],480,seed+offset)
        ref=make_bounded_sketch('kr',small['shape'],480,seed+offset)
        assert all(torch.equal(c[:,0,:,0],q) for c,q in zip(m.cores,ref.factors))
        assert m.scale==ref.scale and m.blocks==480
        design=torch.einsum('si,sj,sk->sijk',*ref.factors).reshape(480,-1).to(dev)/math.sqrt(480)
        m.cores=tuple(t.to(dev) for t in m.cores)
        op=small['A_operator']
        norm=torch.linalg.vector_norm
        for idx,(u,y) in enumerate([(m.apply(b),_dense(b)),
                (apply_operator_chain(m,power_mpo(small['local'],2),b,1),op@(op@_dense(b)))]):
            v=design@y
            e=float(norm(u-v)/norm(v))
            assert e<1.e-11,e
            checks['kr_%s_%s'%(offset,idx)]=e
    return checks


def validate(records,small):
    import math
    runs={r['method']:r for r in records}
    assert len(records)==3 and set(runs)=={'sdgmres16','krp16','two16'}
    a,k,b=(runs[x] for x in ('sdgmres16','krp16','two16'))
    for key in ['operator_hash','rhs_hash']:
        assert len({r['problem'][key] for r in records})==1
    assert len({r['env']['gpu'] for r in records})==1
    assert a['map_hashes']==b['map_hashes'] and all(i!=j for i,j in zip(k['map_hashes'],a['map_hashes']))
    assert max(a['map_checks'])<1.e-11
    for r in records:
        c=r['config']
        assert c['N']==(7**4 if small else 12**7) and c['restart'] is None
        assert c['round_eps']==c['solution_eps']==1.e-8 and r['candidate_size']==16
        assert r['main_rows']==r['aux_rows']==480 and r['reference_check']<1.e-11
        assert all(len(cols)<=4 for cols in r['stats']['selected_indices'])
        pts=r['points']
        assert [p['step'] for p in pts]==list(range(r['steps']+1))
        assert all(t['seconds']<u['seconds'] for t,u in zip(pts,pts[1:]))
        assert all(math.isfinite(t['residual']) and t['residual']>0 for t in pts)
        assert pts[0]['seconds']==0 and pts[0]['residual']==1 and pts[-1]['seconds']==r['online']
        assert pts[-1]['residual']==r['residual'] and pts[-1]['kind']!='offline'
        assert abs(r['residual']-r['dense_check'])<max(2.e-10,r['dense_check']*1.e-5)
        if r['status']=='converged':
            assert max(r['residual'],r['dense_check'],r['sketch_residual'])<=c['tol']
        print('SKETCH_RESULT',r['method'],r['status'],r['steps'],'%.5fs'%r['online'],
              'res=%.5e'%r['dense_check'],'err=%.5e'%r['rel_error'],
              'basis=%.4f MiB'%(r['peak_basis_bytes']/2**20),'offline=%.4fs'%r['audit_s'],flush=True)
    draws=[r['stats']['candidate_indices'] for r in records]
    m=min(map(len,draws))
    assert m>16 and all(x[:m]==draws[0][:m] for x in draws)
    print('SKETCH_VERIFIED',a['env']['gpu'],m,'common candidate draws',flush=True)


def source(small=False):
    blob=packed(payload(small))
    sha=digest(zlib.decompress(base64.b64decode(blob)))
    body=inspect.getsource(fs.launch)
    if small:
        body=body.replace("print(line,end='',flush=True)","if not line.startswith('SUITE_RECORD '): print(line,end='',flush=True)")
    body+='\n'+inspect.getsource(validate)
    body+='\nsketch_records=launch('+repr(blob)+','+repr(sha)+')\nvalidate(sketch_records,'+repr(small)+')\n'
    compile(body,CELL,'exec')
    return body


def prepare():
    old=NB.read_bytes()
    nb=json.loads(old)
    cells=nb['cells']
    if cells[-1]['metadata']['id']==CELL:
        assert not cells[-1]['outputs'] and cells[-2]['metadata']['id']==CELL+'-header'
        cells=cells[:-2]
    assert cells[-1]['metadata']['id']==pair.CELL
    nb['cells']=cells+[dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=HEADER.splitlines(True)),
                       dict(cell_type='code',metadata=dict(id=CELL),source=source().splitlines(True),
                            outputs=[],execution_count=None)]
    raw=json.dumps(nb,ensure_ascii=False,indent=1).encode()
    save(raw,old)
    print(len(nb['cells']),digest(raw))


def export(path):
    old=NB.read_bytes()
    raw=path.read_bytes()
    nb=json.loads(raw)
    prior=json.loads(old)['cells']
    assert len(nb['cells'])==len(prior)
    for a,b in zip(prior,nb['cells']):
        assert a['metadata']['id']==b['metadata']['id']
        assert ''.join(a['source']).strip()==''.join(b['source']).strip(),a['metadata']['id']
    cell=nb['cells'][-1]
    assert cell['metadata']['id']==CELL and ''.join(cell['source']).strip()==source().strip()
    logs=''.join(''.join(o.get('text',[])) for o in cell['outputs'])
    records=[]
    for case,method,h,b in re.findall(r'SUITE_RECORD (\w+) (\w+) ([0-9a-f]{64}) ([A-Za-z0-9+/=]+)',logs):
        data=zlib.decompress(base64.b64decode(b))
        assert digest(data)==h
        r=json.loads(data)
        assert r['method']==method and r['case']==case
        records.append(r)
    validate(records,False)
    assert 'SKETCH_VERIFIED' in logs
    if old!=raw:
        save(raw,old)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'records.json').write_text(json.dumps(records,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def package():
    from plot_neumann_sketches import load_dgmres
    baseline = load_dgmres(OUT)
    with zipfile.ZipFile(OUT/'neumann_sketches.zip','w',zipfile.ZIP_DEFLATED) as z:
        if not (OUT/'dgmres.json').exists():
            z.writestr('dgmres.json',json.dumps(baseline,ensure_ascii=False,indent=2))
        for fn in OUT.iterdir():
            if fn.suffix in ('.json','.pdf','.csv','.png','.md','.tex'):
                z.write(fn,fn.name)
        z.write(Path(__file__).with_name('plot_neumann_sketches.py'),'plot_neumann_sketches.py')
        z.writestr('run_sketches.py',source())
        job=payload()
        z.writestr('sources/config.json',json.dumps(job['config'],indent=2))
        for n,t in job['files'].items():
            z.writestr('sources/'+n,t)
    print(OUT)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check',action='store_true')
    group.add_argument('--prepare',action='store_true')
    group.add_argument('--export',type=Path)
    group.add_argument('--package',action='store_true')
    args=parser.parse_args()
    if args.check: exec(source(True),{})
    elif args.prepare: prepare()
    elif args.package: package()
    else: export(args.export)
