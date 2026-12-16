"""Build one matched benchmark cell in the existing Neumann notebook."""
import argparse, base64, inspect, json, re, sys, zlib, zipfile
from pathlib import Path
_args = sys.argv[:]
import four_suite as fs
from four_suite import NB, digest, packed, save, change
sys.argv[:] = _args

OUT=fs.OUT.parent/'neumann_matched_12pow7'
CELL='neumann-p16-pair'
HEADER=r"""## Neumann–Poisson 基准实验，比较相同选列规则下的全向量与 TT 实现

在 GPU 运行时仅运行下方单元。沿用七维四算例实验的 $12^7$ Neumann–Poisson 算子、中心高斯右端、零初值和双精度。三种方法均不重启，最多 300 个修正方向或 1000 秒。普通 DGMRES 用全正交化。
全向量 sDGMRES 和 TT-sDGMRES 共用两个固定的 480 行、块秩 8 的 TTStack 草图。辅助最小二乘从至多 16 个候选方向中按系数绝对值保留至多 4 个。
两种方法都直接计算主草图列 $SA^2v_j$。TT 版用历史秩预测的随机 KRP 截断，容差 $10^{-8}$，秩上限 200，无张量积投影。

每 10 步、小问题达标或达到上限时检查 $\|A(b-Ax)\|_2/\|Ab\|_2$，目标 $10^{-8}$。两种草图方法还要求草图残差达标。
净计时含草图建立、构基、必要的传输、截断、重构与停止检验。预热、独立终值复核和谱分解参考解另计。最后核对算子、右端、两张草图及每一步的候选列。"""


def payload(small=False):
    obj=fs.payload(small)
    f,c=obj['files'],obj['config']
    c.update(cases=['poisson'],arms=['sdgmres16','two16','dgmres'],sample_seed=20261214)
    if small:
        c.update(n=7,d=4,N=7**4,maxit=23,period=5,rank_cap=40,tol=1.e-12)
    old=Path(__file__).with_name('full_sdgmres.py').read_text(encoding='utf8')
    f['plain_storage.py']=old[old.index('class Vector:'):old.index('class BasisStore:')]
    f['pair_full.py']=Path(__file__).with_name('pair_full.py').read_text(encoding='utf8')
    s='suite_solver.py'
    change(f,s,"from suite_models import power_mpo","from suite_models import power_mpo, _digest")
    change(f,s,"return dict(method='tt_sdgmres', strategy=strategy,",
           "return dict(method='tt_sdgmres', strategy=strategy, map_hashes=[_digest(m.cores) for m in (S,theta)],")
    w='suite_worker.py'
    change(f,w,'from suite_dense import dense','from suite_dense import dense\nfrom pair_full import full')
    change(f,w,"    for k in ['selected_indices','candidate_indices']:\n        r.get('stats',{}).pop(k,None)",'')
    change(f,w,"""            for name in ('hist','q4','det','orig','x5'):
                tensor(warm,dict(base,strategy=name),build_projection)""",
           """            dense(warm,dict(base,strategy='dgmres'))
            full(warm,dict(base,strategy='sdgmres16'))
            tensor(warm,dict(base,strategy='two16'),build_projection)""")
    change(f,w,"r=dense(p,cfg) if","r=full(p,cfg) if name=='sdgmres16' else dense(p,cfg) if")
    change(f,w,"r['peak_allocated_bytes']=torch.cuda.max_memory_allocated()",
           "r.setdefault('peak_allocated_bytes',torch.cuda.max_memory_allocated())")
    change(f,w,"                if not small:\n                    print('SUITE_RECORD'",
           "                if True:\n                    print('SUITE_RECORD'")
    change(f,w,"    err=None", """    # Symmetric Neumann operator, orthogonal product eigenbasis.
    lam,U=torch.linalg.eigh(p['local'][0].cpu())
    lam[0]=0.
    lam,U=lam.to(x.device),U.to(x.device)
    den=lam
    vals=U.T@p['start'][0]
    for v in p['start'][1:]:
        den=den.unsqueeze(-1)+lam
        vals=vals.unsqueeze(-1)*(U.T@v)
    den.reshape(-1)[0]=float('inf')
    vals.div_(den)
    del den
    for i in range(len(p['shape'])):
        vals=torch.tensordot(U,vals,dims=([1],[i])).movedim(0,i)
    ref=vals.reshape(-1)
    rel=float(norm(op@ref-(_dense(p['b'])-_dense(p['b']).mean()))/norm(_dense(p['b'])))
    if not rel<1.e-11:
        raise ArithmeticError('Spectral reference failed: '+str(rel))
    r['reference_check']=rel
    err=float(norm(x-ref)/norm(ref))
    r['null_fraction']=float(abs(x.mean())*math.sqrt(x.numel())/norm(x))""")
    for k,v in f.items():
        compile(v,k,'exec')
    return obj


def verify_pair(records,small=False):
    import math
    d={r['method']:r for r in records}
    assert set(d)=={'sdgmres16','two16','dgmres'} and len(records)==3
    assert len(set(r['env']['gpu'] for r in records))==1
    for key in ('rhs_hash','operator_hash'):
        assert len({r['problem'][key] for r in records})==1
    for r in records:
        c=r['config']
        assert r['case']=='poisson' and r['problem']['index']==1 and c['restart'] is None
        assert c['N']==(7**4 if small else 12**7)
        assert 0<r['steps']<=c['maxit'] and r['online']>0
        assert r['trace'][-1]['step']==r['steps'] and r['trace'][0]['seconds']==0.
        assert math.isfinite(r['rel_error']) and math.isfinite(r['dense_check'])
        assert r['reference_check']<1.e-11
        if r['status']=='converged':
            assert max(r['dense_check'],r['residual'])<=c['tol']
            if r['method']!='dgmres':
                assert r['sketch_residual']<=c['tol']
        print('PAIR_RESULT',r['method'],r['status'],r['steps'],'%.6fs'%r['online'],
              'res=%.6e'%r['dense_check'],'err=%.6e'%r['rel_error'],
              'basis=%.4f MiB'%(r['peak_basis_bytes']/2**20),flush=True)
    a,b=d['sdgmres16'],d['two16']
    assert a['map_hashes']==b['map_hashes'] and max(a['map_checks'])<1.e-11
    for r in [a,b]:
        assert r['main_rows']==r['aux_rows']==480 and r['candidate_size']==16
        assert len(r['stats']['candidate_indices'])>=r['steps']-1
        assert all(len(ids)<=4 for ids in r['stats']['selected_indices'])
    u,v=[r['stats']['candidate_indices'] for r in (a,b)]
    m=min(len(u),len(v))
    assert m>16 and u[:m]==v[:m] and len(u[16])==16
    print('PAIR_VERIFIED',a['env']['gpu'],m,'common candidate draws',flush=True)


def source(small=False):
    blob=packed(payload(small))
    sha=digest(zlib.decompress(base64.b64decode(blob)))
    body=inspect.getsource(fs.launch)
    if small:
        body=body.replace("print(line,end='',flush=True)","if not line.startswith('SUITE_RECORD '): print(line,end='',flush=True)")
    body+='\n'+inspect.getsource(verify_pair)
    body+='\npair_records=launch('+repr(blob)+','+repr(sha)+')\nverify_pair(pair_records,'+repr(small)+')\n'
    compile(body,CELL,'exec')
    return body


def prepare():
    old=NB.read_bytes()
    nb=json.loads(old)
    cells=nb['cells']
    if cells[-1]['metadata']['id']==CELL:
        assert not cells[-1]['outputs'] and cells[-2]['metadata']['id']==CELL+'-header'
        cells=cells[:-2]
    assert cells[-1]['metadata']['id']==fs.RETRY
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
    verify_pair(records)
    assert 'PAIR_VERIFIED' in logs
    if old!=raw:
        save(raw,old)
    package(records)


def package(records):
    from plot_neumann_pair import report
    report(records,OUT)
    with zipfile.ZipFile(OUT/'neumann_pair.zip','w',zipfile.ZIP_DEFLATED) as z:
        for n in ['records.json','summary.csv','trace.csv','convergence.pdf','convergence.png','README.md']:
            z.write(OUT/n,n)
        z.write(Path(__file__).with_name('plot_neumann_pair.py'),'plot_neumann_pair.py')
        z.writestr('run_pair.py',source())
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
    args=parser.parse_args()
    if args.check:
        exec(source(True),{})
    elif args.prepare:
        prepare()
    else:
        export(args.export)
