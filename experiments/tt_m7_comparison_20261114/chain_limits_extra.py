"""Follow-up checks for rank-limited basis construction and solution reconstruction."""
import chain_limits as main
from chain_limits import NB, digest, packed, zlib, base64, json, sys, CASES, decode
OUT=main.OUT/'extended'
CELL='chain-limits-extra'
PAIRS={'markov':{'sync512':(1e-6,512,1e-6)},
       'overflow':{'sync512':(1e-6,512,1e-6),'high1024':(1e-8,1024,1e-8),
                   'sync1024':(1e-6,1024,1e-6),'sync1536':(1e-6,1536,1e-6)}}
TITLE=r"""## 补充试验：同时放宽解重构容差并继续提高秩上限

使用同一次 A100 会话。同步放宽时，基向量和解重构都取 $10^{-6}$。两种模型均补测秩上限 512。对构基时受限的溢出排队模型另测两种容差下的上限 1024 和同步放宽下的上限 1536。其余设置、停止条件和计时方法沿用上节。"""

def code():
    obj=main.payload()
    obj['settings']=PAIRS
    f=obj['files']
    s=f['chain_runner.py']
    s=s.replace('for method,(eps,cap) in tests.items():','for method,(eps,cap,xe) in tests[case].items():').replace('opts=dict(cfg,round_eps=eps,rank_cap=cap)','opts=dict(cfg,round_eps=eps,rank_cap=cap,solution_eps=xe)')
    f['chain_runner.py']=s
    compile(s,'runner','exec')
    src=main.LAUNCH.replace('run_limits','run_extra').replace("if not any(t in gpu for t in ('A100','L4','T4')):", "if gpu!='NVIDIA A100-SXM4-80GB':").replace("in obj['methods'] if m not in ok","in obj['settings'][case] if m not in ok").replace('LIMITS_FINISHED','EXTRA_FINISHED')
    raw=packed(obj)
    sha=digest(zlib.decompress(base64.b64decode(raw)))
    src+='\nrun_extra('+repr(raw)+','+repr(sha)+')\n'
    compile(src,CELL,'exec')
    return src

def append():
    data=NB.read_bytes()
    main.inspect(data)
    doc=json.loads(data)
    assert doc['cells'][-1]['metadata']['id']==main.CELL
    doc['cells'].extend([dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=TITLE.splitlines(True)),
                         dict(cell_type='code',metadata=dict(id=CELL),source=code().splitlines(True),
                              outputs=[],execution_count=None)])
    raw=json.dumps(doc,ensure_ascii=False,indent=1).encode()
    assert json.loads(raw)['cells'][:-2]==json.loads(data)['cells']
    assert NB.read_bytes()==data
    tmp=NB.with_suffix('.ipynb.tmp')
    tmp.write_bytes(raw)
    tmp.replace(NB)
    print(len(doc['cells']),digest(raw))

def inspect(data,partial=False):
    doc=json.loads(data)
    cell,=[c for c in doc['cells'] if c['metadata']['id']==CELL]
    assert ''.join(cell['source']).strip()==code().strip()
    rec,lines=decode(cell)
    if not partial:
        assert 'EXTRA_FINISHED []' in lines and len(rec)==5
        assert {(r['case'],r['method']) for r in rec}=={(c,m) for c in CASES for m in PAIRS[c]}
        prev=main.inspect(data)
        for r in rec:
            ref=next(q for q in prev if q['case']==r['case'])
            assert r['env']['gpu']==ref['env']['gpu'] and r['problem']==ref['problem']
            assert (r['round_eps'],r['rank_cap'],r['config']['solution_eps'])==PAIRS[r['case']][r['method']]
    return rec

def export(data):
    rec=inspect(data)
    main.write_files(rec,OUT,digest(data),CELL)
    main.export(data)

if __name__=='__main__' and '--append' in sys.argv: append()
if __name__=='__main__' and '--export' in sys.argv: export(NB.read_bytes())
