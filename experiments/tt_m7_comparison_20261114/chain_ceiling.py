"""Overflow at the natural TT-rank ceiling. Stream large weighted sums and norm evaluations."""
import chain_limits as main
import chain_limits_extra as extra
from chain_limits import NB, digest, packed, zlib, base64, json, sys, decode, tempfile, subprocess, emit, Path
OUT=main.OUT/'ceiling'
CELL='chain-overflow-ceiling'
PAIRS={'overflow':{'sync1728':(1e-6,1728,1e-6)}}
TITLE=r"""## 溢出排队模型：中间展开矩阵的最大可能秩 1728

同一 A100 环境，保留所有基向量，不重启。两个截断容差均取 $10^{-6}$，最大迭代步数 300，净求解时间上限 1000 秒。秩上限取 $12^3$。为控制显存，大型加权和按项分块计算，范数按张量中间模切片累积。单列时间。"""

BLOCKS=r"""
def sides(cores):
    k=len(cores)//2
    left=cores[0].new_ones((1,1))
    right=left
    for h in cores[:k]:
        left=(left@h.reshape(h.shape[0],-1)).reshape(-1,h.shape[2])
    for h in reversed(cores[k+1:]):
        right=(h.reshape(-1,h.shape[2])@right).reshape(h.shape[0],-1)
    return left,cores[k],right

def sum_norm(xs,weights):
    env=[sides(x.cores) for x in xs]
    acc=env[0][0].new_zeros(())
    for i in range(env[0][1].shape[1]):
        val=None
        for (l,h,r),a in zip(env,weights):
            cur=(l@h[:,i,:])@r
            if val is None: val=cur.mul_(float(a))
            else: val.add_(cur,alpha=float(a))
        acc+=val.square_().sum()
    return float(acc.sqrt())

def image_norm(op,x):
    k=len(op)//2
    def site(a,v):
        return torch.einsum('aijb,cjd->acibd',a,v).reshape(a.shape[0]*v.shape[0],a.shape[1],-1)
    env=[site(a,v) if j!=k else None for j,(a,v) in enumerate(zip(op,x.cores))]
    l,_,r=sides(env)
    acc=l.new_zeros(())
    for i in range(op[k].shape[1]):
        tmp=site(op[k][:,i:i+1,:,:],x.cores[k])
        acc+=((l@tmp[:,0,:])@r).square_().sum()
    return float(acc.sqrt())
"""

def payload(device='cuda'):
    obj=main.payload(device)
    obj['settings']=PAIRS
    f=obj['files']
    name=next(k for k in f if k.endswith('/engine.py'))
    s=f[name]
    s=s.replace("def solve(p,cfg,arm,repeat,out):",BLOCKS+"\ndef solve(p,cfg,arm,repeat,out):")
    s=s.replace("rel=stable_norm(action(r))/gn","rel=image_norm(p['operator_cores'],r)/gn\n                online_actions+=1\n                del r")
    s=s.replace("f=exact_sum([av]+","f=sum_norm([av]+").replace("defect=stable_norm(f)/max(stable_norm(av),1e-300)","defect=f/max(sum_norm([av],[1.]),1e-300)")
    f[name]=s
    name=next(k for k in f if k.endswith('random_round.py'))
    s=f[name]
    a=s.index('            if k:\n                z = torch.cat')
    b=s.index('            retries = 0',a)
    s=s[:a]+"""            pieces=[t.cores[k].shape[2] for t in xs]
            blocked=k>0 and len(xs)>5 and left_rank*n*sum(pieces)>BLOCK_LIMIT
            if blocked:
                def chunks():
                    start=0
                    for j in range(0,len(xs),4):
                        zpart=torch.cat([(l @ t.cores[k].reshape(l.shape[1],-1)).reshape(left_rank*n,-1)
                           for l,t in zip(lefts[j:j+4],xs[j:j+4])],1)
                        end=start+zpart.shape[1]
                        yield start,end,zpart
                        start=end
                def product(U):
                    ans=U.new_zeros((left_rank*n,U.shape[1]))
                    for a,b,g in chunks(): ans.addmm_(g,U[a:b])
                    return ans
            else:
                if k:
                    z=torch.cat([(l @ t.cores[k].reshape(l.shape[1],-1)).reshape(left_rank*n,-1)
                           for l,t in zip(lefts,xs)],1)
                def product(U): return z@U
            cap=min(left_rank*n,limits[k])
            width=min(widths[k],cap)
            off=train+k*2*v
            sample=initial[:,:width] if k==0 else product(pool[k][:,:width])
            checks=product(pool[k][:,off:off+2*v])
"""+s[b:]
    s=s.replace("fresh = z @ self._tails(xs, k+1, add+2*v, True)[0]","fresh = product(self._tails(xs, k+1, add+2*v, True)[0])")
    s=s.replace("            projected = q.T @ z","""            if blocked:
                projected=q.new_empty((rank,sum(pieces)))
                for a,b,g in chunks(): projected[:,a:b]=q.T@g
                del g
            else:
                projected=q.T@z
                del z
            pool[k]=None""")
    f[name]=s+"\nBLOCK_LIMIT="+('0' if device=='cpu' else '24000000')+"\n"
    s=f['chain_runner.py'].replace("from engine import core, torch, solve, stable_norm, _stamp","from engine import core, torch, solve, stable_norm, _stamp, image_norm")
    s=s.replace("stable_norm(action(r))/stable_norm(action(b))","image_norm(op,r)/stable_norm(action(b))")
    s=s.replace('for method,(eps,cap) in tests.items():','for method,(eps,cap,xe) in tests[case].items():').replace('opts=dict(cfg,round_eps=eps,rank_cap=cap)','opts=dict(cfg,round_eps=eps,rank_cap=cap,solution_eps=xe)')
    f['chain_runner.py']=s
    for k,s in f.items(): compile(s,k,'exec')
    return obj

def code():
    obj=payload()
    src=main.LAUNCH.replace('run_limits','run_ceiling').replace("if not any(t in gpu for t in ('A100','L4','T4')):", "if gpu!='NVIDIA A100-SXM4-80GB':").replace("in obj['methods'] if m not in ok","in obj['settings'][case] if m not in ok").replace('LIMITS_FINISHED','CEILING_FINISHED').replace("for case in ('overflow','markov'):","for case in ('overflow',):")
    raw=packed(obj)
    sha=digest(zlib.decompress(base64.b64decode(raw)))
    src+='\nrun_ceiling('+repr(raw)+','+repr(sha)+')\n'
    compile(src,CELL,'exec')
    return src

def check():
    print(len(code()))
    obj=payload('cpu')
    with tempfile.TemporaryDirectory() as tmp:
        emit(Path(tmp),obj)
        (Path(tmp)/'settings.json').write_text(json.dumps(PAIRS),encoding='utf8')
        subprocess.run([sys.executable,'-B','-u','chain_runner.py','overflow','--tiny'],cwd=tmp,check=True)
        subprocess.run([sys.executable,'-B','-c',"""
import chain_runner as cr
from engine import sum_norm,stable_norm,image_norm,rounder
import torch
torch.manual_seed(51)
p=cr.build('overflow',3,7,'cpu')
xs=[cr.core.TTN([torch.randn((1 if j==0 else 4,3,1 if j==6 else 4),dtype=torch.float64) for j in range(7)]) for i in range(11)]
a=[(-1)**j/(j+1) for j in range(len(xs))]
exact=sum(cr.tt.to_dense(x.cores)*c for x,c in zip(xs,a))
assert abs(sum_norm(xs,a)/float(exact.norm())-1)<1.e-12
assert abs(image_norm(p['operator_cores'],xs[1])/stable_norm(p['action'](xs[1]))-1)<1.e-12
got=rounder(231,27).sum_round(xs,a,1.e-8)
print('Blocked test',float((cr.tt.to_dense(got.cores)-exact).norm()/exact.norm()))
assert float((cr.tt.to_dense(got.cores)-exact).norm()/exact.norm())<1.e-8
"""],cwd=tmp,check=True)

def append():
    data=NB.read_bytes()
    extra.inspect(data)
    doc=json.loads(data)
    assert doc['cells'][-1]['metadata']['id']==extra.CELL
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
        assert 'CEILING_FINISHED []' in lines and len(rec)==1
        r,=rec
        ref=next(q for q in extra.inspect(data) if q['case']==r['case'])
        assert r['env']['gpu']==ref['env']['gpu'] and r['problem']==ref['problem']
        assert (r['round_eps'],r['rank_cap'],r['config']['solution_eps'])==PAIRS[r['case']][r['method']]
    return rec

def export(data):
    rec=inspect(data)
    main.write_files(rec,OUT,digest(data),CELL)
    extra.export(data)
    main.write_files(main.inspect(data)+extra.inspect(data)+rec,main.OUT/'all',digest(data),[main.CELL,extra.CELL,CELL])

if __name__=='__main__' and '--check' in sys.argv: check()
if __name__=='__main__' and '--append' in sys.argv: append()
if __name__=='__main__' and '--export' in sys.argv: export(NB.read_bytes())
