"""Extend highdim.py with preconditioned TT-sDGMRES for the two non-symmetric problems."""
import base64, hashlib, json, zlib, inspect, tempfile
from pathlib import Path
import highdim as h

def bundle(small,n=4,d=3):
    raw=h.fullspan(h.bundle(small,n,d)[0])[0]
    app=json.loads(zlib.decompress(base64.b64decode(raw)))
    cfg=app['config']
    cfg.update(cases=['markov','convection'])
    f=app['files']
    f['pc20_core.py']=(h.ROOT/'pc20_core.py').read_text(encoding='utf8')
    def change(path,a,b):
        assert f[path].count(a)==1,a
        f[path]=f[path].replace(a,b)
    w='highdim_worker.py'
    change(w,"    cfg=json.loads","    from pc20_core import model,inspect_solution\n    cfg=json.loads")
    change(w,"warm,_=make_problem('neumann',5,3,dev)","warm=model('convection',5,3,dev)")
    change(w,'dict(cfg,maxit=3','dict(cfg,seed=20261114,maxit=3')
    change(w,"p,oracle=make_problem(name,cfg['n'],cfg['d'],dev)","p=model(name,cfg['n'],cfg['d'],dev)")
    change(w,'job=dict(cfg,seed=seed,',"""job=dict(cfg,seed=seed,preconditioner=('independent-chain exponential sum' if name=='markov' else 'separable exponential sum'),""")
    change(w,"checks=examine(p,oracle,out.pop('_solution'),small)","checks=inspect_solution(p,out.pop('_solution'),small)")
    s='suite_solver.py'
    change(s,"    basis = [g.scaled(1. / gn) if arm['recent'] else orth.initialize(g, timer)]","""    from pc20_core import prepare
    pre,pcstats=prepare(original,cfg,factory)
    first=pre(p['action'](pre(p['b'])))
    basis=[first.scaled(1./stable_norm(first)) if arm['recent'] else orth.initialize(first,timer)]""")
    change(s,"        av = p['action'](basis[j])","""        av = pre(p['action'](basis[j]))""")
    change(s,"    iterations[-1]['seconds']=online","""    stats.update(pc_setup_s=pcstats['pc_setup_s'],pc_apply_s=pcstats['pc_apply_s'],pc=pcstats)
    iterations[-1]['seconds']=online""")
    change(s,'    for j in range(limit):',"""    for j in range(limit):
        if j%10==9:
            print("STEP",j+1,max(basis[j].ranks),round(elapsed(),3),flush=True)""")
    change(s,"            saved=None","""            if not cfg['smoke']:
                print('CHECK',k,'%.2e'%sk,'%.2e'%actual,max(basis[j].ranks),max(last_full.ranks),flush=True)
            saved=None""")
    mod='experiments/rounding_comparison_20261016/random_round.py'
    change(mod,"                    if self.max_rank != cap:", """                    if cap!=self.max_rank and (z.shape[0]==cap or math.prod(shape[k+1:])==cap):
                        if z.shape[0]==cap:
                            q=torch.eye(cap,dtype=z.dtype,device=z.device)
                        else:
                            tail=[]
                            for obj in xs:
                                mat=obj.cores[-1].reshape(-1,shape[-1])
                                for i in range(obj.d-2,k,-1):
                                    G=obj.cores[i]
                                    mat=(G.reshape(-1,G.shape[2])@mat).reshape(G.shape[0],-1)
                                tail.append(mat)
                            q=torch.linalg.qr(z@torch.cat(tail,0),mode='reduced').Q
                        self.stats['suffix_qr']=self.stats.get('suffix_qr',0)+1
                        break
                    if self.max_rank != cap:""")
    for name,src in f.items(): compile(src,name,'exec')
    data=json.dumps(app,ensure_ascii=False).encode()
    return base64.b64encode(zlib.compress(data,9)).decode(), hashlib.sha256(data).hexdigest()

def heat_bundle(source):
    app=json.loads(zlib.decompress(base64.b64decode(source)))
    f=app['files']
    c=f['pc20_core.py']
    c=c[:c.index('def fit_exp')]+'''
def prepare(p,cfg,factory):
    t=_stamp()
    heat=p['name']=='convection'
    dec=[spectral(g) for g in p['local']]
    lo=min(z[0][1] for z in dec);hi=sum(z[0][-1] for z in dec)
    device=p['b'].device
    if heat:
        tau=.62
        g,w=np.polynomial.legendre.leggauss(9)
        cuts=np.r_[0.,np.geomspace(3./hi,tau,7)]
        nodes=np.concatenate([a+.5*(g+1)*(b-a) for a,b in zip(cuts,cuts[1:])])
        weights=np.concatenate([.5*w*(b-a) for a,b in zip(cuts,cuts[1:])])
        nodes=np.r_[nodes,tau]
    else:
        nodes=np.geomspace(.13/hi,16./lo,28)
        grid=np.geomspace(lo,hi,1025)
        D=grid[:,None]*nodes*np.exp(-grid[:,None]*nodes)
        weights=nnls(D,np.ones(len(grid)))[0]*nodes
        nodes,weights=nodes[weights>0],weights[weights>0]
    maps=torch.as_tensor(np.stack([(R[None,:,:]*np.exp(-nodes[:,None,None]*e))@L for e,R,L,h in dec]),device=device)
    pi=_product([torch.as_tensor(s[3],device=device) for s in dec])
    one=_product([torch.ones(p['shape'][0],device=device)]*len(dec))
    rr=factory(cfg['seed']+271828,cfg['rank_cap']);rr.history=cfg['history']
    rr.stats.update(forced_splits=0,forced_calls=0,at_limit_calls=0)
    meta=dict(pc_setup_s=_stamp()-t,pc_apply_s=0.,pc_applications=0,pc_ranks=[],nodes=nodes.tolist(),weights=weights.tolist(),pc_round_stats=rr.stats)
    def apply(x):
        ti=_stamp()
        j=meta['pc_applications']
        eps=1.e-12 if j<2 else 1.e-9
        x=core.ttn_round(x,eps)
        if heat and j:
            e=core.TTN([torch.einsum('ij,ajb->aib',m[-1],g) for m,g in zip(maps,x.cores)])
            y=core.ttn_axpy(x,e,-1.,eps=None)
        else:
            c=[torch.einsum('kij,ajb->kaib',m[:len(weights)],g).contiguous() for m,g in zip(maps,x.cores)]
            parts=[core.TTN([g[k] for g in c]) for k in range(len(weights))]
            y=rr.sum_round(parts,weights.tolist(),1.e-12)
            if not heat:
                y=core.ttn_axpy(y,one,-float(core.ttn_inner(pi,y)),eps=None)
        y=core.ttn_round(y,eps)
        meta['pc_apply_s']+=_stamp()-ti
        meta['pc_applications']+=1
        meta['pc_ranks'].append(list(y.ranks))
        if max(y.ranks)>cfg['rank_cap']: raise RuntimeError('PC rank above cap')
        return y
    return apply,meta

'''+c[c.index('def inspect_solution'):]
    f['pc20_core.py']=c
    s=f['suite_solver.py']
    s=s.replace("first=pre(p['action'](pre(p['b'])))", "Cpre=lambda v:pre(v) if p['name']=='convection' else pre(p['action'](v))\n    first=Cpre(pre(p['b']))")
    s=s.replace("av = pre(p['action'](basis[j]))", "av = Cpre(basis[j])")
    s=s.replace('        iterations.append(dict(step=k','        print("SK",k,max(basis[j].ranks),sk,elapsed(),flush=True)\n        iterations.append(dict(step=k')
    f['suite_solver.py']=s
    raw=json.dumps(app,ensure_ascii=False).encode()
    return base64.b64encode(zlib.compress(raw,9)).decode(),hashlib.sha256(raw).hexdigest()

def center_bundle(source):
    app=json.loads(zlib.decompress(base64.b64decode(source)))
    f=app['files']
    w=f['suite_solver.py']
    patch="""
    if p.get('name')=='markov':
        ti=_stamp()
        from pc20_core import spectral
        from suite_models import _product
        pi0=_product([torch.as_tensor(spectral(g)[3],device=last_full.device) for g in p['local']])
        one=_product([torch.ones(n,device=last_full.device) for n in p['shape']])
        xnorm=stable_norm(last_full)
        old_pc=pcstats['pc_apply_s']
        shift=0.
        r=last_full
        corrections=[]
        for m in range(12):
            delta=float(core.ttn_inner(pi0,r))
            shift+=delta
            r=core.ttn_axpy(r,one,-delta,eps=None)
            size=stable_norm(r)/xnorm
            corrections.append([m,delta,size,max(r.ranks)])
            print('CENTER',m,delta,size,max(r.ranks),flush=True)
            if size<1.e-8 or m==11:
                break
            h=core.ttn_round(r,min(5.e-3,1.e-8/max(size,1.e-12)))
            z=pre(h,correct=True)
            r=core.ttn_round(core.ttn_axpy(r,p['action'](z),-1.,eps=None),1.e-9)
        x=core.ttn_axpy(last_full,one,-shift,eps=None)
        if max(x.ranks)>cap:
            x=core.ttn_round(x,solution_eps)
        if max(x.ranks)>cap:
            raise RuntimeError('shifted solution over cap')
        last_full=x
        pcstats.update(center_history=corrections,shift=shift,center_s=_stamp()-ti,
                       center_pc_s=pcstats['pc_apply_s']-old_pc,center_defect=size)
        ti=_stamp()
        actual=true_residual(original,x,original_gn)
        check_s+=_stamp()-ti
        peak_solution_rank=max(peak_solution_rank,max(x.ranks))
        trace[-1].update(solution_rank=max(x.ranks),solution_ranks=list(x.ranks),residual=actual,
                         reduced_residual=actual,check_s=check_s)
        if status=='converged' and actual>tol:
            raise RuntimeError('changed residual after centering')
"""
    f['suite_solver.py']=w.replace('    online = elapsed()',patch+'\n    online = elapsed()')
    c=f['pc20_core.py'].replace('    def apply(x):','    def apply(x,correct=False):')
    c=c.replace('        x=core.ttn_round(x,eps)','        if correct: eps=2.e-6\n        x=core.ttn_round(x,eps)')
    f['pc20_core.py']=c.replace('rr.sum_round(parts,weights.tolist(),1.e-12)','rr.sum_round(parts,weights.tolist(),2.e-7 if correct else 1.e-12)')
    raw=json.dumps(app,ensure_ascii=False).encode()
    return base64.b64encode(zlib.compress(raw,9)).decode(),hashlib.sha256(raw).hexdigest()


def capped_bundle(source):
    app=json.loads(zlib.decompress(base64.b64decode(source)))
    s=app['files']['suite_solver.py']
    before="            r=core.ttn_round(core.ttn_axpy(r,p['action'](z),-1.,eps=None),1.e-9)"
    after="""            work=core.ttn_axpy(r,p['action'](z),-1.,eps=None)
            eps_aux=min(1.e-3,max(1.e-9,1.e-11/size))
            r=core.ttn_round(work,eps_aux)
            while max(r.ranks)>=cap and eps_aux<1.e-3:
                eps_aux=min(1.e-3,10*eps_aux)
                r=core.ttn_round(work,eps_aux)
            if max(r.ranks)>=cap:
                raise RuntimeError('auxiliary rank above cap')
            del work"""
    assert s.count(before)==1
    app['files']['suite_solver.py']=s.replace(before,after)
    raw=json.dumps(app,ensure_ascii=False).encode()
    return base64.b64encode(zlib.compress(raw,9)).decode(),hashlib.sha256(raw).hexdigest()


def pc_cells():
    data,sha=heat_bundle(bundle(False)[0])
    _,marksha=capped_bundle(center_bundle(data)[0])
    def make(text,label,kind='code'):
        cell=dict(id=label,cell_type=kind,metadata={'id':label},source=text.splitlines(True))
        if kind=='code':
            compile(text,label,'exec')
            cell.update(outputs=[],execution_count=None)
        return cell
    head="""## 补充实验 · 20²⁰ · 预条件 TT-sDGMRES
本节可独立运行，从下方初始化格开始。使用 A100，FP64，TT 存储秩上限 600。原问题上的真实和草图相对变换残差均以 1e-6 为目标。五个种子，四种组合，与前面相同。
反射边界的奇异对流扩散采用有限时间热积分预条件器，起始向量取 (I−exp(−0.62 A))Pb，后续用 I−exp(−0.62 A) 建基。马尔可夫链保留相邻同步跳转，预条件器 P 用独立生成元负和 M 的指数和近似群逆，初始方向取 (PA)Pb。结束时对常数分量另做迭代修正，并再次核验原方程。
两例直接计算草图列 SA²v，按原算子检查真实残差。计时包含预条件器构造、应用、常数修正和在线核验，离线回放与复核另计。最后一格输出 40 份记录的 ZIP。"""
    init="""import torch, json, hashlib, base64, tempfile, zipfile, zlib
from pathlib import Path
from IPython.display import HTML,display
CARD='A100'
assert torch.cuda.is_available()
print('ALLOCATED',torch.cuda.get_device_name(),flush=True)
assert CARD in torch.cuda.get_device_name()
"""+inspect.getsource(h.execute)+"\npcblob="+repr(data)+"\npcsha="+repr(sha)+"\n"+"""
pcdir=Path(tempfile.mkdtemp(prefix='pc20_'))
def savepc():
    data=sorted(pcdir.glob('*.json'))
    archive=pcdir.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in data: z.write(p,arcname='preconditioned/'+p.name)
    print('PC_ARCHIVE',len(data),sum(json.loads(p.read_text())['verified_success'] for p in data),hashlib.sha256(archive.read_bytes()).hexdigest())
    b64=base64.b64encode(archive.read_bytes()).decode()
    display(HTML('<a href="data:application/zip;base64,'+b64+'" download="pc20.zip">Download pc20.zip</a>'))
print(pcsha,pcdir)
"""
    first="""heat_runs=execute(pcblob,pcsha,pcdir,card=CARD,cases=['convection'])
savepc()
"""
    rest=inspect.getsource(center_bundle)+'\n'+inspect.getsource(capped_bundle)+f"""
capblob,capsha=capped_bundle(center_bundle(pcblob)[0])
assert capsha=={marksha!r}
capfirst=execute(capblob,capsha,pcdir,card=CARD,cases=['markov'],seeds=[20261114])
caprest=execute(capblob,capsha,pcdir,card=CARD,cases=['markov'],seeds=[20261115,20261116,20261117,20261118])
savepc()
"""
    return [make(head,'pcintro','markdown'),make(init,'pcsetup'),make(first,'pcfirst'),make(rest,'pcrest')]

def attach(path):
    import nbformat
    obj=json.loads(path.read_text(encoding='utf-8'))
    existing=[c.get('id',c['metadata'].get('id')) for c in obj['cells']]
    assert not any(k in existing for k in ['pcintro','pcsetup','pcfirst','pcrest'])
    obj['cells']+=pc_cells()
    for c in obj['cells'][-4:]:
        if obj['nbformat_minor']<5:
            c.pop('id',None)
    nbformat.validate(nbformat.from_dict(obj))
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding='utf8')
    print(len(obj['cells']),path.stat().st_size)

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        for n,d in [(4,3),(5,4)]:
            heat=heat_bundle(bundle(True,n,d)[0])
            mark=capped_bundle(center_bundle(heat[0])[0])
            for name,payload in [('convection',heat),('markov',mark)]:
                for r in h.execute(*payload,tmp,cases=[name]):
                    print('AUDIT',n,d,r['case'],r['variant'],r['verified_success'],r['verification'])
                    assert r['verified_success']
