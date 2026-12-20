"""Paired TT-sDGMRES primary-LS ablation; run in this directory.
python -B -X utf8 overflow_unsketched.py --check
python -B -X utf8 overflow_unsketched.py --check-seven
python -B -X utf8 overflow_unsketched.py --prepare L4
Run the notebook's one cell, then use --export <executed-ipynb>.
python -B -X utf8 plot_overflow_unsketched.py <directory>
"""
from pathlib import Path
import argparse,base64,csv,hashlib,inspect,json,re,sys,zlib
import overflow_comparison as orig
from overflow_comparison import change,packed,digest

OUT=orig.OUT.parent/'overflow_unsketched'
NB=OUT/'Overflow_Least_Squares.ipynb'
CELL='overflow-ls-pair'
INFO="""# 溢出排队模型 · 主草图最小二乘对照
仅替换求解系数时的主草图。每个秩上限分别运行原方法和完整最小二乘，各一次。在本次同一张 GPU 上预热后运行，程序先核实卡型。
- 7 个容量为 6 的队列，N = 7⁷，逐站转移概率 1，A = −Q，右端为末队已满的指示函数。双精度，零初值，指标 1。
- 原方法求 min ‖S(Ab − A²V_k y)‖₂，用 480 行固定 TTStack 主草图。对照求 min ‖Ab − A²V_k y‖₂。展开当前 TT 向量，用原问题的全向量算子作用两次，按列对 [Ab, A²V_k] 作带二次正交化的增量 QR。两组每步都用 GELSD 求解。全空间 QR 另存 N × (301) 个双精度数，计入在线峰值显存。
- 两组均不重启，保留 480 行、块秩 8 的 TTStack 辅助草图，从全部历史基选至多 4 个方向正交化。固定种子 20261114。构基与解重构均用历史秩预测随机截断，容差 10⁻⁶，秩上限为 200 或 343。达到秩上限仍未通过检验时记录并继续。
- 以本组最小二乘相对残差和 TT 重构后真实相对变换残差均不超过 10⁻⁸ 为成功条件。每 10 步、最小二乘残差达到容差或终止时重构并检查，上限 300 步或净求解时间 1000 秒。预热、额外诊断和独立终值复算单独统计，在线时间包含重构、在线残差检查和完整最小二乘的展开与 QR 成本。
- 计时结束后复核基向量、正交化选取和重构前的残差。此时临时展开的基不计入在线显存。图中展示的是重构后真实相对变换残差。"""
class FullResidualQR:
    """QR of [Ab, A^2 V]. Q^T is contiguous, one row per image or RHS."""
    def __init__(self,p,g,maxit):
        from baseline_pkg.tt_ops import to_dense
        self.to_dense=to_dense
        self.op=p['A_operator']
        b=to_dense(g.cores)
        self.qt=b.new_empty((maxit+1,b.numel()))
        self.R=np.zeros((maxit+1,maxit+1),dtype=np.float64)
        self.R[0,0]=float(torch.linalg.vector_norm(b))
        self.qt[0].copy_(b/self.R[0,0])
        self.nbytes=self.qt.numel()*self.qt.element_size()
        assert self.qt.dtype==torch.float64 and self.R[0,0]>0

    def step(self,k,v):
        z=self.to_dense(v.cores)
        w=self.op @ (self.op @ z)
        prev=self.qt[:k]
        coeff=prev@w
        w.addmv_(prev.T,coeff,alpha=-1)
        update=prev@w
        w.addmv_(prev.T,update,alpha=-1)
        coeff.add_(update)
        alpha=torch.linalg.vector_norm(w)
        # An exactly dependent image requires no new orthogonal direction.
        self.qt[k].copy_(w/torch.where(alpha==0,torch.ones_like(alpha),alpha))
        self.R[:k+1,k]=torch.cat((coeff,alpha.reshape(1))).cpu().numpy()
        return self.R[:k+1,1:k+1],self.R[:k+1,0]


def after_solve(p,s,trace,solution,cfg):
    """Independent verification after the peak and online time were frozen."""
    import numpy as np
    import scipy.linalg as la
    basis=s.pop('_basis')
    coeffs=s.pop('_coefficients')
    h=hashlib.sha256()
    N=p['metadata']['N']
    dev=p['b'].device
    Vt=torch.empty((len(basis),N),device=dev,dtype=torch.float64)
    for j,v in enumerate(basis):
        Vt[j].copy_(tt.to_dense(v.cores))
        for core in v.cores:
            h.update(core.detach().cpu().contiguous().numpy().tobytes())
    op=p['A_operator']
    g=op @ tt.to_dense(p['b'].cores)
    norm=torch.linalg.vector_norm
    gn=norm(g)
    small=dev.type=='cpu'
    if small:
        # An independent, rectangular, full SVD directly on the actual columns.
        B=torch.stack([op@(op@v) for v in Vt],1).numpy()
    max_model_gap=0.
    for row in trace:
        k=row['step']
        row['ls_relative']=row.pop('sketch_residual')
        if k==0:
            row.update(before_round=1.,coeff_norm=0.)
            continue
        y=coeffs[k]
        xy=Vt[:k].T@torch.as_tensor(y,device=dev,dtype=torch.float64)
        pre=g-op@(op@xy)
        pre_rel=float(norm(pre)/gn)
        row.update(before_round=pre_rel,coeff_norm=float(np.linalg.norm(y)))
        if cfg['full_ls']:
            max_model_gap=max(max_model_gap,abs(pre_rel-row['ls_relative']))
        if small:
            opt=la.lstsq(B[:,:k],g.numpy(),lapack_driver='gelsd')[0]
            best=la.norm(B[:,:k]@opt-g.numpy())/float(gn)
            assert best<=pre_rel+1.e-9
            if cfg['full_ls']:assert abs(best-pre_rel)<1.e-9,(k,best,pre_rel)
    rounded=tt.to_dense(solution.cores)
    final_gap=float(norm(op@(op@(rounded-xy)))/gn)
    return dict(basis_sha256=h.hexdigest(),max_qr_residual_difference=max_model_gap,
                final_transformed_rounding_term=final_gap,selected_svd_check=small)


def payload(small=False,seven=False):
    job=orig.payload(small)
    f=job['files']
    if seven:
        assert small
        job['config'].update(n=4,d=7,N=4**7,maxit=80)
        change(f,'chain_runner.py',"cfg['n']<=4 and cfg['maxit']<=20",
               "cfg['n']==4 and cfg['d']==7 and cfg['maxit']==80")
    eng=next(k for k in f if k.endswith('/engine.py'))
    def swap(a,b):change(f,eng,a,b)
    f[eng]=f[eng].replace('def solve(p,cfg,arm,repeat,out):',inspect.getsource(FullResidualQR)+'\n\ndef solve(p,cfg,arm,repeat,out):')
    swap("    columns=[]; anchor=None;", "    full=cfg['full_ls']; coefficients={}; qr=None; ls_seconds=0.\n    columns=[]; anchor=None;")
    swap("        S=make_bounded_sketch('otts_r8',p['shape'],cfg['rows'],seed+31,",
         "        S=None if full else make_bounded_sketch('otts_r8',p['shape'],cfg['rows'],seed+31,")
    swap("for skmap in (S, theta):","for skmap in ((theta,) if full else (S,theta)):")
    swap("        sg=common._as_numpy(S.apply(g)); sgn=float(la.norm(sg))",
         """        if full:
            qr=FullResidualQR(p,g,cfg['maxit'])
            sgn=qr.R[0,0]
        else:
            sg=common._as_numpy(S.apply(g)); sgn=float(la.norm(sg))""")
    swap("""            phase='image_sketch'
            columns.append(common._as_numpy(apply_operator_chain(S,p['operator_cores'],basis[j],2)))
            fused_layers+=2
            W=np.column_stack(columns)""",
         """            ls_begin=time.perf_counter()
            if full:
                phase='full_qr'
                W,sg=qr.step(k,basis[j])
                online_actions+=2
                columns.append(None)
            else:
                phase='image_sketch'
                columns.append(common._as_numpy(apply_operator_chain(S,p['operator_cores'],basis[j],2)))
                fused_layers+=2
                W=np.column_stack(columns)""")
    # Both branches have already synchronized for the CPU GELSD solve.
    swap("            check=(k%10", "            ls_seconds+=time.perf_counter()-ls_begin\n            check=(k%10")
    swap("                phase='reconstruction'", "                coefficients[k]=y.copy()\n                phase='reconstruction'")
    swap("            add_record(len(columns),'terminal_candidate'", "            coefficients[len(columns)]=y.copy()\n            add_record(len(columns),'terminal_candidate'")
    swap("global_dense_allocations=False,selected_indices=",
         "global_dense_allocations=full,qr_workspace_bytes=qr.nbytes if qr else 0,ls_loop_seconds=ls_seconds,selected_indices=")
    swap("    summary['_solution']=x","    summary['_basis']=basis\n    summary['_coefficients']=coefficients\n    summary['_solution']=x")
    swap("'sk',format(sketch_residual", "'ls',format(sketch_residual")
    runner='chain_runner.py'
    f[runner]=f[runner].replace('def tensor(p,cfg):',inspect.getsource(after_solve)+'\n\ndef tensor(p,cfg):')
    change(f,runner,"    return dict(method='tt_sdgmres',status=status", 
           """    audit=after_solve(p,s,trace,x,cfg)
    verify=_stamp()-start
    s['last_metrics']['ls_relative']=trace[-1]['ls_relative']
    return dict(method='full_ls' if cfg['full_ls'] else 'sketched_ls',audit=audit,status=status""")
    change(f,runner,"stats=s,sketch_residual=trace[-1]['sketch_residual']","stats=s,ls_relative=trace[-1]['ls_relative']")
    change(f,runner,"ordinary=strategy=='dgmres40'","ordinary=False\n    cfg['full_ls']=strategy.startswith('plain')")
    change(f,runner,"'Q53_RECORD'","'PAIR_RECORD'")
    for name,src in f.items():
        compile(src,name,'exec')
    return job

def validate(rs,small):
    import math
    seven=small and rs[0]['config']['d']==7
    low,high=((37,64) if seven else (8,16)) if small else (200,343)
    assert [r['strategy'] for r in rs]==['sketch'+str(low),'plain'+str(low),'plain'+str(high),'sketch'+str(high)]
    assert all(r['env']==rs[0]['env'] and r['problem']==rs[0]['problem'] for r in rs)
    for r in rs:
        assert r['status'] in ('iteration_limit','converged','time_limit')
        assert r['problem']['shape']==([4]*(7 if seven else 5) if small else [7]*7)
        assert r['config']['full_ls']==r['strategy'].startswith('plain')
        assert r['rank_cap']==int(r['strategy'].removeprefix('plain').removeprefix('sketch'))
        assert r['config']['restart'] is None and r['seed']==20261114
        assert r['round_eps']==r['config']['solution_eps']==1.e-6
        assert r['maxit']==((80 if seven else 20) if small else 300) and r['config']['rows']==480
        assert r['config']['tol']==1.e-8 and r['seconds_limit']==1000
        assert r['peak_rank']<=r['rank_cap']
        assert abs(r['dense_check']-r['residual'])<5.e-10
        assert all(len(ids)==min(i+1,4) for i,ids in enumerate(r['stats']['selected_indices']))
        pts=r['trace']
        assert pts[0]['step']==0 and pts[0]['residual']==1 and pts[-1]['step']==r['steps']
        assert all(u['step']<v['step'] and u['seconds']<v['seconds'] for u,v in zip(pts,pts[1:]))
        assert all(math.isfinite(t[m]) for t in pts for m in ('residual','before_round','ls_relative'))
        if r['status']=='converged':assert max(r['dense_check'],r['ls_relative'])<=1e-8
        if small:assert r['audit']['selected_svd_check']
        if r['config']['full_ls']:
            assert r['stats']['qr_workspace_bytes']==8*(r['maxit']+1)*r['problem']['N']
        else:assert r['stats']['qr_workspace_bytes']==0
    for a,b in [(rs[0],rs[1]),(rs[3],rs[2])]:
        assert a['rank_cap']==b['rank_cap']
        same=a['audit']['basis_sha256']==b['audit']['basis_sha256']
        same_sel=a['stats']['selected_indices']==b['stats']['selected_indices']
        print('PAIR_MATCH',a['rank_cap'],same,same_sel,'QR_gap=%.3g'%b['audit']['max_qr_residual_difference'],flush=True)
        if small:assert same and same_sel and b['audit']['max_qr_residual_difference']<1.e-9
        if same:
            ref={t['step']:t for t in a['trace']}
            for t in b['trace']:
                if t['step'] in ref:
                    assert t['before_round']<=ref[t['step']]['before_round']+1.e-8
    print('PAIR_VERIFIED',rs[0]['env']['gpu'],len(rs),flush=True)


def source(small=False,gpu='L4',seven=False):
    job=payload(small,seven)
    job['config']['gpu_requested']=gpu
    blob=packed(job)
    h=digest(zlib.decompress(base64.b64decode(blob)))
    run=inspect.getsource(orig.run)
    before=next(t for t in run.splitlines() if 'for strategy,limit' in t)
    run=run.replace(before,"""    if not small:assert c['gpu_requested'] in gpu,(c['gpu_requested'],gpu)
    low,high=((37,64) if c['d']==7 else (8,16)) if small else (200,343)
    for prefix,limit in [('sketch',low),('plain',low),('plain',high),('sketch',high)]:
        strategy=prefix+str(limit)""")
    run=run.replace('Q53_', 'PAIR_')
    src=inspect.getsource(validate)+'\n'+run+'\nresults=run('+repr(blob)+','+repr(h)+')\n'
    compile(src,CELL,'exec')
    return src


def prepare(gpu):
    OUT.mkdir(exist_ok=True,parents=True)
    if NB.exists() and json.loads(NB.read_bytes())['cells'][-1]['outputs']:
        raise RuntimeError('This notebook has measurements')
    nb=dict(nbformat=4,nbformat_minor=0,metadata=dict(accelerator='GPU',colab=dict(gpuType=gpu,provenance=[]),
            kernelspec=dict(name='python3',display_name='Python 3')),cells=[
            dict(cell_type='markdown',metadata=dict(id=CELL+'-header'),source=INFO.splitlines(True)),
            dict(cell_type='code',metadata=dict(id=CELL),source=source(False,gpu).splitlines(True),outputs=[],execution_count=None)])
    NB.write_bytes(json.dumps(nb,ensure_ascii=False,indent=1).encode())
    (OUT/'README.md').write_text(INFO+'\n\n'+__doc__,encoding='utf8')
    print(NB)


def save(rs,folder):
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'records.json').write_text(json.dumps(rs,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    rows=[];table=[]
    for r in rs:
        name=r['strategy']
        pts=r['trace']
        for t in pts:
            rows.append(dict(method=name,step=t['step'],seconds=t['seconds'],residual=t['residual'],
                             before_round=t['before_round'],ls_relative=t['ls_relative'],
                             basis_rank=t.get('rank'),solution_rank=t.get('solution_rank'),coefficient_norm=t['coeff_norm']))
        best=min(pts,key=lambda t:t['residual'])
        other=next(x for x in rs if x['rank_cap']==r['rank_cap'] and x is not r)
        tab=dict(method=name,gpu=r['env']['gpu'],status=r['status'],rank_cap=r['rank_cap'],
                 steps=r['steps'],residual=r['dense_check'],before_round=pts[-1]['before_round'],
                 rounding_term=r['audit']['final_transformed_rounding_term'],
                 seconds=r['online'],ls_loop_seconds=r['stats']['ls_loop_seconds'],
                 best_k=best['step'],best_residual=best['residual'],basis_MiB=r['peak_basis_bytes']/2**20,
                 qr_MiB=r['stats']['qr_workspace_bytes']/2**20,peak_allocated_MiB=r['peak_allocated_bytes']/2**20,
                 forced_basis=r['stats']['local_round_stats']['forced_calls'],
                 forced_x=r['stats']['final_round_stats']['forced_calls'],
                 basis_equal=r['audit']['basis_sha256']==other['audit']['basis_sha256'],
                 selection_equal=r['stats']['selected_indices']==other['stats']['selected_indices'],
                 qr_max_gap=r['audit']['max_qr_residual_difference'])
        for power in range(2,9):
            t=next((t for t in pts if t['residual']<=10.**(-power)),{})
            tab[f'step_1e-{power}']=t.get('step')
            tab[f'sec_1e-{power}']=t.get('seconds')
        table.append(tab)
    for f,items in [('trace.csv',rows),('summary.csv',table)]:
        with (folder/f).open('w',encoding='utf-8-sig',newline='') as fd:
            w=csv.DictWriter(fd,fieldnames=list(items[0]))
            w.writeheader()
            w.writerows(items)


def write_summary(rs):
    pairs={r['strategy']:r for r in rs}
    lines=[INFO,'','## 实测结果','',
           '设备为 '+rs[0]['env']['gpu']+'，每种配置运行一次。左、右两图分别按秩上限比较。黑线表示无主草图，蓝线表示有主草图。图中实测点直接连线。',
           '', '![按迭代步数比较](comparison.png)', '', '![按净时间比较](time.png)', '',
           '| 秩上限 | 主草图 | 步数 | 重构前残差 | 重构后残差 | 在线净时间（秒） | 列生成及最小二乘（秒） | 在线峰值显存（GiB） |',
           '|---:|:---:|---:|---:|---:|---:|---:|---:|']
    notes=[]
    for cap in (200,343):
        a,b=(pairs[key+str(cap)] for key in ('sketch','plain'))
        for flag,r in zip(('有','无'),(a,b)):
            lines.append(f"| {cap} | {flag} | {r['steps']} | {r['trace'][-1]['before_round']:.6e} | {r['dense_check']:.6e} | {r['online']:.3f} | {r['stats']['ls_loop_seconds']:.3f} | {r['peak_allocated_bytes']/2**30:.3f} |")
        u={t['step']:t for t in a['trace'] if t['step']}
        pts=[(u[t['step']],t) for t in b['trace'] if t['step'] in u]
        pre=sum(t['before_round']<s['before_round'] for s,t in pts)
        post=sum(t['residual']<s['residual'] for s,t in pts)
        same=a['audit']['basis_sha256']==b['audit']['basis_sha256']
        sel=a['stats']['selected_indices']==b['stats']['selected_indices']
        basis_note='TT 基核逐字节相同' if same else 'TT 基核存在差异'
        orth_note='正交化方向完全一致' if sel else '正交化方向存在差异'
        notes.append(f"- 秩上限为 {cap} 时，两组的{basis_note}，{orth_note}。在 {len(pts)} 个共同的非初始检查点，无主草图组在重构前有 {pre} 次残差更小，重构后有 {post} 次。与有主草图相比，最终残差降低 {100*(1-b['dense_check']/a['dense_check']):.2f}%，净用时减少 {100*(1-b['online']/a['online']):.2f}%。")
    if all(r['status']=='iteration_limit' and r['dense_check']>r['config']['tol'] for r in rs):
        notes.extend(['','四组均达到 300 步上限，终止时的真实相对变换残差均高于停止容差 10⁻⁸。'])
    lines+=['']+notes+['','本次比较只取消主草图，两个分支仍保留辅助草图和随机化 TT 截断。无主草图分支在完整向量空间做 QR，额外工作区为 %.3f GiB。时间差只反映这组实现和设备。'% (pairs['plain343']['stats']['qr_workspace_bytes']/2**30),
           '', '## 数据与复核','',
           'summary.csv 汇总结果。trace.csv 中 before_round 表示计算系数后、TT 解重构前的完整相对变换残差，residual 表示重构后的真实相对变换残差。ls_relative 是各自最小二乘问题的相对残差，不能直接用来比较两种方法的精度。列生成及最小二乘时间包括每步生成系数矩阵的列、更新 QR 或草图、求解和计算该组相对残差，不含初始化。',
           '', 'records.json 保存原始记录。cpu_check 与 cpu_check_seven 仅用于小规模正确性检查。下列命令在实验脚本目录运行。已保存结果的笔记本可直接用 --export 重新提取数据。','', '~~~', __doc__.strip(),'~~~','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf8')


def export(path):
    raw=Path(path).read_bytes()
    cell=json.loads(raw)['cells'][-1]
    assert cell['metadata']['id']==CELL
    logs=''.join(''.join(o.get('text',[])) for o in cell['outputs'])
    rs=[]
    for name,h,b in re.findall(r'PAIR_RECORD (\w+) ([0-9a-f]{64}) ([A-Za-z0-9+/=]+)',logs):
        d=zlib.decompress(base64.b64decode(b,validate=True))
        assert hashlib.sha256(d).hexdigest()==h
        r=json.loads(d)
        assert r['strategy']==name
        rs.append(r)
    assert 'PAIR_VERIFIED' in logs and len(rs)==4
    gpu=rs[0]['config']['gpu_requested']
    assert ''.join(cell['source']).strip()==source(False,gpu).strip()
    validate(rs,False)
    if NB.exists() and NB.read_bytes()!=raw and json.loads(NB.read_bytes())['cells'][-1]['outputs']:
        raise RuntimeError('Working notebook already contains results')
    NB.write_bytes(raw)
    save(rs,OUT)
    write_summary(rs)
    return rs


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--prepare',choices=['L4','A100','T4'])
    a.add_argument('--check',action='store_true')
    a.add_argument('--check-seven',action='store_true')
    a.add_argument('--export',type=Path)
    args=a.parse_args()
    if args.check:
        ns={}
        exec(source(True,'CPU'),ns)
        save(ns['results'],OUT/'cpu_check')
    if args.check_seven:
        ns={}
        exec(source(True,'CPU',True),ns)
        save(ns['results'],OUT/'cpu_check_seven')
    if args.prepare:prepare(args.prepare)
    if args.export:export(args.export)
