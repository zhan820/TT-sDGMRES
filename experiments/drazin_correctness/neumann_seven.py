"""Seven-mode Neumann comparison in the existing L4 notebook.

python -B experiments/drazin_correctness/neumann_seven.py --check
python -B experiments/drazin_correctness/neumann_seven.py --steps
Run ONLY nt-seven-steps on Colab L4. Save the executed notebook in place.
python -B experiments/drazin_correctness/read_neumann_seven.py --cell nt-seven-steps
python -B experiments/drazin_correctness/plot_neumann_time.py --seven --audit
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile

from neumann_time import inputs, ROOT, NB, CHECK, LAUNCH

METHODS = ('dgmres','projected_tt_sdgmres','tt_sdgmres','tt_dgmres')
TITLE = r"""## 七维 Neumann 问题的四种解法

在 NVIDIA L4 上单独运行下方单元，按普通 DGMRES、投影 TT-sDGMRES、TT-sDGMRES、TT-DGMRES 的顺序执行。
$n=12,\ d=7,\ N=35\,831\,808$。重启长度为 40，停止阈值为 $10^{-8}$，TT 截断容差为 $10^{-12}$。
两个草图方法均取 $\ell=1$、草图行数 256、块秩 16、随机种子 0，算例种子 1729。
每种方法使用独立进程和双精度计算。累计时间包括初始计算、重启、停止检验、投影及原空间修正。
记录每次求解器核验时的原空间真实相对变换残差，额外诊断和最终稠密核验不计时。
每种方法使用 1200 秒软时限。到时完成当前步、解重构和残差核验，记录实测用时和达标状态。
"""

STEPS_TITLE = r"""## 七维 Neumann 问题的逐步真实残差与计时

只运行下方单元。沿用本节四种方法、NVIDIA L4 双精度环境及全部求解参数。
每个重启周期的第一步尚无候选解。在每个可用的候选点，记录原问题上的
$\|A(b-Ax_k)\|_2/\|Ab\|_2$。投影法先把候选解映回原空间。

- 横轴 seconds 和 1200 秒软时限只使用累计求解时间。建基、求解、重启、算法需要的解重构及停止检验都计入其中。
- extra_residual_seconds 只计曲线所需的额外重构、TT 截断、原空间映射与残差计算。算法已检验的点直接复用，投影法另计额外的原空间观测。
- logging_seconds 单列输出耗时。wall_seconds 为求解段实际经过时间，等于 solver_seconds 加额外残差检测和日志时间。
- verification_seconds 为求解返回后的独立全向量验算时间，另列。建模、预热、导出均不计入求解时间。显存峰值包括逐步检测的临时数组。
"""

MEASURE = r'''from pathlib import Path
import torch,sys,gc,re,json,platform,math,time
import solver,tt_ops as tt
import neumann_krylov_projection as proj
from problem import make_problem
root=Path(__file__).resolve().parent
method=sys.argv[1]
full=method=='dgmres'
projected=method=='projected_tt_sdgmres'
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
device='cuda'
assert torch.cuda.is_available() and re.search(r'\bL4\b',torch.cuda.get_device_name(0),re.I)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
env=dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),
         cuda=torch.version.cuda,python=platform.python_version(),dtype='float64',
         memory_bytes=torch.cuda.get_device_properties(0).total_memory)
cfg=json.loads((root/'settings.json').read_text())
stages=[]
def solve_once(method,p,options):
    result=solver.solve(method,p,options)
    metrics=result['metrics']
    details={key:metrics[key] for key in ('projection_count','arnoldi_round_calls','max_tt_rank',
              'breakdown_events','peak_basis_bytes','peak_persistent_solver_bytes','diagnostic_seconds')}
    hist=result['model_history']
    for key in ('extra_residual_seconds','logging_seconds','extra_residual_count',
                'certification_matvec_calls','reconstruction_round_calls'):
        if key in metrics:
            details[key]=metrics[key]
    details.update(steps=result['iterations'],cycles=result['cycles'],status=result['status'],
                   rank_deficient=sum(v['small_rank']<v['correction_dim'] for v in hist),
                   least_squares=len(hist),seconds=result['seconds'],dims=list(p['dims']))
    stages.append(details)
    return result
proj.solve=solve_once
def prepare(n,d):
    p=make_problem(n=n,order=d,seed=1729,device=device,with_full=False,cp_rank=4)
    if full:
        p['b_full']=tt.to_dense(p['b_tt'])
        p['metadata']['full_vectors_constructed']=True
    return p
def run(p,monitor):
    if projected:
        data={k:p[k] for k in ('b_tt','A_mpo','dims','index')}
        return proj.project_solve(data,None,cfg,inner='sketch',monitor=monitor)
    return solve_once(method,p,dict(cfg,record_checks=monitor))
print('Warmup',method,env['gpu'],flush=True)
warm=run(prepare(6,3),False)
assert warm['converged']
warm_value=warm['true_residual'] if projected else warm['true_relative_residual']
del warm
stages.clear()
gc.collect()
if device=='cuda': torch.cuda.empty_cache()
n,d=12,7
p=prepare(n,d)
assert p['index']==1 and tuple(p['dims'])==(n,)*d
gc.collect()
if device=='cuda':
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
print('Start',method,'N =',n**d,flush=True)
r=run(p,True)
if device=='cuda': torch.cuda.synchronize()
peak=torch.cuda.max_memory_allocated() if device=='cuda' else 0
if projected:
    trace=r['trace']
    steps=r['compressed_steps']+r['correction_steps']
    alg_time=r['elapsed_seconds']
    extra={k:r[k] for k in ('compressed_steps','correction_steps','projected_start_residual',
                        'constant_component','start_ranks','reduced_dims','setup_seconds')}
    verified=r['true_residual']
else:
    trace=[{key:t[key] for key in ('cycle','total_arnoldi_steps','seconds',
                 'true_relative_residual','record_kind','extra_residual_seconds','logging_seconds')
                 if key in t} for t in r['true_residual_history']]
    steps=r['iterations']
    alg_time=r['seconds']
    extra={}
    verified=r['true_relative_residual']
assert all(a['seconds']<b['seconds'] and a['total_arnoldi_steps']<=b['total_arnoldi_steps']
           for a,b in zip(trace,trace[1:]))
assert steps==sum(s['steps'] for s in stages)
assert steps==trace[-1]['total_arnoldi_steps']
print('Verifying',method,steps,verified,flush=True)
# A separate dense stencil check is never used by a TT solver.
if device=='cuda': torch.cuda.synchronize()
verification_start=time.perf_counter()
x=r['solution'] if full else tt.to_dense(r['solution'])
A=p['A_operator']
b=p['b_full'] if full else tt.to_dense(p['b_tt'])
norm=torch.linalg.vector_norm
direct=float(norm(A@(b-A@x))/norm(A@b))
ref=tt.to_dense(p['x_reference_tt'])
err=float(norm(x-ref)/norm(ref))
if device=='cuda': torch.cuda.synchronize()
verification_seconds=time.perf_counter()-verification_start
assert abs(direct-verified)<5e-12, (direct,verified)
if r['converged'] and direct<=cfg['tol']:
    status='converged'
elif alg_time>=cfg['time_limit_seconds'] or any(s['status']=='time_limit' for s in stages):
    status='time_limit'
else:
    status='not_converged'
out=dict(method=method,seed=cfg['seed'],environment=env,settings=cfg,
         warmup_residual=warm_value,problem=p['metadata'],status=status,
         iterations=steps,cycles=r['cycles'],check_seconds=trace[-1]['seconds'],
         solver_seconds=alg_time,diagnostic_seconds=sum(s['diagnostic_seconds'] for s in stages),
         true_relative_residual=verified,dense_check=direct,relative_solution_error=err,
         peak_allocated_bytes=peak,peak_basis_bytes=max(s['peak_basis_bytes'] for s in stages),
         max_tt_rank=max(s['max_tt_rank'] for s in stages),
         projection_count=sum(s['projection_count'] for s in stages),
         arnoldi_round_calls=sum(s['arnoldi_round_calls'] for s in stages),
         diagnostics=stages,trace=trace,**extra)
if cfg['record_true_each_step']:
    probe=sum(s['extra_residual_seconds'] for s in stages)
    logs=sum(s['logging_seconds'] for s in stages)
    assert math.isclose(out['diagnostic_seconds'],probe+logs,abs_tol=1e-8)
    assert math.isclose(trace[-1]['extra_residual_seconds'],probe,abs_tol=1e-8)
    assert math.isclose(trace[-1]['logging_seconds'],logs,abs_tol=1e-8)
    if projected:
        assert math.isclose(r['diagnostic_seconds'],out['diagnostic_seconds'],abs_tol=1e-8)
    out.update(extra_residual_seconds=probe,logging_seconds=logs,
               extra_residual_count=sum(s['extra_residual_count'] for s in stages),
               wall_seconds=alg_time+out['diagnostic_seconds'],
               verification_seconds=verification_seconds)
    print('TIMING',method,'at_check',out['check_seconds'],'solver',alg_time,
          'extra_residual',probe,'logging',logs,'wall',out['wall_seconds'],
          'verification',verification_seconds,flush=True)
buf=json.dumps(out,separators=(',',':'),allow_nan=False)
(root/(method+'.json')).write_text(buf)
print('Done',method,status,trace[-1],'solution error',err,flush=True)
'''


def replace_one(code,anchor,new):
    if code.count(anchor)!=1:
        raise ValueError(anchor)
    return code.replace(anchor,new)


def timed_steps(files):
    """Instrument the existing seven-mode solver without changing its algebra."""
    s=files['solver.py']
    # Keep algorithmic checks charged. Only the additional observer, probes
    # for non-check candidates, and progress output have excluded timers.
    s=replace_one(s,'    diagnostic_seconds = 0.0','''    extra_residual_seconds = logging_seconds = 0.0
    extra_residual_count = 0
    observer = config.get('original_space_observer')
    def emit(*args):
        nonlocal logging_seconds
        t0=time.perf_counter()
        print(*args,flush=True)
        logging_seconds += time.perf_counter()-t0

    def probe(base, vectors, coeffs, candidate=None):
        nonlocal extra_residual_seconds,extra_residual_count
        _sync(device)
        t0=time.perf_counter()
        if candidate is None:
            candidate=reconstruct(base,vectors,coeffs,diagnostic=True)
        if observer is not None:
            # For a reduced/correction solve the only extra curve value is
            # the one in the original space. The stage norm is not a substitute.
            value=observer(candidate)
        else:
            # Same unrounded operator chain used by transformed(), without
            # charging diagnostic products to certification_matvec_calls.
            g_diag=add(rhs_data,matvec(candidate),-1.)
            for _ in range(a):
                g_diag=matvec(g_diag)
            value=float(norm(g_diag))/denominator
            del g_diag
        del candidate
        _sync(device)
        extra_residual_seconds += time.perf_counter()-t0
        extra_residual_count += 1
        return value

    def stamp(point):
        point.update(extra_residual_seconds=extra_residual_seconds,
                     logging_seconds=logging_seconds)
        true_history.append(point)
''')
    s=replace_one(s,'return time.perf_counter()-started-diagnostic_seconds',
                  'return time.perf_counter()-started-extra_residual_seconds-logging_seconds')
    s=replace_one(s,"true_history.append(dict(history[-1], record_kind='initial'))",
                  "stamp(dict(history[-1],record_kind='initial'))")
    s=replace_one(s,'''                log_start=time.perf_counter()
                print('STEP',method,cycle+1,j,total_steps,round(clock_snapshot,3),'maxrank',stats['max_tt_rank'],flush=True)
                diagnostic_seconds += time.perf_counter()-log_start''',
                  '''                emit('STEP',method,cycle+1,j,total_steps,round(clock_snapshot,3),'maxrank',stats['max_tt_rank'],
                     'extra_s',round(extra_residual_seconds,3))''')
    a=s.index('                _sync(device)\n                diagnostic_started = ')
    b=s.index('            if check_now:',a)
    s=s[:a]+'''                # Timestamp immediately before the optional reconstruction.
                point_seconds=elapsed()
                value=probe(base,basis[:k],y)
                emit('PROBE',method,cycle+1,total_steps,point_seconds,value,extra_residual_seconds)
                stamp(dict(cycle=cycle+1,arnoldi_step=j,correction_dim=k,
                           total_arnoldi_steps=total_steps,true_relative_residual=value,
                           seconds=point_seconds,record_kind='diagnostic'))
'''+s[b:]
    a=s.index("                    true_history.append(dict(history[-1], record_kind='solver_check'))")
    b=s.index('                last_candidate, cycle_k = candidate, k',a)
    s=s[:a]+'''                    if observer is not None:
                        original_value=probe(None,None,None,candidate)
                    else:
                        original_value=actual/denominator
                    emit('CHECK',method,cycle+1,total_steps,history[-1]['seconds'],
                         original_value,extra_residual_seconds)
                    stamp(dict(history[-1],record_kind='solver_check',
                               true_relative_residual=original_value))
'''+s[b:]
    s=replace_one(s,"    stats['diagnostic_seconds'] = diagnostic_seconds",
                  """    diagnostic_seconds=extra_residual_seconds+logging_seconds
    stats.update(extra_residual_seconds=extra_residual_seconds,logging_seconds=logging_seconds,
                 extra_residual_count=extra_residual_count,diagnostic_seconds=diagnostic_seconds)""")
    files['solver.py']=s
    p=files['neumann_krylov_projection.py']
    p=replace_one(p,'cfg = dict(config, record_true_each_step=False,record_checks=monitor)',
                  'cfg = dict(config,record_true_each_step=monitor,record_checks=monitor)')
    p=replace_one(p,'    excluded = 0.', '    excluded = extra_total = log_total = 0.')
    p=replace_one(p,"true_relative_residual=1., record_kind='initial'",
                  "true_relative_residual=1.,record_kind='initial',extra_residual_seconds=0.,logging_seconds=0.")
    p=replace_one(p,'        nonlocal excluded,cycles\n        measurements = []',
                  '        nonlocal excluded,cycles,extra_total,log_total')
    p=replace_one(p,'            measurements.append(float(tt.norm(g))/denom)',
                  '            return float(tt.norm(g))/denom')
    a=p.index("        excluded += result['metrics']['diagnostic_seconds']")
    b=p.index("        cycles += result['cycles']",a)
    p=p[:a]+'''        metrics=result['metrics']
        if monitor:
            for item in result['true_residual_history'][1:]:
                history.append(dict(cycle=cycles+item['cycle'],
                    total_arnoldi_steps=offset+item['total_arnoldi_steps'],
                    seconds=before+item['seconds'],true_relative_residual=item['true_relative_residual'],
                    extra_residual_seconds=extra_total+item['extra_residual_seconds'],
                    logging_seconds=log_total+item['logging_seconds'],
                    record_kind='diagnostic' if item['record_kind']=='diagnostic' else 'projected_check'))
        extra_total += metrics['extra_residual_seconds']
        log_total += metrics['logging_seconds']
        excluded = extra_total+log_total
'''+p[b:]
    p=replace_one(p,"seconds=elapsed,true_relative_residual=rel,record_kind='solver_check'",
                  """seconds=elapsed,true_relative_residual=rel,record_kind='solver_check',
                            extra_residual_seconds=extra_total,logging_seconds=log_total""")
    files['neumann_krylov_projection.py']=p
    files['settings.json']=json.dumps(dict(json.loads(files['settings.json']),record_true_each_step=True))
    return files


def files7(steps=False):
    files=inputs()
    settings=dict(json.loads(files['settings.json']),window=1,record_true_each_step=False)
    files['settings.json']=json.dumps(settings)
    s=files['solver.py']
    s=replace_one(s,"trace_true = bool(config.get('record_true_each_step', False))",
                   "trace_true = bool(config.get('record_checks', False))")
    s=replace_one(s,"if trace_true and not check_now:",
                   "if trace_true and config.get('record_true_each_step',False) and not check_now:")
    # For a=1 the first step of a new cycle has no DGMRES candidate.
    # Defer a timeout at that step to the first eligible stopping check.
    s=replace_one(s,'''                if j <= a:
                    if elapsed() >= time_limit:
                        timed_out = True
                        break
                    continue''','''                if j <= a:
                    continue''')
    s=replace_one(s,"                    log_start = time.perf_counter()",'''                    log_start = time.perf_counter()
                    if 'original_space_observer' in config:
                        config['original_space_observer'](candidate)''')
    s=replace_one(s,"            raw = matvec(basis[j0])",'''            if trace_true and j%5==0:
                clock_snapshot=elapsed()
                log_start=time.perf_counter()
                print('STEP',method,cycle+1,j,total_steps,round(clock_snapshot,3),'maxrank',stats['max_tt_rank'],flush=True)
                diagnostic_seconds += time.perf_counter()-log_start
            raw = matvec(basis[j0])''')
    files['solver.py']=s
    p=(ROOT/'neumann_krylov_projection.py').read_text(encoding='utf8')
    p=replace_one(p,"cfg = dict(config, record_true_each_step=monitor)",
                  "cfg = dict(config, record_true_each_step=False,record_checks=monitor)")
    p=replace_one(p,"        result = solve('tt_sdgmres',data,settings)",
                  """        settings = dict(settings,time_limit_seconds=max(1.e-6,config['time_limit_seconds']-before))
        result = solve('tt_sdgmres',data,settings)""")
    p=replace_one(p,"    if initial > cfg['tol']:", "    if initial > cfg['tol'] and clock()<cfg['time_limit_seconds']:")
    files['neumann_krylov_projection.py']=p
    # Avoid retaining discarded singular vectors. For a wide unfolding, a
    # thin QR of its transpose reduces the SVD to a square matrix.
    ops=files['tt_ops.py']
    ops=replace_one(ops,'''        u, s, vh = torch.linalg.svd(core.reshape(core.shape[0], -1), full_matrices=False)
        keep = _rank(s, delta)
        result[mu] = vh[:keep].reshape(keep, core.shape[1], core.shape[2])''','''        mat=core.reshape(core.shape[0],-1)
        if mat.shape[0]>=64 and mat.shape[1]>=3*mat.shape[0]:
            q,r=torch.linalg.qr(mat.T,mode='reduced')
            u,s,vh=torch.linalg.svd(r.T,full_matrices=False)
            keep=_rank(s,delta)
            right=vh[:keep]@q.T
            del q,r
        else:
            u,s,vh=torch.linalg.svd(mat,full_matrices=False)
            keep=_rank(s,delta)
            right=vh[:keep].clone() if keep<vh.shape[0] else vh
        result[mu]=right.reshape(keep,core.shape[1],core.shape[2])''')
    files['tt_ops.py']=ops
    files['measure.py']=MEASURE
    if steps:
        timed_steps(files)
    for name,code in files.items():
        if name.endswith('.py'):compile(code,name,'exec')
    return files


def append(steps=False):
    original=NB.read_bytes()
    doc=json.loads(original)
    key='nt-seven-steps' if steps else 'nt-seven'
    title=STEPS_TITLE if steps else TITLE
    src=CHECK+"""from pathlib import Path
import hashlib,subprocess
work=Path('/content/tt_neumann_seven')
work.mkdir(exist_ok=True)
files = """+repr(files7(steps))+"""
for filename,source in files.items():
    (work/filename).write_text(source,encoding='utf-8')
"""+LAUNCH+'\n'+"methods="+repr(METHODS)+"""
def run_seven(methods):
    failures=[]
    for name in methods:
        try:
            capture(name)
        except RuntimeError as err:
            failures.append(name)
            print('SEVEN_FAILED',name,str(err),flush=True)
    print('SEVEN_FINISHED',failures,flush=True)
run_seven(methods)
"""
    if steps:
        src=src.replace('/content/tt_neumann_seven','/content/tt_neumann_seven_steps')
    compile(src,key,'exec')
    new_cells=[dict(cell_type='markdown',metadata=dict(id=key+'-header'),source=title.splitlines(True)),
               dict(cell_type='code',metadata=dict(id=key),source=src.splitlines(True),
                    execution_count=None,outputs=[])]
    existing=[c for c in doc['cells'] if c['metadata'].get('id')==key]
    if existing:
        if len(existing)!=1 or existing[0].get('outputs') or doc['cells'][-2]['metadata'].get('id')!=key+'-header':
            raise RuntimeError('Preserving existing measurements')
        doc['cells'][-2:]=new_cells
    else:
        doc['cells']+=new_cells
    data=json.dumps(doc,ensure_ascii=False,indent=1).encode('utf8')
    assert json.loads(data)['cells'][:-2]==json.loads(original)['cells'][:len(doc['cells'])-2]
    assert NB.read_bytes()==original
    tmp=NB.with_suffix('.ipynb.tmp')
    tmp.write_bytes(data)
    tmp.replace(NB)
    print('Appended',len(data),hashlib.sha256(data).hexdigest())


def check(steps=True):
    files=files7(steps)
    files['measure.py']=replace_one(MEASURE,"device='cuda'\nassert torch.cuda.is_available() and re.search(r'\\bL4\\b',torch.cuda.get_device_name(0),re.I)","device='cpu'")
    files['measure.py']=files['measure.py'].replace('torch.cuda.get_device_name(0)',"'small CPU check'").replace('torch.cuda.get_device_properties(0).total_memory','0').replace('n,d=12,7','n,d=10,3')
    with tempfile.TemporaryDirectory() as wd:
        for name,src in files.items():
            (Path(wd)/name).write_text(src,encoding='utf8')
        for method in METHODS:
            proc=subprocess.run([sys.executable,'-B','measure.py',method],cwd=wd,capture_output=True,text=True)
            if proc.returncode:
                raise RuntimeError(proc.stdout+proc.stderr)
            r=json.loads((Path(wd)/(method+'.json')).read_text())
            print(method,r['status'],r['dense_check'],r['iterations'],len(r['trace']),flush=True)
            assert r['status']=='converged' and r['dense_check']<=1e-8
            if steps:
                projected=method=='projected_tt_sdgmres'
                assert len(r['trace'])==r['iterations']-r['cycles']+1+int(projected)
                assert r['extra_residual_seconds']>0 and r['logging_seconds']>0
                assert r['extra_residual_count']==sum(x['record_kind'] in ('projected_check','diagnostic') for x in r['trace'])
                for field in ('extra_residual_seconds','logging_seconds'):
                    assert all(a[field]<=b[field] for a,b in zip(r['trace'],r['trace'][1:]))
                assert abs(r['wall_seconds']-r['extra_residual_seconds']-r['logging_seconds']-r['solver_seconds'])<1e-8
        subprocess.run([sys.executable,'-B','-c',"""import torch,tt_ops as t
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
torch.manual_seed(3)
v=[torch.randn(i,9,j) for i,j in zip([1,9,72,70,9],[9,72,70,9,1])]
x=t.to_dense(v)
assert float(torch.linalg.vector_norm(x-t.to_dense(t.round_tt(v,1e-12)))/torch.linalg.vector_norm(x))<1e-12
print('QR/SVD check passed')"""],cwd=wd,check=True)
        if steps:
            subprocess.run([sys.executable,'-B','-c',"""import json,torch,solver,time,contextlib,io
from problem import make_problem
torch.set_num_threads(2)
cfg=dict(json.load(open('settings.json')),m=4,max_cycles=1,record_checks=True,time_limit_seconds=0.25)
p=make_problem(n=6,order=3,seed=1729,device='cpu',cp_rank=4,with_full=True)
p['b_full']=p['b_dense']
def slow_observer(candidate):
    time.sleep(.10)
    return 1.0
with contextlib.redirect_stdout(io.StringIO()):
    ref=solver.solve('dgmres',p,dict(cfg,record_true_each_step=False))
    t0=time.perf_counter()
    guarded=solver.solve('dgmres',p,dict(cfg,original_space_observer=slow_observer))
    elapsed=time.perf_counter()-t0
stats=guarded['metrics']
assert ref['iterations']==guarded['iterations']==5
assert torch.equal(ref['solution'],guarded['solution'])
assert ref['metrics']['certification_matvec_calls']==stats['certification_matvec_calls']
assert guarded['seconds']<cfg['time_limit_seconds']<stats['extra_residual_seconds']
assert abs(stats['total_seconds']-elapsed)<.05
print('Timer test: wall, extra, net',elapsed,stats['extra_residual_seconds'],guarded['seconds'])"""],cwd=wd,check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--append',action='store_true')
    parser.add_argument('--steps',action='store_true',help='Install the seven-mode per-candidate timing cell')
    args=parser.parse_args()
    if args.check: check()
    if args.append or args.steps: append(args.steps)
    if not args.check and not args.append and not args.steps:parser.print_help()
