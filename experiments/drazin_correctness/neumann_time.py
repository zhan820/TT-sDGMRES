"""Build an isolated Colab job from frozen Neumann kernels. No local GPU run.

python -B experiments/drazin_correctness/neumann_time.py
python -B experiments/drazin_correctness/neumann_time.py --append-projection
python -B experiments/drazin_correctness/neumann_time.py --check-projection
python -B experiments/drazin_correctness/neumann_time.py --append-window
Open Neumann_12pow5_L4.ipynb in Colab on L4 and run all cells once.
If other traces are present, execute only the new measurement cell.
Each completed method emits an independent compact, checksummed trace.
"""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
SCALING = ROOT.parent / 'storage_scaling'
NB = ROOT / 'Neumann_12pow5_L4.ipynb'
INTRO = """# 实验一 · 五维 Neumann–Poisson 问题的收敛时间

每维 12 个网格点，方程维数 248832。请在 NVIDIA L4 上依次执行全部单元。
普通 DGMRES 采用矩阵自由差分，两种 TT 方法采用相同算子的 TT 表示。
使用双精度，算例种子 1729，草图种子 0，重启长度 40，窗口 2，草图行数 256，块秩 16。
TT 基与解的截断容差均为 $10^{-12}$。停止阈值为 $10^{-8}$。

每个可用迭代点记录 $\\|A(b-Ax)\\|_2/\\|Ab\\|_2$ 和同步后的累计求解秒数。
计时包含重启和算法自身的残差核验，扣除额外的逐步诊断时间。
建模、预热、最终解误差核查和导出单独进行。各方法计时一次。
"""
CHECK = '''import torch, re, platform, json, sys
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable. Select NVIDIA L4.')
name = torch.cuda.get_device_name(0)
print('GPU:', name, flush=True)
if not re.search(r"\\bL4\\b", name, re.I):
    raise RuntimeError('NVIDIA L4 required. No solver started.')
print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda, 'float64', flush=True)
'''
RUN = '''import json, math, torch, sys, time, hashlib, gc, platform, re
from pathlib import Path
from problem import make_problem
from solver import solve
import tt_ops as tt

here = Path(__file__).resolve().parent
method = sys.argv[1]
assert method in ('dgmres','tt_sdgmres','tt_dgmres')
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
assert torch.cuda.is_available() and re.search(r"\\bL4\\b",torch.cuda.get_device_name(0),re.I)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
env=dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),
         cuda=torch.version.cuda,python=platform.python_version(),dtype='float64',
         memory_bytes=torch.cuda.get_device_properties(0).total_memory)
cfg=json.loads((here/'settings.json').read_text())
full = method == 'dgmres'
def prepare(n,d):
    p=make_problem(n=n,order=d,seed=1729,device='cuda',with_full=full,cp_rank=4)
    if full: p['b_full']=p['b_dense']
    return p
print('Warmup',method,env['gpu'],flush=True)
w=solve(method,prepare(6,3),dict(cfg,record_true_each_step=False))
assert w['converged']
warm=w['true_relative_residual']
del w
gc.collect()
torch.cuda.empty_cache()
p=prepare(12,5)
assert p['index']==1 and tuple(p['dims'])==(12,)*5
torch.cuda.synchronize()
print('Start',method,'N = 248832',flush=True)
res=solve(method,p,cfg)
trace=[{k:v[k] for k in ('cycle','total_arnoldi_steps','seconds','true_relative_residual','record_kind')}
       for v in res['true_residual_history']]
assert all(a['seconds']<b['seconds'] and a['total_arnoldi_steps']<b['total_arnoldi_steps']
           for a,b in zip(trace,trace[1:]))
assert len(trace)==1+len(res['model_history'])
assert trace[-1]['total_arnoldi_steps']==res['solution_arnoldi_step']
x=res['solution'] if full else tt.to_dense(res['solution'])
ref=tt.to_dense(p['x_reference_tt'])
A=p['A_operator']
b=tt.to_dense(p['b_tt'])
norm=torch.linalg.vector_norm
direct=float(norm(A@(b-A@x))/norm(A@b))
err=float(norm(x-ref)/norm(ref))
end=trace[-1]
assert abs(direct-end['true_relative_residual'])<5e-12
out=dict(method=method,seed=cfg['seed'],environment=env,settings=cfg,
         warmup_residual=warm,problem=p['metadata'],status=res['status'],
         iterations=res['iterations'],cycles=res['cycles'],check_seconds=end['seconds'],
         solver_seconds=res['seconds'],diagnostic_seconds=res['metrics']['diagnostic_seconds'],
         true_relative_residual=res['true_relative_residual'],dense_check=direct,
         relative_solution_error=err,trace=trace)
buf=json.dumps(out,separators=(',',':'),allow_nan=False)
(here/(method+'.json')).write_text(buf)
print('Done',method,res['status'],end,'solution error',err,flush=True)
'''
LAUNCH = '''def capture(method):
    proc = subprocess.Popen([sys.executable, str(work/'measure.py'),method],cwd=work,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in proc.stdout:
        print(line,end='',flush=True)
    if proc.wait():
        raise RuntimeError(method+' did not finish')
    buf=(work/(method+'.json')).read_bytes()
    print('NEUMANN_RESULT',method,hashlib.sha256(buf).hexdigest(),flush=True)
    print(buf.decode(),flush=True)
    print('NEUMANN_END',method,flush=True)
'''


def inputs():
    plan=json.loads((SCALING/'experiment_plan.json').read_text(encoding='utf-8'))
    files={}
    for filename in ('problem.py','solver.py','tt_ops.py'):
        raw=((ROOT if filename=='tt_ops.py' else SCALING)/filename).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==plan['sources'][filename]
        files[filename]=raw.decode('utf-8')
    # Print one brief progress line per actual solver check, outside charged time.
    anchor='                last_candidate, cycle_k = candidate, k'
    assert files['solver.py'].count(anchor)==1
    files['solver.py']=files['solver.py'].replace(anchor,'''                if trace_true:
                    log_start = time.perf_counter()
                    print('CHECK',method,cycle+1,total_steps,round(history[-1]['seconds'],4),actual/denominator,flush=True)
                    diagnostic_seconds += time.perf_counter()-log_start
'''+anchor)
    files['settings.json']=json.dumps(dict(plan['settings'],seed=0,record_true_each_step=True))
    files['measure.py']=RUN
    return files


PROJ_RUN = '''import gc,json,platform,re,sys,torch
from pathlib import Path
from neumann_krylov_projection import project_solve, make_problem, tt
here=Path(__file__).resolve().parent
method=sys.argv[1]
assert method in ('direct_projection','projected_tt_sdgmres')
mode='direct' if method=='direct_projection' else 'sketch'
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
assert torch.cuda.is_available() and re.search(r"\\bL4\\b",torch.cuda.get_device_name(0),re.I)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
env=dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),
         cuda=torch.version.cuda,python=platform.python_version(),dtype='float64',
         memory_bytes=torch.cuda.get_device_properties(0).total_memory)
cfg=json.loads((here/'settings.json').read_text())
def prepare(n,d):
    p=make_problem(n=n,order=d,seed=1729,device='cuda',with_full=False,cp_rank=4)
    return {k:p[k] for k in ('A_mpo','b_tt','dims','index')},p
print('Warmup',method,env['gpu'],flush=True)
warm=project_solve(prepare(6,3)[0],None,cfg,inner=mode)
assert warm['converged'],warm['true_residual']
warm_value=warm['true_residual']
del warm
gc.collect()
torch.cuda.empty_cache()
problem,p=prepare(12,5)
assert problem['index']==1 and tuple(problem['dims'])==(12,)*5
print('Start',method,'N = 248832',flush=True)
res=project_solve(problem,None,cfg,inner=mode,monitor=True)
trace=res.pop('trace')
assert all(a['seconds']<b['seconds'] and a['total_arnoldi_steps']<=b['total_arnoldi_steps']
           for a,b in zip(trace,trace[1:]))
x=tt.to_dense(res.pop('solution'))
ref=tt.to_dense(p['x_reference_tt'])
A=p['A_operator']
b=tt.to_dense(p['b_tt'])
norm=torch.linalg.vector_norm
direct=float(norm(A@(b-A@x))/norm(A@b))
err=float(norm(x-ref)/norm(ref))
assert abs(direct-trace[-1]['true_relative_residual'])<5e-12
out=dict(method=method,seed=cfg['seed'],environment=env,settings=cfg,
         warmup_residual=warm_value,problem=p['metadata'],
         status='converged' if res['converged'] and direct<=cfg['tol'] else 'not_converged',
         iterations=res['compressed_steps']+res['correction_steps'],
         check_seconds=res['elapsed_seconds'],solver_seconds=res['elapsed_seconds'],
         true_relative_residual=res['true_residual'],dense_check=direct,
         relative_solution_error=err,trace=trace,**res)
buf=json.dumps(out,separators=(',',':'),allow_nan=False)
(here/(method+'.json')).write_text(buf)
print('Done',method,out['status'],trace[-1],'solution error',err,flush=True)
'''


def projection_files():
    files = inputs()
    files['neumann_krylov_projection.py'] = (ROOT/'neumann_krylov_projection.py').read_text(encoding='utf-8')
    files['measure.py'] = PROJ_RUN
    for anchor, call in [('                relative_diag = float(norm(residual_diag))/denominator',
                          "                config['original_space_observer'](candidate_diag)"),
                         ('                    log_start = time.perf_counter()',
                          "                    config['original_space_observer'](candidate)")]:
        assert files['solver.py'].count(anchor)==1
        files['solver.py']=files['solver.py'].replace(anchor,anchor+'\n'+call)
    for name,source in files.items():
        if name.endswith('.py'):
            compile(source,name,'exec')
    return files


def append_projection():
    original=NB.read_bytes()
    doc=json.loads(original)
    if any(c['metadata'].get('id')=='nt-projection' for c in doc['cells']):
        raise RuntimeError('Projection already included')
    title="""## 张量积投影与原空间残差核验

仅运行下方单元。必须使用 NVIDIA L4。前三种方法的已有输出予以保留。
紫线在各模空间中加入常数方向，压缩后执行 TT-sDGMRES，必要时回到原空间修正。
每个残差点都在原空间计算。累计时间包含模基构造、投影、求解、重构、最终核验和修正。
独立报告不加入常数方向时的投影直接解，若直接达标，记录零次迭代。
"""
    src=CHECK+"""from pathlib import Path
import hashlib, subprocess
work=Path('/content/tt_neumann_projection')
work.mkdir(exist_ok=True)
files = """+repr(projection_files())+"""
for filename,source in files.items():
    (work/filename).write_text(source,encoding='utf-8')
"""+LAUNCH+"\ncapture('direct_projection')\ncapture('projected_tt_sdgmres')\n"
    compile(src,'projection','exec')
    doc['cells'] += [dict(cell_type='markdown',metadata=dict(id='nt-projection-header'),source=title.splitlines(True)),
                     dict(cell_type='code',metadata=dict(id='nt-projection'),source=src.splitlines(True),
                          execution_count=None,outputs=[])]
    assert doc['cells'][:-2]==json.loads(original)['cells']
    assert NB.read_bytes()==original
    NB.write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding='utf-8')
    print('Retained',len(doc['cells'])-2,'cells. Appended projection check and run instructions.')


def check_projection():
    import tempfile, subprocess, sys
    with tempfile.TemporaryDirectory() as directory:
        for name,source in projection_files().items():
            (Path(directory)/name).write_text(source,encoding='utf-8')
        subprocess.run([sys.executable, '-B', '-c', """import torch, json
from neumann_krylov_projection import project_solve,make_problem
torch.set_num_threads(2)
cfg=json.load(open('settings.json'))
for n in (6,10):
    p=make_problem(n=n,order=3,seed=1729,device='cpu',cp_rank=4)
    for method in ('direct','sketch'):
        r=project_solve(p,None,cfg,inner=method,monitor=True)
        t=r['trace']
        print(n,method,r['compressed_steps'],r['correction_steps'],r['true_residual'],len(t))
        assert r['converged'] and all(a['seconds']<b['seconds'] for a,b in zip(t,t[1:]))
        assert abs(t[-1]['true_relative_residual']-t[-2]['true_relative_residual'])<1e-12 or len(t)==2
        if method=='sketch':
            assert len(t)==r['compressed_steps']+r['correction_steps']-r['cycles']+2
"""],cwd=directory,check=True)


def window_files():
    """Reuse the archived solvers and diagnostics. Change only the window."""
    files=projection_files()
    settings=json.loads(files['settings.json'])
    assert settings['window']==2
    files['settings.json']=json.dumps(dict(settings,window=1))
    # Only the projected solver supplies an extra observer for the original space.
    solver=files['solver.py']
    for cand in ('candidate_diag','candidate'):
        line="config['original_space_observer']("+cand+")"
        assert solver.count(line)==1
        solver=solver.replace(line,"if 'original_space_observer' in config: "+line)
    files['solver.py']=solver
    # Store statistics already collected by the existing solver. No extra
    # decompositions or device operations in the timed Arnoldi loop.
    report="""
import solver
details=[]
original_solve=solver.solve
def measured_solve(method,data,settings):
    assert settings['window']==1
    result=original_solve(method,data,settings)
    s=result['metrics']
    history=result['model_history']
    info={k:s[k] for k in ('projection_count','arnoldi_round_calls','max_tt_rank','breakdown_events')}
    info.update(dims=list(data['dims']), steps=result['iterations'], cycles=result['cycles'],
                deficient=sum(h['small_rank']<h['correction_dim'] for h in history),
                smallest_sigma=min((h['small_sigma_min'] for h in history),default=None),
                checked_steps=[h['total_arnoldi_steps'] for h in result['history'][1:]])
    details.append(info)
    return result
"""
    blue=RUN.replace("res=solve(method,p,cfg)",report+"\nres=measured_solve(method,p,cfg)")
    purple=PROJ_RUN.replace("res=project_solve(problem,None,cfg,inner=mode,monitor=True)",
                           report+"\nimport neumann_krylov_projection as projection_module\n"
                           "projection_module.solve=measured_solve\n"
                           "res=project_solve(problem,None,cfg,inner=mode,monitor=True)")
    for name,code in [('measure_blue.py',blue),('measure_purple.py',purple)]:
        assert code.count('buf=json.dumps(out,')==1 and code.count(report)==1
        files[name]=code.replace('buf=json.dumps(out,',"""assert sum(item['steps'] for item in details)==out['iterations']
out['diagnostics']=details
buf=json.dumps(out,""")
    files['measure.py']="""import sys,runpy
from pathlib import Path
name={'tt_sdgmres':'measure_blue.py','projected_tt_sdgmres':'measure_purple.py'}[sys.argv[1]]
runpy.run_path(str(Path(__file__).with_name(name)),run_name='__main__')
"""
    for name,src in files.items():
        if name.endswith('.py'):
            compile(src,name,'exec')
    return files


def append_window():
    original=NB.read_bytes()
    doc=json.loads(original)
    ids=[c['metadata']['id'] for c in doc['cells']]
    if 'nt-window1' in ids or 'nt-projection' not in ids:
        raise RuntimeError('Expected the completed projection notebook without a window run')
    from read_neumann_time import captures
    assert len(captures(original))==5
    title="""## 正交化窗口对比

在 NVIDIA L4 上单独执行下方单元。先运行投影 TT-sDGMRES，再运行 TT-sDGMRES。
两种方法均取 $\\ell=1$。对照组使用前面已记录的 $\\ell=2$ 结果。其余参数相同。
比较各方法在原问题上达到真实相对变换残差 $10^{-8}$ 的累计时间。
计入建基、投影、求解、重构、修正与停止检验，额外的逐步诊断单独计时。
"""
    source=CHECK+"""from pathlib import Path
import hashlib, subprocess
work=Path('/content/tt_neumann_window1')
work.mkdir(exist_ok=True)
files = """+repr(window_files())+"""
for filename,source in files.items():
    (work/filename).write_text(source,encoding='utf-8')
print('Window = 1',flush=True)
"""+LAUNCH+"\ncapture('projected_tt_sdgmres')\ncapture('tt_sdgmres')\n"
    compile(source,'nt-window1','exec')
    doc['cells'] += [dict(cell_type='markdown',metadata=dict(id='nt-window-header'),source=title.splitlines(True)),
                     dict(cell_type='code',metadata=dict(id='nt-window1'),source=source.splitlines(True),
                          execution_count=None,outputs=[])]
    payload=json.dumps(doc,ensure_ascii=False,indent=1).encode('utf8')
    assert json.loads(payload)['cells'][:-2]==json.loads(original)['cells']
    assert NB.read_bytes()==original
    temp=NB.with_suffix('.ipynb.tmp')
    temp.write_bytes(payload)
    temp.replace(NB)
    print('Window cell appended',len(payload),hashlib.sha256(payload).hexdigest())


def build():
    files=inputs()
    for name,source in files.items():
        if name.endswith('.py'):
            compile(source,name,'exec')
    install="""from pathlib import Path
import subprocess, hashlib, sys, json
work=Path('/content/tt_neumann_12pow5')
work.mkdir(exist_ok=True)
files = """+repr(files)+"""
for filename,source in files.items():
    (work/filename).write_text(source,encoding='utf-8')
print('Installed',list(files))
"""+LAUNCH
    cells=[]
    def add(name,s,code=True):
        c=dict(cell_type='code' if code else 'markdown',source=s.splitlines(True),
               metadata={'id':'nt-'+name})
        if code:
            compile(s,name,'exec')
            c.update(execution_count=None,outputs=[])
        cells.append(c)
    add('intro',INTRO,False)
    add('hardware',CHECK)
    add('install',install)
    for method in ('dgmres','tt_sdgmres','tt_dgmres'):
        add(method,f"capture('{method}')\n")
    nb=dict(cells=cells,nbformat=4,nbformat_minor=0,metadata=dict(
        accelerator='GPU',colab=dict(gpuType='L4',provenance=[]),
        kernelspec=dict(name='python3',display_name='Python 3')))
    if NB.exists() and any(c.get('outputs') for c in json.loads(NB.read_text(encoding='utf-8'))['cells']):
        raise RuntimeError('Preserving recorded notebook output')
    NB.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
    print(NB,NB.stat().st_size)


if __name__=='__main__':
    import sys
    if '--append-window' in sys.argv:
        append_window()
    elif '--append-projection' in sys.argv:
        append_projection()
    elif '--check-projection' in sys.argv:
        check_projection()
    else:
        build()
