"""Build the current standalone L4 notebook from reviewed local sources."""
import hashlib
import json
from pathlib import Path
from run_experiment import SOURCE_NAMES, plan

HERE=Path(__file__).resolve().parent
def md(id,text):
    return dict(cell_type='markdown',metadata={'id':id},source=text.splitlines(True))
def code(id,text):
    return dict(cell_type='code',metadata={'id':id},source=text.splitlines(True),outputs=[],execution_count=None)

sources={name:(HERE/name).read_text(encoding='utf-8') for name in SOURCE_NAMES}
hashes={name:hashlib.sha256(text.encode()).hexdigest() for name,text in sources.items()}
install="""from pathlib import Path
import hashlib,json,sys,subprocess
WORK=Path('/content/ablation_gap')
WORK.mkdir(exist_ok=True)
SOURCES="""+repr(sources)+"\nHASHES="+repr(hashes)+"""
for name,text in SOURCES.items():
    assert hashlib.sha256(text.encode()).hexdigest()==HASHES[name]
    (WORK/name).write_text(text,encoding='utf-8')
sys.path.insert(0,str(WORK))
print('Verified experiment sources:',len(SOURCES))
"""
hardware="""import torch,json
assert torch.cuda.is_available(),'请选择 L4 GPU；当前没有 CUDA。'
GPU=torch.cuda.get_device_name(0)
assert 'L4' in GPU.split(),f'本批指定 L4，实际为 {GPU}，未启动正式实验。'
torch.set_default_dtype(torch.float64)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
print(json.dumps(dict(actual_gpu=GPU,memory_GiB=torch.cuda.get_device_properties(0).total_memory/2**30,
                     torch=str(torch.__version__),cuda=torch.version.cuda)))
"""
gpu_check="""from problems import make_problem
from solver import solve
from gap_diagnostics import GapDiagnostics
import tt_ops as tt
torch.set_num_threads(2)
checks=[]
for method in ('tt_dgmres','tt_sdgmres_full','tt_sdgmres'):
    p=make_problem(dict(family='neumann',n=4,order=3,index=1),device='cuda')
    r=solve(method,p,dict(m=12,max_cycles=8,tol=1e-7,sketch_rows=64,sketch_rank=8,seed=0))
    assert r['converged'],(method,r['status'])
    full=tt.to_dense(r['solution'])
    rhs=tt.to_dense(p['b_tt'])
    A=p['A_operator']
    independent=float(torch.linalg.vector_norm(A@(rhs-A@full))/torch.linalg.vector_norm(A@rhs))
    assert abs(independent-r['true_relative_residual'])<1e-11
    checks.append(dict(method=method,N=64,residual=independent))
for a in (2,3):
    p=make_problem(dict(family='jordan',n=3,order=2,index=a),device='cuda')
    r=solve('tt_sdgmres',p,dict(m=4,max_cycles=1,tol=1e-14,eps_basis=1e-4,eps_solution=1e-4,
        sketch_rows=32,sketch_rank=4,diagnostic_callback=GapDiagnostics(p),seed=0))
    assert all(z['bound_valid'] for z in r['diagnostic_history'])
    checks.append(dict(index=a,N=45,gap_points=len(r['diagnostic_history']),bounds_valid=True))
del p,r,full,rhs,A
import gc
gc.collect()
torch.cuda.empty_cache()
(WORK/'gpu_checks.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(dict(gpu_check='passed',checks=checks)))
"""
run="""command=[sys.executable,str(WORK/'run_experiment.py'),'--run','--device','cuda','--expected-gpu','L4']
with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as process:
    for line in process.stdout:
        print(line,end='',flush=True)
    if process.wait():
        raise RuntimeError('批次停止；请查看逐次保存的原始记录。')
"""
figures="""RESULTS=WORK/'results_L4'
subprocess.run([sys.executable,str(WORK/'plot_results.py'),'--results',str(RESULTS)],check=True)
from IPython.display import display,Image,Markdown
for p in sorted(RESULTS.glob('*.png')):
    display(Image(filename=str(p)))
for p in sorted(RESULTS.glob('*.md')):
    display(Markdown(p.read_text(encoding='utf-8')))
"""
archive="""import zipfile,io,base64,hashlib,json
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(WORK.rglob('*')):
        if p.is_file() and p.suffix in ('.py','.md','.json','.csv') and '__pycache__' not in p.parts:
            z.write(p,p.relative_to(WORK.parent))
data=buffer.getvalue()
(WORK/'ablation_gap_results.zip').write_bytes(data)
print(json.dumps(dict(archive='ablation_gap_results.zip',bytes=len(data),sha256=hashlib.sha256(data).hexdigest())))
print('ABLATION_GAP_ARCHIVE_BASE64_BEGIN')
print(base64.b64encode(data).decode())
print('ABLATION_GAP_ARCHIVE_BASE64_END')
"""
cells=[md('ag-header',
"# 实验三：加速机制；实验五：截断误差与残差间隙\n\n"
"本批仅使用 NVIDIA L4、float64。独立笔记本，不运行实验一、二。\n\n"
"- 实验三：39 次普通计时 + 9 次独立分项计时。\n"
"- 实验五：3 个指标/算例 × 4 档截断容差 × 2 种方法 = 24 次诊断。\n"
"- 先运行硬件与小规模检查，通过后按顺序运行后续单元。\n"
"- 每组结果逐次保存；所有失败及未收敛记录均保留。\n"),
code('ag-install',install),code('ag-hardware',hardware),
md('ag-protocol',(HERE/'README.md').read_text(encoding='utf-8')),
code('ag-check',gpu_check),
code('ag-plan',"subprocess.run([sys.executable,str(WORK/'run_experiment.py'),'--plan'],check=True)\n"),
code('ag-run',run),code('ag-figures',figures),code('ag-archive',archive)]
notebook=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={
    'colab':{'name':'Experiments_3_5_L4.ipynb','provenance':[]},
    'kernelspec':{'display_name':'Python 3','name':'python3'},'language_info':{'name':'python'},
    'accelerator':'GPU','gpuClass':'premium','colab_runtime':{'accelerator':'L4'}})
path=HERE/'Experiments_3_5_L4.ipynb'
if path.exists():
    old=json.loads(path.read_text(encoding='utf-8'))
    if any(c.get('outputs') for c in old['cells']):
        raise RuntimeError('Working notebook has results; update cells in place, do not rebuild outputs away.')
path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
(HERE/'experiment_plan.json').write_text(json.dumps(plan(),ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(path=str(path),cells=len(cells),planned_runs=72,sha256=hashlib.sha256(path.read_bytes()).hexdigest()),ensure_ascii=False))
