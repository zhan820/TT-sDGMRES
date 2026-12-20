"""Add the prepared coupled case to the current notebook without executing it."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def build():
    path=HERE/'Drazin_correctness_L4.ipynb'
    notebook=json.loads(path.read_text(encoding='utf-8'))
    notebook['cells']=[c for c in notebook['cells'] if not c.get('metadata',{}).get('coupled_prepared')]
    names=('coupled_problem.py','solvers.py','tt_ops.py','run_coupled_experiment.py')
    sources={name:(HERE/name).read_text(encoding='utf-8') for name in names}
    install='from pathlib import Path\nimport sys, json\n'
    install+="COUPLED_WORK=Path('/content/drazin_coupled')\nCOUPLED_WORK.mkdir(exist_ok=True)\n"
    install+='COUPLED_SOURCES='+repr(sources)+'\n'
    install+="for name, source in COUPLED_SOURCES.items():\n    (COUPLED_WORK/name).write_text(source, encoding='utf-8')\n"
    install+="print('New case code installed. No experiment has run.')\n"
    env="""# User authorized A100 first, then L4, then T4.
import torch, re, json
assert torch.cuda.is_available(), 'CUDA is required for this formal experiment.'
DEVICE = 'cuda'
GPU_NAME = torch.cuda.get_device_name(0)
EXPECTED_GPU = next((model for model in ('A100','L4','T4') if re.search(r'(?<![A-Z0-9])'+model+r'(?![A-Z0-9])', GPU_NAME.upper())), None)
assert EXPECTED_GPU is not None, GPU_NAME
print(json.dumps({'actual_gpu':GPU_NAME, 'memory_GiB':torch.cuda.get_device_properties(0).total_memory/2**30, 'torch':torch.__version__, 'cuda':torch.version.cuda}))
"""
    launch="""import subprocess
assert DEVICE in ('cpu', 'cuda'), 'Choose the hardware before executing the experiment.'
if DEVICE == 'cuda':
    assert EXPECTED_GPU in ('A100', 'L4', 'T4'), 'Choose the GPU model explicitly.'
command=[sys.executable, str(COUPLED_WORK/'run_coupled_experiment.py'), '--run', '--device', DEVICE]
if DEVICE == 'cuda':
    command += ['--expected-gpu', EXPECTED_GPU]
with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
    for line in process.stdout:
        print(line, end='', flush=True)
    if process.wait():
        raise RuntimeError('Timing process failed; inspect the printed log and saved results.')
"""
    trace="""# Run after the timing pass; these measurements are diagnostic only.
assert DEVICE in ('cpu', 'cuda'), 'Choose the hardware first.'
command=[sys.executable, str(COUPLED_WORK/'run_coupled_experiment.py'), '--run', '--trace', '--device', DEVICE]
if DEVICE == 'cuda':
    assert EXPECTED_GPU in ('A100', 'L4', 'T4')
    command += ['--expected-gpu', EXPECTED_GPU]
with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
    for line in process.stdout:
        print(line, end='', flush=True)
    if process.wait():
        raise RuntimeError('Diagnostic process failed; inspect the printed log and saved results.')
"""
    cells=[('markdown','header',
        '# 新算例：耦合对流–扩散–反应问题\n\n'
        '四组配置：N=20,480/163,840 × 对流强度2/8；指标a=2。三种方法使用相同算子和真实残差停止条件。'
        '普通DGMRES采用完整向量与无矩阵乘法，TT方法采用MPO；不形成N×N矩阵。\n\n'
        '正式计时20次（TT-sDGMRES保留三个种子），逐步真实残差另补录12次。先选择硬件，再执行本节；不要“全部运行”。'
        '用户已授权正式运行：先申请A100，不可用时依次尝试L4、T4。运行前核对实际GPU。现有N=1024结果保留。\n'),
        ('code','install',install),('code','hardware',env),
        ('code','plan',"import subprocess\nsubprocess.run([sys.executable, str(COUPLED_WORK/'run_coupled_experiment.py'), '--plan'], check=True)\n"),
        ('code','timing',launch),('code','trace',trace)]
    for kind,name,source in cells:
        cell={'cell_type':kind,'metadata':{'id':'coupled-'+name,'coupled_prepared':True},'source':source.splitlines(keepends=True)}
        if kind=='code':
            compile(source,name,'exec')
            cell.update(execution_count=None,outputs=[])
        notebook['cells'].append(cell)
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
    print(json.dumps({'notebook':str(path),'prepared_cells':len(cells),'formal_run_started':False},ensure_ascii=False))


if __name__=='__main__':
    build()
