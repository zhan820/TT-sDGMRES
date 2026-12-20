"""Append experiment 2 to the existing Colab notebook, preserving earlier cells."""
import base64
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
NOTEBOOK=HERE.parent/'drazin_correctness'/'Drazin_correctness_L4.ipynb'


def build():
    notebook=json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    if any(c.get('metadata',{}).get('storage_scaling_prepared') for c in notebook['cells']):
        raise RuntimeError('Experiment 2 already exists; edit its cells in place without clearing results.')
    names=('problem.py','solver.py','run_experiment.py','plot_results.py','README.md')
    sources={name:(HERE/name).read_text(encoding='utf-8') for name in names}
    sources['tt_ops.py']=(HERE.parent/'drazin_correctness'/'tt_ops.py').read_text(encoding='utf-8')
    installation="from pathlib import Path\nimport sys, json, subprocess\n"
    installation+="SCALING_WORK=Path('/content/storage_scaling')\nSCALING_WORK.mkdir(exist_ok=True)\n"
    installation+='SCALING_SOURCES='+repr(sources)+'\n'
    installation+="for name, source in SCALING_SOURCES.items():\n    (SCALING_WORK/name).write_text(source, encoding='utf-8')\n"
    installation+="print('Experiment 2 installed; existing experiment 1 results are unchanged.')\n"
    hardware="""import torch, re, json
assert torch.cuda.is_available(), 'Select an A100 GPU runtime; use L4/T4 only if unavailable.'
SCALING_GPU_NAME=torch.cuda.get_device_name(0)
SCALING_GPU=next((g for g in ('A100','L4','T4') if re.search(r'(?<![A-Z0-9])'+g+r'(?![A-Z0-9])',SCALING_GPU_NAME.upper())),None)
assert SCALING_GPU is not None, SCALING_GPU_NAME
print(json.dumps({'actual_gpu':SCALING_GPU_NAME,'memory_GiB':torch.cuda.get_device_properties(0).total_memory/2**30,'torch':str(torch.__version__),'cuda':torch.version.cuda}))
"""
    run="""command=[sys.executable,str(SCALING_WORK/'run_experiment.py'),'--run','--device','cuda','--expected-gpu',SCALING_GPU]
with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as process:
    for line in process.stdout:
        print(line,end='',flush=True)
    if process.wait():
        raise RuntimeError('Experiment 2 stopped; inspect the saved records and log.')
"""
    figures="""SCALING_RESULTS=SCALING_WORK/('results_'+SCALING_GPU)
subprocess.run([sys.executable,str(SCALING_WORK/'plot_results.py'),'--results',str(SCALING_RESULTS)],check=True)
from IPython.display import display, Image, Markdown
for p in sorted(SCALING_RESULTS.glob('*.png')):
    display(Image(filename=str(p)))
for p in sorted(SCALING_RESULTS.glob('*.md')):
    display(Markdown(p.read_text(encoding='utf-8')))
"""
    compact="""# Compact experiment 2 data: no large solution vectors or figure bytes.
import io, zipfile, base64, hashlib
SCALING_RESULTS=SCALING_WORK/('results_'+SCALING_GPU)
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
    for p in sorted(SCALING_RESULTS.rglob('*')):
        if p.is_file() and p.suffix in ('.json','.jsonl','.csv','.md','.py') and 'solutions' not in p.parts:
            if p.parent.name=='histories':
                history=json.loads(p.read_text(encoding='utf-8'))
                history.pop('model_history',None)
                archive.writestr(str(p.relative_to(SCALING_WORK)),json.dumps(history))
            else:
                archive.write(p,arcname=str(p.relative_to(SCALING_WORK)))
raw=buffer.getvalue()
(SCALING_WORK/'storage_scaling_results.zip').write_bytes(raw)
print(json.dumps({'archive':'storage_scaling_results.zip','bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}))
print('SCALING_ARCHIVE_BASE64_BEGIN')
print(base64.b64encode(raw).decode('ascii'))
print('SCALING_ARCHIVE_BASE64_END')
"""
    entries=[('markdown','header','# 实验二：TT 存储优势与规模扩展\n\n'
        'Neumann–Poisson：每维12点，阶数d=3至8；三种方法共30次计划求解。真实相对变换残差阈值10⁻⁸。'
        '普通DGMRES采用矩阵自由完整向量；两种TT方法从构造到残差核查均使用TT核。'
        '预设显存预算不足的完整向量配置单独标为跳过，不报告虚构耗时。\n\n'
        '硬件顺序：A100→L4→T4。依次运行本节单元格，不要全部运行旧实验。'
        '结果图在本笔记本直接显示；精简原始数据另外嵌入末尾输出。\n'),
        ('code','install',installation),('code','hardware',hardware),
        ('code','plan',"subprocess.run([sys.executable,str(SCALING_WORK/'run_experiment.py'),'--plan'],check=True)\n"),
        ('code','run',run),('code','figures',figures),('code','archive',compact)]
    for kind,name,source in entries:
        cell=dict(cell_type=kind,metadata=dict(id='scaling-'+name,storage_scaling_prepared=True),source=source.splitlines(keepends=True))
        if kind=='code':
            compile(source,name,'exec')
            cell.update(execution_count=None,outputs=[])
        notebook['cells'].append(cell)
    NOTEBOOK.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
    print(json.dumps({'notebook':str(NOTEBOOK),'added_cells':len(entries),'formal_started':False},ensure_ascii=False))


if __name__=='__main__':
    build()
