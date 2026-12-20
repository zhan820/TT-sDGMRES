"""Build the standalone current L4 notebook for experiments 4,6,7."""
from pathlib import Path
import hashlib
import json
from run_experiment import SOURCES,settings

HERE=Path(__file__).resolve().parent
def md(id,text):
    return dict(cell_type='markdown',metadata={'id':id},source=text.splitlines(True))
def code(id,text):
    return dict(cell_type='code',metadata={'id':id},source=text.splitlines(True),outputs=[],execution_count=None)

sources={name:(HERE/name).read_text(encoding='utf-8') for name in SOURCES}
hashes={name:hashlib.sha256(value.encode()).hexdigest() for name,value in sources.items()}
setup="""from pathlib import Path
import hashlib,json,sys,subprocess,io,zipfile,base64
WORK=Path('/content/sketch_parameters_applications')
WORK.mkdir(exist_ok=True)
SOURCES="""+repr(sources)+"\nHASHES="+repr(hashes)+"""
for name,text in SOURCES.items():
    assert hashlib.sha256(text.encode()).hexdigest()==HASHES[name]
    (WORK/name).write_text(text,encoding='utf-8')
sys.path.insert(0,str(WORK))
def execute(command):
    with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
        for line in p.stdout:
            print(line,end='',flush=True)
        if p.wait():
            raise RuntimeError('实验未正常完成，请查看已保存记录和输出。')
def archive_part(number):
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(WORK.rglob('*')):
            if p.is_file() and p.suffix in ('.py','.json','.csv','.md') and '__pycache__' not in p.parts:
                if p.suffix=='.json' and p.parent.name=='records':
                    record=json.loads(p.read_text(encoding='utf-8'))
                    record.pop('model_history',None)
                    z.writestr(str(p.relative_to(WORK.parent)),json.dumps(record,ensure_ascii=False,separators=(',',':')))
                else:
                    z.write(p,p.relative_to(WORK.parent))
    data=buffer.getvalue()
    path=WORK/f'experiment_{number}_results.zip'
    path.write_bytes(data)
    print(json.dumps(dict(experiment=number,archive=path.name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),excluded=['solution_arrays','model_history'])))
    print(f'EXPERIMENT_{number}_ARCHIVE_BASE64_BEGIN')
    print(base64.b64encode(data).decode())
    print(f'EXPERIMENT_{number}_ARCHIVE_BASE64_END')
print('Installed verified source files:',len(SOURCES))
"""
hardware="""import torch,json
assert torch.cuda.is_available(),'本批需要 L4 GPU。'
GPU=torch.cuda.get_device_name(0)
assert 'L4' in GPU.split(),f'要求L4，实际为{GPU}；未启动正式实验。'
torch.set_default_dtype(torch.float64)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
print(json.dumps(dict(actual_gpu=GPU,memory_GiB=torch.cuda.get_device_properties(0).total_memory/2**30,
                     torch=str(torch.__version__),cuda=torch.version.cuda)))
"""
check="""from sketches import small_checks
from experiment4 import fixed_residual_space,measure
from experiment67 import cases67,run_case67
torch.set_num_threads(2)
print(small_checks())
space=fixed_residual_space(3,device='cuda',m=4)
for kind in ('kr','ttstack'):
    result=measure(space,kind,32,8 if kind=='ttstack' else 1,0,'cuda')
    assert result['status']=='completed'
    print(dict(gpu_check=kind,distortion=result['distortion_squared']))
del space
for c in cases67(7,smoke=True)[:3]:
    row=run_case67(c,WORK/'gpu_checks','cuda')
    assert row['converged']
import gc
gc.collect()
torch.cuda.empty_cache()
print('GPU_CHECK_PASSED; these small records are excluded from formal results.')
"""
intro="# 实验四、六、七：草图、参数与复杂算例\n\n"
intro+="本批要求 NVIDIA L4，float64；不启动实验一、二、三、五。\n\n"
intro+="| 实验 | 正式工作量 | 图表 |\n|---|---:|---|\n"
intro+="| 四：KR 与 TTStack | 480 次固定空间测量 | 失真、嵌入通过率、残差估计可靠性 |\n"
intro+="| 六：参数敏感性 | 48 次求解 | 重启—窗口热图，块秩—时间/精度曲线 |\n"
intro+="| 七：复杂算例 | 44 次计时＋12 次逐步轨迹 | 2×2三方法收敛曲线，时间与存储，终值表 |\n\n"
intro+="每部分运行后立即绘图与导出；只有记录真实产生后才画结果图。代码、参数、随机种子与失败记录全部保留。"
cells=[md('spa-header',intro),code('spa-install',setup),code('spa-hardware',hardware),
       md('spa-protocol',(HERE/'README.md').read_text(encoding='utf-8')+'\n\n'+(HERE/'README67.md').read_text(encoding='utf-8')),
       code('spa-check',check)]
for number,title in ((4,'KR 与 TTStack'),(6,'参数敏感性'),(7,'复杂算例')):
    cells.append(md(f'spa-title{number}',f'## 实验{number}：{title}\n\n结果自动保存在 results_L4；已有配置可继续运行。'))
    cells.append(code(f'spa-run{number}',f"execute([sys.executable,str(WORK/'run_experiment.py'),'--run','--device','cuda','--experiment','{number}'])\n"))
    cells.append(code(f'spa-plot{number}',f"""execute([sys.executable,str(WORK/'plot_results.py'),'--results',str(WORK/'results_L4'),'--experiment','{number}'])
from IPython.display import display,Image,Markdown
for p in sorted((WORK/'results_L4').glob('*.png')):
    if p.name.startswith('experiment{number}_'):
        display(Image(filename=str(p)))
for p in sorted((WORK/'results_L4').glob('*.md')):
    display(Markdown(p.read_text(encoding='utf-8')))
"""))
    cells.append(code(f'spa-archive{number}',f'archive_part({number})\n'))
nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={
    'colab':{'name':'Experiments_4_6_7_L4.ipynb','provenance':[]},
    'kernelspec':{'display_name':'Python 3','name':'python3'},
    'language_info':{'name':'python'},'accelerator':'GPU','gpuClass':'premium'})
path=HERE/'Experiments_4_6_7_L4.ipynb'
if path.exists() and any(c.get('outputs') for c in json.loads(path.read_text(encoding='utf-8'))['cells']):
    raise RuntimeError('Existing notebook contains outputs; update its cells in place.')
path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
(HERE/'experiment_plan.json').write_text(json.dumps(settings(),ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(path=str(path),cells=len(cells),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),ensure_ascii=False))
