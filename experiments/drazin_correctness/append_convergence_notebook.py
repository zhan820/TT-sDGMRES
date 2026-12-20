"""Append the authorized T4 diagnostic to the existing executed notebook."""
import base64
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build():
    path = HERE / 'Drazin_correctness_L4.ipynb'
    nb = json.loads(path.read_text(encoding='utf-8'))
    archive = (HERE / 'results_t4_n1024.zip').read_bytes()
    assert hashlib.sha256(archive).hexdigest() == '4c8444556fb737dd2a7d8c09cab89da3cf7a06466c855b732f9d79140fdd1b89'
    sources = {name: (HERE / name).read_text(encoding='utf-8')
               for name in ('record_convergence.py', 'plot_results.py')}
    install = '''from pathlib import Path
import base64, hashlib, io, json, sys, zipfile
WORK = Path('/content/drazin_correctness')
WORK.mkdir(exist_ok=True)
'''
    install += 'REFERENCE_ARCHIVE = ' + repr(base64.b64encode(archive).decode('ascii')) + '\n'
    install += '''reference_bytes = base64.b64decode(REFERENCE_ARCHIVE, validate=True)
assert hashlib.sha256(reference_bytes).hexdigest() == '4c8444556fb737dd2a7d8c09cab89da3cf7a06466c855b732f9d79140fdd1b89'
with zipfile.ZipFile(io.BytesIO(reference_bytes)) as z:
    for entry in z.infolist():
        assert (WORK / entry.filename).resolve().is_relative_to(WORK / 'results_t4_n1024')
    z.extractall(WORK)
'''
    install += 'DIAGNOSTIC_SOURCES = ' + repr(sources) + '\n'
    install += '''for name, source in DIAGNOSTIC_SOURCES.items():
    (WORK / name).write_text(source, encoding='utf-8')
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
print('Original T4 records restored; diagnostic code installed. No solve has run.')
'''
    code = [
        ('markdown', 'header', '# T4：补录逐步真实变换残差\n\n固定 N=1024、广义零空间分量幅度1、草图种子0，比较三种方法及 a=1,2,3,4，共12组。这里只执行下面新增的单元，**不要全部运行**。原80次T4实验记录保持不变；诊断数据不用于性能计时。实际分配非T4时停止。'),
        ('code', 'environment', "import torch\nassert torch.cuda.is_available(), 'T4 CUDA runtime required.'\nDIAGNOSTIC_GPU = torch.cuda.get_device_name(0)\nassert 'T4' in DIAGNOSTIC_GPU.upper().split(), f'T4 required, actual GPU: {DIAGNOSTIC_GPU}'\nprint({'actual_gpu': DIAGNOSTIC_GPU, 'torch': torch.__version__, 'cuda': torch.version.cuda})\n"),
        ('code', 'install', install),
        ('code', 'run', "from record_convergence import run\ntrace_data = run(WORK/'results_t4_n1024')\nassert trace_data['complete']\n"),
        ('code', 'figure', "from plot_results import draw\nfigure_metadata = draw(WORK/'results_t4_n1024', metric='true', trace_file=WORK/'results_t4_n1024'/'convergence_traces.json')\nfrom IPython.display import Image, display\ndisplay(Image(filename=str(WORK/'results_t4_n1024'/'correctness_overview.png')))\n"),
        ('code', 'archive', '''import base64, hashlib, io, json, zipfile
from IPython.display import HTML, display
diagnostic_archive = WORK / 'convergence_trace_t4.zip'
with zipfile.ZipFile(diagnostic_archive, 'w', zipfile.ZIP_DEFLATED) as z:
    z.write(WORK/'results_t4_n1024'/'convergence_traces.json', 'results_t4_n1024/convergence_traces.json')
    for name in ('record_convergence.py', 'plot_results.py'):
        z.write(WORK/name, 'results_t4_n1024/convergence_source/'+name)
diagnostic_bytes = diagnostic_archive.read_bytes()
print(json.dumps({'archive': diagnostic_archive.name, 'bytes': len(diagnostic_bytes), 'sha256': hashlib.sha256(diagnostic_bytes).hexdigest()}))
display(HTML('<a download="convergence_trace_t4.zip" href="data:application/zip;base64,' + base64.b64encode(diagnostic_bytes).decode('ascii') + '">下载T4逐步真实残差记录</a>'))
'''),
    ]
    nb['cells'] = [c for c in nb['cells'] if not c.get('metadata', {}).get('convergence_diagnostic')]
    for kind, name, source in code:
        cell = {'cell_type': kind, 'metadata': {'id': 'diag-t4-'+name, 'convergence_diagnostic': True},
                'source': source.splitlines(keepends=True)}
        if kind == 'code':
            compile(source, name, 'exec')
            cell.update(execution_count=None, outputs=[])
        nb['cells'].append(cell)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({'path': str(path), 'bytes': path.stat().st_size,
                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'added_cells': len(code)}))


if __name__ == '__main__':
    build()
