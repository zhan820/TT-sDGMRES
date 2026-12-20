# -*- coding: utf-8 -*-
"""Build the self-contained Colab notebook from reviewed local source files."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cell(kind, source):
    item = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


def build():
    names = ["tt_ops.py", "solvers.py", "problems.py", "run_experiment.py", "plot_results.py", "README.md"]
    sources = {name: (HERE / name).read_text(encoding="utf-8") for name in names}
    hashes = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in sources.items()}
    install = "from pathlib import Path\nimport hashlib, json, sys\nWORK = Path('/content/drazin_correctness')\nWORK.mkdir(exist_ok=True)\n"
    install += "SOURCES = " + repr(sources) + "\nEXPECTED_HASHES = " + repr(hashes) + "\n"
    install += "for name, source in SOURCES.items():\n    target = WORK / name\n    target.write_text(source, encoding='utf-8')\n    assert hashlib.sha256(target.read_bytes()).hexdigest() == EXPECTED_HASHES[name]\nif str(WORK) not in sys.path:\n    sys.path.insert(0, str(WORK))\nprint('Installed verified sources:', ', '.join(SOURCES))\n"
    cells = [
        cell("markdown", "# 实验 1：更大规模 Drazin 解正确性（N=1024，NVIDIA T4）\n\n比较普通重启 DGMRES、基础 TT-DGMRES 与固定草图 TT-sDGMRES，三种方法分别保留结果。\n\n- 正式批次：N=4^5=1024；a=1,2,3,4；广义零空间分量幅度0、0.1、1、10。\n- 普通和基础TT每配置1次；TT-s使用3个种子，共80次求解。\n- profile=larger；float64；真实变换残差阈值1e-8；基与重构截断容差均为1e-12；s=64、R=8。\n- 算法、停止条件和解误差核查阈值与前批保持一致。本批仍检验正确性，不作为大规模速度或存储优势证据。\n- 请先选择T4运行时，再依次执行。无需挂载Google Drive。文件名沿用历史名称，结果另存results_t4_n1024。\n"),
        cell("code", "import torch, platform, sys\nassert torch.cuda.is_available(), '请选择 T4 GPU 运行时；当前没有 CUDA。'\nGPU_NAME = torch.cuda.get_device_name(0)\nassert 'T4' in GPU_NAME.upper().split(), f'要求 T4，实际为 {GPU_NAME}；已停止，不自动换卡。'\nprint({'gpu': GPU_NAME, 'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': sys.version, 'memory_GiB': torch.cuda.get_device_properties(0).total_memory / 2**30})\ntorch.set_default_dtype(torch.float64)\ntorch.backends.cuda.matmul.allow_tf32 = False\n"),
        cell("markdown", "## 安装本笔记本内嵌源码\n下列单元只把内嵌源码写入当前临时运行时，并核对SHA-256。\n"),
        cell("code", install),
        cell("markdown", "## 小规模 GPU 校验\n先执行一个N=64、a=1、广义零空间分量幅度1的三方法检查。与本批关联的校验结果独立保存在results_gpu_smoke_n1024。\n"),
        cell("code", "from run_experiment import run\nsmoke_rows = run(output=WORK/'results_gpu_smoke_n1024', device='cuda', smoke=True, profile='larger')\nimport pandas as pd\ndisplay(pd.DataFrame(smoke_rows)[['method','status','true_relative_residual','relative_solution_error','residual_success','solution_success']])\nassert all(r['status'] == 'completed' and r.get('residual_success', False) and r.get('solution_success', False) for r in smoke_rows), 'GPU校验未同时满足真实残差与解误差要求，请先检查输出。'\n"),
        cell("markdown", "## 正式运行：80次求解\n每次求解后立即保存JSONL、CSV和实际解。重新执行本单元会跳过已记录配置；失败和未达到容差的结果也保留。manifest显式记录profile=larger。旧批results_t4与其原始ZIP不参与本次运行。\n"),
        cell("code", "formal_rows = run(output=WORK/'results_t4_n1024', device='cuda', smoke=False, sketched_seeds=(0,1,2), profile='larger')\nresults = pd.DataFrame(formal_rows)\ndisplay(results.groupby(['method','index']).agg(runs=('status','size'), residual_successes=('residual_success','sum'), solution_successes=('solution_success','sum'), worst_solution_error=('relative_solution_error','max')))\n"),
        cell("markdown", "## 图表和结果包\n图中普通DGMRES、TT-DGMRES、TT-sDGMRES分别占一列。每批源码保存在本批结果目录下的source子目录，避免与其他批次冲突。\n"),
        cell("code", "from IPython.display import Image, display\ndisplay(Image(filename=str(WORK/'results_t4_n1024'/'correctness_overview.png')))\nfrom run_experiment import archive_results\narchive = archive_results(WORK/'results_t4_n1024')\nprint(archive)\n"),
        cell("markdown", "## 保存结果\n下面的下载链接包含ZIP的base64数据，并输出SHA-256及字节数。保存笔记本输出后，仍可从HTML链接恢复结果包；也可使用Colab常规下载入口。\n"),
        cell("code", "import base64, hashlib, json\nfrom IPython.display import HTML, display\narchive_bytes = archive.read_bytes()\narchive_base64 = base64.b64encode(archive_bytes).decode('ascii')\narchive_sha256 = hashlib.sha256(archive_bytes).hexdigest()\nprint(json.dumps({'archive': archive.name, 'bytes': len(archive_bytes), 'sha256': archive_sha256}))\ndisplay(HTML('<a download=\"' + archive.name + '\" href=\"data:application/zip;base64,' + archive_base64 + '\">下载完整结果ZIP（内嵌数据）</a>'))\n"),
        cell("code", "from google.colab import files\nfiles.download(str(archive))\n"),
    ]
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "accelerator": "GPU", "gpuClass": "standard", "colab": {"name": "Drazin_correctness_L4.ipynb"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}, "cells": cells}
    path = HERE / "Drazin_correctness_L4.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    for item in cells:
        if item["cell_type"] == "code":
            compile("".join(item["source"]), str(path), "exec")
    print(json.dumps({"notebook": str(path), "bytes": path.stat().st_size, "sources": hashes}, ensure_ascii=False))
    return path


if __name__ == "__main__":
    build()
