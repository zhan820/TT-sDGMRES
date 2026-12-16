"""Build the self-contained BTTS validation notebook. Default GPU is A100."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "output" / "experiments" / HERE.parent.name
ARCHIVE = RESULTS / "neumann_sketches_12pow7" / "neumann_sketches.zip"
NOTEBOOK = RESULTS / HERE.name / "BTTS_validation.ipynb"
LOCAL = ("diagnostics.py", "embedding.py", "run.py", "report.py", "theory.py")


def source_bundle():
    """Package only Python sources, with run.py at the extraction root."""
    sources = {name: (HERE / name).read_bytes() for name in LOCAL}
    with ZipFile(ARCHIVE) as archive:
        for info in archive.infolist():
            if not info.filename.startswith("sources/") or not info.filename.endswith(".py"):
                continue
            name = info.filename.removeprefix("sources/")
            path = PurePosixPath(name)
            if (path.is_absolute() or ".." in path.parts or "\\" in name
                    or path.as_posix() != name or name in sources):
                raise ValueError(f"Invalid or duplicate source path {name!r}")
            sources[name] = archive.read(info)
    required = {"suite_models.py", "chain_rounders.py", f"experiments/{HERE.parent.name}/engine.py"}
    if missing := required.difference(sources):
        raise FileNotFoundError(f"Archive missing {sorted(missing)}")
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, data in sorted(sources.items()):
            compile(data, name, "exec")
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=9)
    payload = stream.getvalue()
    encoded = base64.b64encode(payload).decode("ascii")
    lines = "\n".join(repr(encoded[i:i + 120]) for i in range(0, len(encoded), 120))
    return lines, hashlib.sha256(payload).hexdigest()


CHECK = '''# 1. 核对 GPU
def check_gpu(expected):
    import re
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f"没有可用的 CUDA 设备。此笔记本需要 {expected}。")
    device = torch.cuda.get_device_properties(0)
    print(f"CUDA 0  {device.name}  {device.total_memory / 2**30:.1f} GiB", flush=True)
    if not re.search(rf"(?<![A-Za-z0-9]){expected}(?![A-Za-z0-9])", device.name):
        raise RuntimeError(f"已停止。要求 {expected}，实际分配为 {device.name}。")

check_gpu("__GPU__")
'''


RUN = '''# @title 2. 解包源文件并运行实验
if "check_gpu" not in globals():
    raise RuntimeError("请先运行第 1 个代码单元。")
check_gpu("__GPU__")

import base64, hashlib, io, os, subprocess, sys, tempfile, zipfile
from pathlib import Path

_source = base64.b64decode((
__PAYLOAD__
), validate=True)
_digest = hashlib.sha256(_source).hexdigest()
if _digest != "__DIGEST__":
    raise RuntimeError("源文件校验失败，实验未启动。")
print("源文件 SHA-256", _digest, flush=True)
BTTS_ROOT = Path(tempfile.mkdtemp(prefix="btts_", dir="/content"))
BTTS_COMPLETE = False
with zipfile.ZipFile(io.BytesIO(_source)) as _archive:
    _archive.extractall(BTTS_ROOT)
print("结果目录", BTTS_ROOT / "measured", flush=True)
_command = [sys.executable, "-u", "-B", "run.py", "--run", "--device", "cuda",
            "--gpu", "__GPU__", "--out", "measured"]
print(" ".join(_command), flush=True)
_env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
with subprocess.Popen(_command, cwd=BTTS_ROOT, env=_env, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                      errors="replace") as _proc:
    try:
        for _line in _proc.stdout:
            print(_line, end="", flush=True)
        _status = _proc.wait()
    except BaseException:
        if _proc.poll() is None:
            _proc.terminate()
        raise
if _status:
    raise RuntimeError(f"实验进程退出码为 {_status}。可运行第 3 个单元取回已有文件。")
BTTS_COMPLETE = True
print("实验完成。请运行第 3 个单元下载结果。")
'''


EXPORT = '''# 3. 打包并下载结果
import base64, hashlib, json, zipfile, zlib
from google.colab import files

if "BTTS_ROOT" not in globals():
    raise RuntimeError("此会话尚未启动实验。")
_folder = BTTS_ROOT / "measured"
_paths = sorted(p for p in _folder.rglob("*") if p.is_file())
if not _paths:
    raise RuntimeError("结果目录为空，请查看第 2 个单元的日志。")
if not BTTS_COMPLETE:
    print("实验未完成。下载包只含已生成的文件。")
BTTS_ZIP = BTTS_ROOT / ("BTTS_measured.zip" if BTTS_COMPLETE else "BTTS_partial.zip")
_json_files = {}
with zipfile.ZipFile(BTTS_ZIP, "w") as _zip:
    for _path in _paths:
        _name = _path.relative_to(BTTS_ROOT).as_posix()
        _data = _path.read_bytes()
        _zip.writestr(zipfile.ZipInfo(_name), _data,
                      compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        if _path.suffix.lower() == ".json":
            _json_files[_name] = _data.decode("utf-8")

print(BTTS_ZIP, f"共 {len(_paths)} 个文件，含 {len(_json_files)} 个 JSON 文件")
_parts = {}
def _encode(kind, data):
    text = base64.b64encode(data).decode("ascii")
    _parts[kind] = [text[i:i+2400] for i in range(0, len(text), 2400)]
    print(kind, len(data), "字节，SHA-256", hashlib.sha256(data).hexdigest())
    print(f"{len(_parts[kind])} 段。需要时在新单元调用 btts_part('{kind}', 1)，段号从 1 开始。")

def btts_part(kind, number):
    """仅打印指定段。按段号拼接后做 Base64 解码，校验上方的 SHA-256。"""
    if kind not in _parts or not 1 <= number <= len(_parts[kind]):
        raise ValueError({key: len(parts) for key, parts in _parts.items()})
    print(_parts[kind][number - 1])

if _json_files:
    # The JSON-only fallback preserves each original file as UTF-8 text.
    _raw = json.dumps(_json_files, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    print("json 备选用 zlib 压缩，解压后是文件路径到 JSON 原文的映射。")
    _encode("json", zlib.compress(_raw, 9))
_encode("zip", BTTS_ZIP.read_bytes())
files.download(str(BTTS_ZIP))
'''


def build(gpu):
    payload, digest = source_bundle()
    intro = (
        "# BTTS 子空间嵌入与残差界验证\n\n"
        f"在 Colab 选择 **{gpu}** 后依次运行三个代码单元。卡型不符时实验会停止。"
        "第二个单元实时显示进度，每次运行使用独立目录。"
        "请在断开会话前下载结果。若下载受阻，可按最后一个单元的提示分段取回。\n"
    )
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": gpu, "provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
        "cells": [
            {"id": "intro", "cell_type": "markdown", "metadata": {"id": "intro"},
             "source": intro.splitlines(True)}
        ],
    }
    run = RUN.replace("__PAYLOAD__", payload).replace("__DIGEST__", digest)
    for name, template in (("check", CHECK), ("run", run), ("download", EXPORT)):
        code = template.replace("__GPU__", gpu)
        compile(code, f"cell-{name}", "exec")
        meta = {"id": name}
        if name == "run":
            meta["cellView"] = "form"
        notebook["cells"].append({
            "id": name, "cell_type": "code", "metadata": meta,
            "source": code.splitlines(True), "outputs": [], "execution_count": None,
        })
    if NOTEBOOK.exists() and any(cell.get("outputs") for cell in json.loads(NOTEBOOK.read_bytes())["cells"]):
        raise FileExistsError(f"Notebook contains saved results: {NOTEBOOK}")
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(NOTEBOOK)
    print("GPU", gpu, "source SHA-256", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=("A100", "L4", "T4"), default="A100")
    build(parser.parse_args().gpu)
