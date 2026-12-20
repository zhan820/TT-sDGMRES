# -*- coding: utf-8 -*-
"""Build the standalone, source-pinned overflow queue comparison notebook.

This builder reads a completed run's immutable source snapshot, embeds all
Python sources and the figure alignment helper, and optionally embeds a
completed numerical result. It never imports Torch or starts a solver.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import median
import textwrap
import uuid
import zipfile


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "TT_sDGMRES_溢出排队四草图实验.ipynb"
DEFAULT_SNAPSHOT = ROOT / "output/experiments/overflow_queue_sketch_20261028/pilot_n12d6_seed0_rank1rhs_01"
DEFAULT_DISTORTION_RESULTS = ROOT / "output/experiments/overflow_queue_distortion_20261028/queue_n12d6_k16_s400_r8_seeds20_stream_01"
AUDITOR = Path(__file__).resolve().parents[2] / "audit_panel_alignment.py"
AUDITOR_ARCNAME = "experiments/overflow_queue_sketch_20261028/audit_panel_alignment.py"
PLOT_ARCNAME = "experiments/overflow_queue_sketch_20261028/plot_results.py"
FINAL_PLOT = ROOT / PLOT_ARCNAME
FINAL_PLOT_SHA256 = "9e116b15e07885abe42a5893049087ac6c7aff74f9a4575c0d46979a7750c467"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def cell(kind: str, source: str, *, hidden: bool = False, outputs=None) -> dict:
    result = {
        "cell_type": kind,
        "id": uuid.uuid4().hex[:8],
        "metadata": {"jupyter": {"source_hidden": True}} if hidden else {},
        "source": source.splitlines(keepends=True),
    }
    if kind == "code":
        result.update(execution_count=None, outputs=[] if outputs is None else outputs)
    return result


def build_archive(runroot: Path) -> tuple[str, str, dict[str, str]]:
    snapshot = runroot / "source"
    source_hashes = json.loads((runroot / "SOURCE_SHA256.json").read_text(encoding="utf-8"))
    paths = sorted(snapshot.rglob("*.py"))
    if len(paths) != 112 or len(source_hashes) != 112:
        raise ValueError("Expected the frozen 112-file numerical source snapshot")
    if not AUDITOR.is_file():
        raise FileNotFoundError(AUDITOR)
    payload = io.BytesIO()
    manifest = {}
    with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in paths:
            arcname = path.relative_to(snapshot).as_posix()
            frozen_data = path.read_bytes()
            if source_hashes.get(arcname) != digest(frozen_data):
                raise ValueError(f"Frozen source hash mismatch: {arcname}")
            data = FINAL_PLOT.read_bytes() if arcname == PLOT_ARCNAME else frozen_data
            if arcname == PLOT_ARCNAME and digest(data) != FINAL_PLOT_SHA256:
                raise ValueError("Post-run figure source does not match the audited final version")
            manifest[arcname] = digest(data)
            info = zipfile.ZipInfo(arcname, date_time=(2026, 10, 28, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        data = AUDITOR.read_bytes()
        manifest[AUDITOR_ARCNAME] = digest(data)
        info = zipfile.ZipInfo(AUDITOR_ARCNAME, date_time=(2026, 10, 28, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    blob = payload.getvalue()
    return base64.b64encode(blob).decode("ascii"), digest(blob), manifest


def build_intro(archive_sha: str, manifest: dict[str, str], frozen_plot_sha: str) -> str:
    return f"""# 溢出排队模型：四种草图的 TT-sDGMRES 对照

这份 Notebook 独立于现有的 `TT_DGMRES_三方法实验台.ipynb`。下方归档包含本次实验的 **112 个 Python 源文件**和绘图版面检查模块；归档 SHA-256 为 `{archive_sha}`，共 {len(manifest)} 个文件。其中 **111 个实验源文件与数值运行快照逐字节一致**；`plot_results.py` 在运行完成后仅为最终图片的版面和字号检查更新，运行时版本 SHA-256 为 `{frozen_plot_sha}`，归档中的最终绘图版本 SHA-256 为 `{manifest[PLOT_ARCNAME]}`。数值求解代码和已保存数据没有改变。打开或运行所有单元格时，`RUN_OVERFLOW_EXPERIMENT=False` 默认不会启动数值实验。将其改为 `True` 才会从归档释放源码、生成新的运行目录并依次运行四种方法。

## 模型与文献对应

采用 [Kressner 与 Macedo (2014), §4.1](https://www.epfl.ch/labs/mathicse/wp-content/uploads/2018/10/17.2014_DK-FM.pdf) 的开放式串联溢出排队网络，并参照 [Bolten 等 (2018), §5.1](https://epub.oeaw.ac.at/0xc1aa5572%200x0039f66f.pdf) 核对模型：每个队列的独立泊松到达在本站满时按顺序尝试下游队列，所有队列满则顾客离开；各站非空时以单位速率服务离开。默认六站的到达率依次为 $1.2,1.1,1.0,0.9,0.8,0.7$，服务率均为 $1$。每站状态数为 12（容量 11），故总状态数为 $12^6=2,985,984$。原文每站容量 10；这里为比较 12 的六次方把容量改为 11，不把新图称为文献原图复现。

以行生成元 $Q$ 表示连续时间 Markov 链，取 $A=-Q$，用秩 3 的 TT/MPO 核表示算子，不显式组装 $N\\times N$ 矩阵。制造右端项为 $b=Ax_\\star+0.1q$，其中 $x_\\star=Ay/\\|Ay\\|_2$，$q$ 是归一化常数向量。于是 $q\\in\\ker(A)$、$x_\\star\\in\\mathcal R(A)$，指标一时 $A^D b=x_\\star$。参考解不传给求解进程，也不用于停机。

## 比较口径

四组共享同一个 $A,b,x_0$、局部 TT 截断、秩上限与 $\\ell=1$ 不完全正交：

| 方法 | 外层草图 | 行数规则 |
|---|---|---|
| `kr_fixed` | 按行 Khatri–Rao | 固定 400 行 |
| `otts_fixed` | TTStack | 固定 400 行，默认块秩 $R=8$ |
| `kr_adaptive` | 按行 Khatri–Rao | 从 128 行按质量检查逐步扩至最多 400 行 |
| `otts_adaptive` | TTStack | 先在 $R\\in\\{{4,8,16\\}}$ 中做小试探，再调整块数 $P$，最多 400 行 |

主指标是实际变换相对残差 $\\rho_D(x)=\\|A(b-Ax)\\|_2/\\|Ab\\|_2$，默认目标 $10^{{-8}}$。它用未截断 TT 收缩计算，不是草图内的预测残差。输出还记载后向误差的**保守上界**，其分母用有证明的 $L_A\\le\\|A\\|_2$；不得称为精确谱范数后向误差。未达到目标、达到迭代上限、资源限制和运行失败都保留原始状态，只有真正达到目标的方法才可比较达标时间。

参数、源文件哈希和每个种子的原始轨迹由启动脚本写到新运行目录。运行需本机安装 `torch`、`numpy`、`matplotlib` 等 Python 包；压缩归档包含本实验所用的**实现源码**，不是这些第三方包的二进制安装包。
"""


def archive_code(blob64: str, archive_sha: str, manifest: dict[str, str]) -> str:
    lines = "\n".join(textwrap.wrap(blob64, 160))
    return (
        "# 完整源码归档（113 文件）；此单元格在 VS Code/Jupyter 中默认折叠。\n"
        f"SOURCE_ARCHIVE_SHA256 = {archive_sha!r}\n"
        f"SOURCE_FILE_SHA256 = {json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)}\n"
        f'SOURCE_ARCHIVE_B64 = """\\\n{lines}\n"""\n'
    )


MATERIALIZE_CODE = '''import base64
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import tempfile
import zipfile


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def verify_embedded_source():
    blob = base64.b64decode("".join(SOURCE_ARCHIVE_B64.split()), validate=True)
    if _sha256(blob) != SOURCE_ARCHIVE_SHA256:
        raise ValueError("源码归档 SHA-256 不符")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(SOURCE_FILE_SHA256):
            raise ValueError("源码归档文件清单不符或有重名")
        if sum(info.file_size for info in archive.infolist()) > 32 * 1024 * 1024:
            raise ValueError("源码归档超过预期大小")
        for info in archive.infolist():
            name = info.filename
            path = PurePosixPath(name)
            if (path.is_absolute() or len(path.parts) < 2 or
                    any(part in ("", ".", "..") for part in path.parts) or
                    "\\\\" in name or ":" in name or path.suffix != ".py"):
                raise ValueError(f"归档路径不安全: {name!r}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("归档不允许软链接")
            if _sha256(archive.read(info)) != SOURCE_FILE_SHA256[name]:
                raise ValueError(f"源码文件 SHA-256 不符: {name}")
    return blob


def materialize_embedded_source(base_dir):
    blob = verify_embedded_source()
    base_dir = Path(base_dir).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    target = base_dir / SOURCE_ARCHIVE_SHA256[:16]
    if target.exists():
        existing = {p.relative_to(target).as_posix() for p in target.rglob("*.py")}
        if existing != set(SOURCE_FILE_SHA256):
            raise ValueError(f"已存在源码目录，但清单不符: {target}")
        for name, expected in SOURCE_FILE_SHA256.items():
            if _sha256((target / PurePosixPath(name)).read_bytes()) != expected:
                raise ValueError(f"已存在源码目录，但文件哈希不符: {name}")
        return target
    with tempfile.TemporaryDirectory(prefix="source_stage_", dir=base_dir) as stage_name:
        stage = Path(stage_name)
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            for name in SOURCE_FILE_SHA256:
                destination = stage.joinpath(*PurePosixPath(name).parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.read(name))
        stage.rename(target)
    return target


verify_embedded_source()
print(f"源码归档校验通过：{len(SOURCE_FILE_SHA256)} 个 Python 文件；SHA-256 {SOURCE_ARCHIVE_SHA256}")
'''


CONFIG_CODE = '''# 用户参数区：改这里即可。RUN=False 保证“运行全部”不会触发数值求解。
RUN_OVERFLOW_EXPERIMENT = False
OVERFLOW_CONFIG = {
    "n": 12,
    "d": 6,
    "seeds": [0],
    "methods": ["kr_fixed", "otts_fixed", "kr_adaptive", "otts_adaptive"],
    "maxit": 200,
    "rank_cap": 64,
    "target": 1e-8,
    "reference_terms": 1,
    "round_eps": 1e-12,
    "update_round_eps": 1e-12,
    "model_tol": 1e-12,
    "rows": 400,
    "initial_rows": 128,
    "block_rank": 8,
    "rank_candidates": [4, 8, 16],
    "oversampling": 2,
    "quality_check_every": 16,
    "quality_rse_tol": 0.75,
    "quality_patience": 2,
    "stta_seed": 2027,
    "pilot_repeats": 3,
    "max_seconds": 180.0,
    "workspace_mib": 1024.0,
    "memory_reserve_mib": 256.0,
    "sketch_workspace_mib": 64.0,
    "problem_seed": 2026,
    "null_component": 0.1,
    "arrival_start": 1.2,
    "arrival_end": 0.7,
    "service_rate": 1.0,
    "overflow_probability": 1.0,
}

# 默认固定 n=12,d=6，约 299 万个状态。更改维度会改变模型大小；
# rows 应至少为 maxit+1，且能被 block_rank 和每个 rank_candidates 整除。
'''


LAUNCH_CODE = '''from datetime import datetime
import json
import subprocess
import sys


def _launch_overflow(config):
    notebook_root = Path.cwd().resolve()
    source_root = materialize_embedded_source(
        notebook_root / "output/experiments/overflow_queue_sketch_20261028/notebook_sources"
    )
    output_root = (notebook_root / "output/experiments/overflow_queue_sketch_20261028/notebook_runs" /
                   datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    runner = source_root / "experiments/overflow_queue_sketch_20261028/run_comparison.py"
    args = [sys.executable, "-u", str(runner)]
    for name, value in config.items():
        option = "--" + name.replace("_", "-")
        if isinstance(value, (list, tuple)):
            args.extend([option, *map(str, value)])
        else:
            args.extend([option, str(value)])
    args.extend(["--output", str(output_root)])
    env = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["MKL_THREADING_LAYER"] = "SEQUENTIAL"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONHASHSEED"] = "0"
    print("源码:", source_root)
    print("结果:", output_root)
    completed = subprocess.run(args, cwd=source_root, env=env, check=False)
    print("求解进程退出码:", completed.returncode)
    if (output_root / "summary.json").is_file():
        plotter = source_root / "experiments/overflow_queue_sketch_20261028/plot_results.py"
        plotted = subprocess.run([sys.executable, "-u", str(plotter), str(output_root)],
                                 cwd=source_root, env=env, check=False)
        print("绘图进程退出码:", plotted.returncode)
    return output_root


LAST_RUN_ROOT = _launch_overflow(OVERFLOW_CONFIG) if RUN_OVERFLOW_EXPERIMENT else None
if LAST_RUN_ROOT is None:
    print("RUN_OVERFLOW_EXPERIMENT=False：本次只校验源码，不启动求解。")
'''


RESULT_VIEW_CODE = '''# 只读取磁盘上的原始结果；不会导入 Torch 或重算残差。
import csv
from IPython.display import display, Image, Markdown


def show_saved_overflow_run(run_root):
    run_root = Path(run_root)
    summary = run_root / "summary.csv"
    if not summary.is_file():
        print("没有 summary.csv：", run_root)
        return
    with summary.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    columns = ["seed", "method", "status", "target_met", "returned_correction_dimension",
               "algorithm_seconds", "transformed_relative_residual"]
    def fmt(value):
        try:
            x = float(value)
            return f"{x:.3e}" if 0 < abs(x) < 1e-3 else f"{x:.4g}"
        except (TypeError, ValueError):
            return str(value or "—")
    rows = [[fmt(record.get(col)) for col in columns] for record in records]
    display(Markdown("| " + " | ".join(columns) + " |\\n|" + "|".join(["---"] * len(columns)) +
                     "|\\n" + "\\n".join("| " + " | ".join(row) + " |" for row in rows)))
    for image_path in sorted((run_root / "figures").glob("*.png")):
        display(Markdown(f"**{image_path.name}**"))
        display(Image(filename=str(image_path)))
'''


RESULT_DISPLAY_CODE = '''# 新运行的图统一显示在 Notebook 最后；仅加载已保存结果。
if globals().get("LAST_RUN_ROOT") is not None:
    show_saved_overflow_run(LAST_RUN_ROOT)
'''

GALLERY_HEADING = """## 实验图汇总

所有实验图集中放在代码后。下面的单元格显示本次新运行的结果；随后是已保存的对照实验和草图保真度补充实验图。
"""


def build_saved_cells(runroot: Path) -> list[dict]:
    summary_path = runroot / "summary.csv"
    config_path = runroot / "config.json"
    trajectory_path = runroot / "trajectory.json"
    if not all(p.is_file() for p in (summary_path, config_path, trajectory_path)):
        raise ValueError("Selected result is incomplete: summary/config/trajectory missing")
    import csv
    with summary_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    values = ("method", "status", "target_met", "returned_correction_dimension", "algorithm_seconds",
              "transformed_relative_residual", "backward_error_upper_bound")
    table = "| " + " | ".join(values) + " |\n|" + "|".join(["---"] * len(values)) + "|\n"
    for row in rows:
        table += "| " + " | ".join(str(row.get(key, "—")) for key in values) + " |\n"
    try:
        shown_path = runroot.relative_to(ROOT).as_posix()
    except ValueError:
        shown_path = runroot.as_posix()
    achieved = sum(str(row.get("target_met", "")).lower() == "true" for row in rows)
    target_note = (f"{len(rows)} 组中 {achieved} 组达到目标。"
                   "所有用时均为对应运行的耗时；未达标的方法没有“达到目标用时”。")
    text = ("## 已完成的一次实际运行（冻结展示）\n\n"
            f"结果目录：`{shown_path}`；种子：`{config.get('seeds')}`；"
            f"$n={config.get('n')}$、$d={config.get('d')}$、$\\ell={config.get('ell')}$；"
            f"目标 $\\rho_D\\le {config.get('target')}$。下表直接取原始 `summary.csv`，"
            "包含所有方法的失败或未达标状态；图直接来自该次的 `figures`。"
            f"**{target_note}** `algorithm_seconds` 不是达标时间。"
            f"原始 `summary.csv` SHA-256：`{digest(summary_path.read_bytes())}`。\n\n" + table)
    cells = [cell("markdown", text)]
    figures = sorted((runroot / "figures").glob("*.png"))
    for figure in figures:
        data = figure.read_bytes()
        figure_cell = cell("markdown", f"### {figure.name}\n\n"
                           f"原始 PNG SHA-256：`{digest(data)}`。\n\n"
                           f"![四种草图的溢出排队模型实际结果](attachment:{figure.name})")
        figure_cell["attachments"] = {figure.name: {"image/png": base64.b64encode(data).decode("ascii")}}
        cells.append(figure_cell)
    return cells


def build_saved_distortion_cells(
    runroot: Path,
    title: str = "草图保真度补充实验（溢出排队模型）",
) -> list[dict]:
    """Embed the completed geometry diagnostic and its original data, without solving."""
    runroot = Path(runroot).resolve()
    names = ("config.json", "summary.json", "provenance.json", "basis_rule.json",
             "distortion.csv", "figures/figure_manifest.json",
             "figures/subspace_distortion.png")
    payloads = {name: (runroot / name).read_bytes() for name in names}
    config = json.loads(payloads["config.json"])
    summary = json.loads(payloads["summary.json"])
    provenance = json.loads(payloads["provenance.json"])
    basis_rule = json.loads(payloads["basis_rule.json"])
    figure_manifest = json.loads(payloads["figures/figure_manifest.json"])
    csv_text = payloads["distortion.csv"].decode("utf-8-sig")
    records = list(csv.DictReader(io.StringIO(csv_text)))
    image_bytes = payloads["figures/subspace_distortion.png"]
    source_hashes = {name: digest(data) for name, data in payloads.items()}

    if provenance.get("status") != "complete" or figure_manifest.get("run_status") != "complete":
        raise ValueError("Distortion supplement requires a completed diagnostic run")
    if (config.get("n"), config.get("d"), config.get("row_sizes"), config.get("ranks")) != (12, 6, [400], [8]):
        raise ValueError("Expected the completed n=12,d=6,s=400,R=8 comparison")
    methods = {"kr", "otts_R8"}
    seeds = set(config.get("seeds", []))
    if set(config.get("methods", [])) != methods or len(seeds) != 20:
        raise ValueError("Expected KR and orthogonal TTStack with 20 seeds each")
    plotted = [2, 4, 8, 12]
    if (figure_manifest.get("checkpoints") != plotted or
            figure_manifest.get("excluded_checkpoints") != [16] or
            not figure_manifest.get("all_plotted_directions_retained")):
        raise ValueError("Figure checkpoints or rank-deficiency annotation differ from the saved figure")
    if (figure_manifest.get("sketch_rows"), figure_manifest.get("sketch_seeds")) != (400, 20):
        raise ValueError("Figure and diagnostic sketch sizes disagree")
    for name, expected in figure_manifest.get("source_sha256", {}).items():
        if source_hashes.get(name) != expected:
            raise ValueError(f"Saved figure source hash mismatch: {name}")
    if not image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Saved distortion figure is not a PNG image")
    if "ell=1" not in basis_rule.get("rule", ""):
        raise ValueError("Expected the shared ell=1 basis diagnostic")
    expected_keys = {(method, seed, k)
                     for method in methods for seed in seeds
                     for k in config["checkpoints"]}
    keys = {(record["method"], int(record["seed"]), int(record["k"]))
            for record in records}
    if keys != expected_keys or len(records) != len(expected_keys):
        raise ValueError("Distortion CSV is incomplete or has duplicate records")
    if any(int(record["rows"]) != 400 for record in records):
        raise ValueError("Distortion methods must use the same 400 sketch rows")
    for record in records:
        k = int(record["k"])
        dims = (int(record["effective_dimension"]), int(record["full_dimension"]),
                int(record["discarded_directions"]))
        if k in plotted and dims != (k + 1, k + 1, 0):
            raise ValueError("A plotted checkpoint has an unresolved Gram direction")
        if k == 16 and dims != (16, 17, 1):
            raise ValueError("The k=16 rank-deficiency caveat no longer matches the data")
    lookup = {(entry["method"], int(entry["k"])): entry for entry in summary}
    for method in methods:
        for k in plotted:
            values = [float(record["epsilon"]) for record in records
                      if record["method"] == method and int(record["k"]) == k]
            entry = lookup[(method, k)]
            if (entry["sketch_seeds"] != 20 or
                    abs(float(entry["median_epsilon"]) - median(values)) > 1e-12 or
                    abs(float(entry["fraction_epsilon_lt_one"]) -
                        sum(value < 1 for value in values) / 20) > 1e-12):
                raise ValueError("Distortion summary does not match the raw CSV")
    try:
        shown_path = runroot.relative_to(ROOT).as_posix()
    except ValueError:
        shown_path = runroot.as_posix()

    description = r"""在相同的溢出排队模型 $n=12,d=6$（$12^6=2,985,984$ 个状态）上，固定同一组由 $\ell=1$ 不完全正交化生成的基向量，比较 Gaussian 按行 Khatri–Rao 草图与正交 TTStack。两种方法均用 $s=400$ 行；TTStack 固定块秩 $R=8$、块数 $P=50$，每种方法各使用 20 个独立随机种子。此处固定草图尺寸，用来比较草图构造对子空间的保真度。

测量子空间为 $Z_k=[Ab,A^2v_1,\ldots,A^2v_k]$ 的列空间，真实 Gram 矩阵由未截断 TT 收缩得到。令 $\widehat Z_k$ 为该子空间的正交基，畸变指标定义为

$$
\varepsilon_k=\left\|(S\widehat Z_k)^T(S\widehat Z_k)-I\right\|_2.
$$

$\varepsilon_k$ 越小，草图越能保持该子空间上的向量范数；$\varepsilon_k<1$ 给出该次测量中严格正的范数下界。表中次数为 20 个随机种子中满足该条件的次数。
"""
    table = ("| 迭代 $k$ | 保留方向 | KR：畸变中位数 | TTStack：畸变中位数 | "
             "KR：$\\varepsilon_k<1$ | TTStack：$\\varepsilon_k<1$ |\n"
             "|---:|---:|---:|---:|---:|---:|\n")
    for k in plotted:
        kr = lookup[("kr", k)]
        otts = lookup[("otts_R8", k)]
        kr_count = round(float(kr["fraction_epsilon_lt_one"]) * 20)
        otts_count = round(float(otts["fraction_epsilon_lt_one"]) * 20)
        table += (f"| {k} | {k + 1}/{k + 1} | {kr['median_epsilon']:.3f} | "
                  f"{otts['median_epsilon']:.3f} | {kr_count}/20 | {otts_count}/20 |\n")
    interpretation = r"""
在最后一个完整保留方向的检查点 $k=12$，KR 的畸变中位数为 1.413，TTStack 为 0.516；满足 $\varepsilon_k<1$ 的次数分别为 5/20 与 19/20。该结果支持正交 TTStack 在这个算例、这一固定子空间上有更好的经验保真度。

$k=16$ 时，精确 Gram 的 17 个方向中有 1 个在数值上近似相关。因此主图只画 $k=2,4,8,12$；$k=16$ 的完整原始记录仍保留在本单元格的元数据中，其统计量仅适用于保留的 16 维数值子空间。此图比较固定草图的经验几何性质，不构成一般子空间嵌入定理，也不能直接推断完整求解器的收敛性、速度或自适应策略的效果。
"""
    summary_cell = cell(
        "markdown", f"## {title}\n\n" + description + "\n" + table + "\n" +
        interpretation + f"\n\n结果来源：{shown_path}。原始 CSV、汇总表、配置、"
        "基生成规则、来源记录和文件哈希均内嵌在本单元格的元数据中，可脱离原目录查看。\n")
    summary_cell["metadata"] = {
        "tags": ["saved-overflow-distortion-summary"],
        "saved_overflow_distortion": {
            "source_run": shown_path,
            "source_sha256": source_hashes,
            "config": config,
            "summary": summary,
            "basis_rule": basis_rule,
            "provenance": provenance,
            "figure_manifest": figure_manifest,
            "distortion_csv": csv_text,
        },
    }
    image_name = "overflow_queue_subspace_distortion.png"
    caption = r"""### 图：相同行数下的草图保真度

(a) 子空间畸变 $\varepsilon_k$（对数纵轴），灰色水平虚线表示 $\varepsilon_k=1$；(b) 草图在真实正交子空间上的最小平方奇异值。粗线和标记为 20 个种子的中位数，阴影为四分位区间，浅色细线显示每个种子的原始结果。所有已绘检查点均保留全部方向；$k=16$ 因精确 Gram 数值秩缺损而未列入主图。
"""
    figure_cell = cell("markdown", caption + "\n\n"
                       f"![溢出排队模型上 KR 与正交 TTStack 的子空间保真度](attachment:{image_name})\n\n"
                       f"原始 PNG SHA-256：{source_hashes['figures/subspace_distortion.png']}。\n")
    figure_cell["metadata"] = {
        "tags": ["saved-overflow-distortion-figure"],
        "source_run": shown_path,
        "source_sha256": source_hashes["figures/subspace_distortion.png"],
        "source_file": "figures/subspace_distortion.png",
    }
    figure_cell["attachments"] = {
        image_name: {"image/png": base64.b64encode(image_bytes).decode("ascii")}
    }
    return [summary_cell, figure_cell]


def build_notebook(
    snapshot: Path,
    results: Path | None = None,
    distortion_results: Path | None = DEFAULT_DISTORTION_RESULTS,
) -> dict:
    blob64, archive_sha, manifest = build_archive(snapshot)
    frozen_hashes = json.loads((snapshot / "SOURCE_SHA256.json").read_text(encoding="utf-8"))
    cells = [
        cell("markdown", build_intro(archive_sha, manifest, frozen_hashes[PLOT_ARCNAME])),
        cell("code", archive_code(blob64, archive_sha, manifest), hidden=True),
        cell("code", MATERIALIZE_CODE),
        cell("markdown", "## 参数与运行\n\n下一个单元格是唯一的用户参数区。默认只校验归档；将 `RUN_OVERFLOW_EXPERIMENT` 改为 `True` 才会创建新结果。需要在 VS Code/Jupyter 里选定安装数值依赖的 Python 内核。"),
        cell("code", CONFIG_CODE),
        cell("code", LAUNCH_CODE),
        cell("code", RESULT_VIEW_CODE),
    ]
    saved_figures = []
    if results is not None:
        saved = build_saved_cells(results)
        cells.extend(c for c in saved if not c.get("attachments"))
        saved_figures.extend(c for c in saved if c.get("attachments"))
    if distortion_results is not None:
        saved = build_saved_distortion_cells(distortion_results)
        cells.extend(c for c in saved if not c.get("attachments"))
        saved_figures.extend(c for c in saved if c.get("attachments"))
    gallery_heading = cell("markdown", GALLERY_HEADING)
    gallery_heading["metadata"]["tags"] = ["experiment-figure-gallery-heading"]
    gallery_display = cell("code", RESULT_DISPLAY_CODE)
    gallery_display["metadata"]["tags"] = ["experiment-figure-gallery-current-run"]
    cells.extend([gallery_heading, gallery_display, *saved_figures])
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "overflow_queue_source_snapshot": snapshot.as_posix(),
            "overflow_queue_source_archive_sha256": archive_sha,
            "overflow_queue_run_plot_sha256": frozen_hashes[PLOT_ARCNAME],
            "overflow_queue_final_plot_sha256": manifest[PLOT_ARCNAME],
            "overflow_queue_saved_run": None if results is None else results.as_posix(),
            "overflow_queue_distortion_saved_run": (
                None if distortion_results is None else distortion_results.as_posix()),
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--distortion-results", type=Path, default=DEFAULT_DISTORTION_RESULTS,
                        help="Completed fixed-subspace comparison embedded as a saved supplement")
    parser.add_argument("--skip-distortion", action="store_true",
                        help="Omit the saved fixed-subspace supplement")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    notebook = build_notebook(args.snapshot.resolve(),
                              args.results.resolve() if args.results else None,
                              None if args.skip_distortion else args.distortion_results.resolve())
    args.output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(args.output.resolve())
    print(f"cells={len(notebook['cells'])} archive_sha256={notebook['metadata']['overflow_queue_source_archive_sha256']}")


if __name__ == "__main__":
    main()
