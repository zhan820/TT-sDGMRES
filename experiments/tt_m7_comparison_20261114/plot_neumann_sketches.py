"""Draw the two Neumann convergence panels with embedded PGFPlots data."""
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import csv
import json


_METHODS = (("dgmres", "baselinecurve"), ("sdgmres16", "fullcurve"), ("krp16", "krpcurve"), ("two16", "ttcurve"))


def _horizontal(end):
    """Use few, round tick labels on a linear axis with room for the origin."""
    step = 10.0 ** math.floor(math.log10(end / 4.0))
    delta = min((step * m for m in (1, 2, 2.5, 5, 10)),
                key=lambda h: abs(end / h - 4.3))
    if end >= 5 and end == int(end):
        delta = max(1.0, round(delta))
    if 120 <= end <= 140:
        delta = 20
    right = math.ceil(end / delta) * delta
    if right > 1.15 * end:
        right = end
    marks = ",".join(f"{i*delta:g}" for i in range(math.floor(right/delta+1.e-8)+1))
    return f"xmin={-.039*right:.9g},xmax={1.028*right:.9g},xtick={{{marks}}}"


def _vertical(values):
    lo, hi = math.log10(min(values)), math.log10(max(values))
    gap = max(1, math.ceil((hi - lo) / 5.25))
    lower = lo
    if lo - gap * math.floor(lo / gap) < 0.32:
        lower = gap * math.floor(lo / gap)
    upper = max(hi, 0.)
    ticks = range(math.ceil(lower / gap) * gap, math.floor(upper / gap) * gap + 1, gap)
    marks = ",".join(f"1e{p}" for p in ticks)
    labels = ",".join(f"$10^{{{p}}}$" for p in ticks)
    pad = max(.18, (upper-lower)*.037)
    return (f"ymin={10**(lower-pad):.9g},ymax={10**(upper+pad):.9g},"
            f"ytick={{{marks}}},yticklabels={{{labels}}}")


_TEX = r"""\documentclass[border=4pt]{standalone}
\usepackage{amsmath}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\definecolor{fullteal}{RGB}{0,128,128}
% DGMRES: only the initial and recorded check points (no filled-in iterations).
% Sketched solvers: online checks and residuals reconstructed after stopping.
% The time column excludes offline diagnostics and spectral verification.
@TABLES@
\pgfplotsset{
  series/.style={line width=.80pt,line join=round,solid,
    mark options={solid,line width=.30pt}},
  baselineplot/.style={series,black,dash pattern=on 3.4pt off 2.3pt,
    mark=diamond*,mark size=2.15pt,mark options={solid,fill=white,line width=.55pt}},
  full/.style={series,fullteal,mark=*,mark size=.60pt},
  krp/.style={series,red,mark=square*,mark size=.50pt},
  ttstack/.style={series,blue,mark=triangle*,mark size=.82pt},
  samplekey/.style={mark repeat=3,mark phase=2}
}
\newcommand{\curves}[1]{%
  \addlegendimage{baselineplot,samplekey}\addlegendentry{DGMRES}
  \addlegendimage{full,samplekey,mark size=1.45pt}\addlegendentry{sDGMRES}
  \addlegendimage{krp,samplekey,mark size=1.45pt}\addlegendentry{TT-sDGMRES (KRP)}
  \addlegendimage{ttstack,samplekey,mark size=2.10pt}\addlegendentry{TT-sDGMRES (TTStack)}
  \addplot[full,forget plot] table[x=#1,y=residual] {\fullcurve};
  \addplot[krp,forget plot] table[x=#1,y=residual] {\krpcurve};
  \addplot[ttstack,forget plot] table[x=#1,y=residual] {\ttcurve};
  \addplot[baselineplot,forget plot] table[x=#1,y=residual] {\baselinecurve};
  \addplot[full,only marks,mark size=1.70pt,mark indices={@FULLEND@},forget plot] table[x=#1,y=residual] {\fullcurve};
  \addplot[black,only marks,mark=diamond*,mark size=2.15pt,mark indices={@BASEEND@},forget plot] table[x=#1,y=residual] {\baselinecurve};
  \addplot[krp,only marks,mark size=1.50pt,mark indices={@KRPEND@},forget plot] table[x=#1,y=residual] {\krpcurve};
  \addplot[ttstack,only marks,mark size=2.25pt,mark indices={@TTEND@},forget plot] table[x=#1,y=residual] {\ttcurve};
}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1,horizontal sep=46pt},
  width=241pt,height=149pt,scale only axis,
  ymode=log,log basis y=10,
  @YLIMITS@,
  scaled x ticks=false,
  tick label style={font=\normalsize},
  xlabel style={font=\normalsize},
  xticklabel style={/pgf/number format/fixed,/pgf/number format/precision=4},
  axis lines=box,axis line style={black,line width=.4pt},
  tick align=inside,tick pos=both,major tick length=3.5pt,
  major tick style={black!50,line width=.25pt},
  minor tick num=0,minor ytick={},
  ymajorgrids=true,xmajorgrids=false,
  major grid style={black!25,line width=.4pt,dash pattern=on 3pt off 3pt},
  legend style={font=\footnotesize,at={(.974,.965)},anchor=north east,
    draw=black,fill=white,line width=.4pt,inner sep=2.15pt,
    row sep=-.5pt,column sep=1pt,legend cell align=left},
  legend columns=1,unbounded coords=jump
]
\nextgroupplot[xlabel={Iteration},@STEPS@,
  ylabel={$\displaystyle\frac{\|A(b-Ax_k)\|_2}{\|Ab\|_2}$},
  ylabel style={font=\normalsize}]
\curves{step}
\nextgroupplot[xlabel={Time (s)},@TIME@]
\curves{seconds}
\end{groupplot}
\end{tikzpicture}
\end{document}
"""


def _source(records):
    runs = {r["method"]: (r["trace"] if r["method"] == "dgmres" else r["points"])
            for r in records}
    if set(runs) != {method for method, _ in _METHODS}:
        raise ValueError("Expected DGMRES, sDGMRES, TT-KRP and TTStack records.")
    tables, residuals = [], []
    for method, label in _METHODS:
        table = [r"\pgfplotstableread{", "step seconds residual"]
        for point in runs[method]:
            step, t, res = (point[k] for k in ("step", "seconds", "residual"))
            if not (math.isfinite(res) and res > 0 and math.isfinite(t) and t >= 0):
                raise ValueError(f"Invalid point at {method}, step {step}")
            table.append(f"{step} {t:.17g} {res:.17g}")
            residuals.append(res)
        table.append("}\\" + label)
        tables.append("\n".join(table))
    return (_TEX.replace("@TABLES@", "\n".join(tables))
            .replace("@BASEEND@", str(len(runs["dgmres"])))
            .replace("@FULLEND@", str(len(runs["sdgmres16"])))
            .replace("@KRPEND@", str(len(runs["krp16"])))
            .replace("@TTEND@", str(len(runs["two16"])))
            .replace("@YLIMITS@", _vertical(residuals))
            .replace("@STEPS@", _horizontal(max(p[-1]["step"] for p in runs.values())))
            .replace("@TIME@", _horizontal(max(p[-1]["seconds"] for p in runs.values()))))


def _run(cmd, folder):
    job = subprocess.run(cmd, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, timeout=120)
    if job.returncode:
        raise RuntimeError(job.stdout.decode("utf8", errors="replace")[-2400:])


def draw(records, root):
    """Connect only the available measurements for each of the four methods."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="neumann_plot_") as tmp:
        folder = Path(tmp)
        (folder / "convergence.tex").write_text(_source(records), encoding="ascii")
        _run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode",
              "-no-shell-escape", "convergence.tex"], folder)
        _run(["pdftoppm", "-singlefile", "-r", "360", "-png",
              "convergence.pdf", "convergence"], folder)
        for suffix in ("tex", "pdf", "png"):
            name = "convergence." + suffix
            shutil.copyfile(folder / name, root / name)


def load_dgmres(root):
    """Use the matched L4 measurements or the baseline supplied in the figure package."""
    local = Path(root) / "dgmres.json"
    if local.is_file():
        return json.loads(local.read_text(encoding="utf8"))
    paired = Path(root).parent / "neumann_matched_12pow7" / "records.json"
    runs = json.loads(paired.read_text(encoding="utf8"))
    (baseline,) = [run for run in runs if run["method"] == "dgmres"]
    return baseline


def report(records, root):
    baseline = load_dgmres(root)
    if baseline["method"] != "dgmres" or baseline["cycles"] != 1:
        raise ValueError("The reference run must be unrestarted DGMRES.")
    for r in records:
        if (baseline["problem"] != r["problem"] or baseline["env"] != r["env"] or
            any(baseline["config"][k] != r["config"][k] for k in
                ("initial_guess", "tol", "period", "restart", "maxit", "seconds"))):
            raise ValueError("The baseline and sketch runs use different problems or settings.")
    records = [baseline, *records]
    names = {"dgmres":"DGMRES","sdgmres16":"sDGMRES","krp16":"TT-sDGMRES (KRP)","two16":"TT-sDGMRES (TTStack)"}
    root = Path(root)
    draw(records,root)
    points,summary=[],[]
    for r in records:
        plain = r["method"] == "dgmres"
        stats = {} if plain else r["stats"]
        row=dict(method=r["method"],name=names[r["method"]],gpu=r["env"]["gpu"],status=r["status"],
                 steps=r["steps"],solve_s=r["online"],offline_reconstruction_s=None if plain else r["audit_s"],
                 verification_s=r["verification_seconds"],true_residual=r["dense_check"],
                 relative_solution_error=r["rel_error"],sketch_residual=None if plain else r["sketch_residual"],
                 basis_MiB=r["peak_basis_bytes"]/2**20,peak_GPU_MiB=r["peak_allocated_bytes"]/2**20,
                 host_basis_MiB=r.get("host_basis_bytes",0)/2**20,max_TT_rank=r["peak_rank"],
                 online_checks=r["n_checks"],reference_check=r["reference_check"])
        for k in ["main_map_s","aux_map_s","selector_s","main_ls_s","reconstruction_s","check_s"]:
            row[k]=None if plain else stats[k]
        summary.append(row)
        for pt in (r["trace"] if plain else r["points"]):
            points.append(dict(method=r["method"],step=pt["step"],seconds=pt["seconds"],
                               residual=pt["residual"],sketch_residual=None if plain else pt["sketch_residual"],
                               kind=pt["kind"]))
    for file,data in [("summary.csv",summary),("trace.csv",points)]:
        with (root/file).open("w",encoding="utf-8-sig",newline="") as stream:
            wr=csv.DictWriter(stream,fieldnames=list(data[0]))
            wr.writeheader()
            wr.writerows(data)
    byname={r["method"]:r for r in summary}
    b,a,k,t=(byname[x[0]] for x in _METHODS)
    text=[r"# Neumann–Poisson，$12^7$ 维，DGMRES 与三种草图方法","",
          f"四种方法均在 {a['gpu']} 上各运行一次。FP64，零初值，不重启，最多 300 步或 1000 秒。"
          "普通 DGMRES 采用完全正交化，沿用同一算例另一批次的记录。算子和右端项的哈希均一致。"
          "三种草图方法的主、辅助草图各 480 行，种子分别为 20261145、20261173。以 20261214 为选列种子，"
          "从至多 16 个候选方向中按最小二乘系数的绝对值选取至多 4 个方向。主最小二乘保留全部历史列。","",
          r"全向量 sDGMRES 和 TTStack 组使用相同的正交 TTStack 草图，块秩 8，共 60 块。KRP 组的主、辅助草图均为按行高斯 Khatri–Rao 积，每一行除以 $\sqrt{480}$。"
          "两种 TT 方法都使用历史秩预测的随机截断，容差为 $10^{-8}$，秩上限 200。","",
          "![收敛曲线](convergence.png)","",
          r"纵轴为 $\|A(b-Ax_k)\|_2/\|Ab\|_2$。左图按迭代步数，右图按累计净求解时间。普通 DGMRES 的虚线仅连接初值及实际检查点，实心点标出各方法的停止位置。","",
          "|方法|步数|净时间（秒）|终值真实残差|相对解误差|基存储（MiB）|峰值显存（MiB）|",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for x in summary:
        text.append(f"|{x['name']}|{x['steps']}|{x['solve_s']:.3f}|{x['true_residual']:.4e}|"
                    f"{x['relative_solution_error']:.4e}|{x['basis_MiB']:,.2f}|{x['peak_GPU_MiB']:,.2f}|")
    text+=["","## 计时和复核","",
           "|方法|在线检查次数|在线解重构（秒）|额外逐步复算（秒）|终值与参考解核对（秒）|",
           "|---|---:|---:|---:|---:|"]
    text.append(f"|{b['name']}|{b['online_checks']}|—|—|{b['verification_s']:.3f}|")
    for x in summary[1:]:
        text.append(f"|{x['name']}|{x['online_checks']}|{x['reconstruction_s']:.3f}|"
                    f"{x['offline_reconstruction_s']:.3f}|{x['verification_s']:.3f}|")
    text+=["",f"本次 KRP 与 TTStack 的耗时比为 {k['solve_s']/t['solve_s']:.2f}。KRP 多用了 "
           f"{k['solve_s']-t['solve_s']:.3f} 秒，其中在线解重构多用了 "
           f"{k['reconstruction_s']-t['reconstruction_s']:.3f} 秒。","",
           r"DGMRES 每 10 步或小问题残差达标时检查真实变换残差，按真实残差停止。主机与显存间的基向量传输已计时。三种草图方法每 10 步、草图残差达标或达到上限时检查真实变换残差，两种相对残差都不超过 $10^{-8}$ 时停止。"
           "净时间包括初始化、求解、必要的解重构与停止检验。预热、其他步骤的补算和独立终值复核单列。"
           "基存储只统计实际保留的基向量，峰值显存为求解过程的 PyTorch 最大已分配显存。","",
           "trace.csv 中 solver_check 表示在线检查，offline 表示停止后用当步基和系数补算的值。DGMRES 只保留初值和检查点，未记录的分项耗时留空。"
           "TT 重构恢复上次在线检查后的随机数状态和历史秩。所有点按实测数据连接。"
           "独立复核采用全向量差分算子，参考解由一维正交特征分解和张量积得到，常数模态置零。","",
           "## 文件与复现","",
           "绘图参照 Bucci、Palitta 和 Robol 的 Randomized Sketched TT-GMRES for Linear Systems with Tensor Structure，"
           "SIAM Journal on Scientific Computing 47(5)，2025，图 1 和图 3（A2820–A2821）。图中普通 DGMRES 数据来自 neumann_matched_12pow7，其余三条曲线来自 neumann_sketches_12pow7。","",
           "解压实验包后，用 pdflatex 编译 convergence.tex 即可生成矢量图。"
           "运行 python plot_neumann_sketches.py 可从 records.json 和 dgmres.json 重生成图表，需 pdflatex、PGFPlots 和 pdftoppm。"
           "在安装 PyTorch、Triton、NumPy、SciPy 与 psutil 的 Colab GPU 环境运行 python run_sketches.py 可重新运行三种草图方法。普通 DGMRES 的原始运行程序见 neumann_matched_12pow7/neumann_pair.zip。"]
    (root/"README.md").write_text("\n".join(text)+"\n",encoding="utf8")


if __name__=="__main__":
    dest=Path(__file__).resolve().parent
    if not (dest / "records.json").is_file():
        dest = dest.parents[1] / "output" / "experiments" / dest.name / "neumann_sketches_12pow7"
    report(json.loads((dest/"records.json").read_text(encoding="utf8")),dest)
