"""Report the matched full-vector / TT comparison from saved Colab records."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MaxNLocator, NullFormatter
import numpy as np


NAMES = {"dgmres": "DGMRES", "sdgmres16": "sDGMRES", "two16": "TT-sDGMRES"}
STATUS = {
    "converged": "收敛", "iteration_limit": "达到步数上限", "time_limit": "达到时间上限",
    "memory_limit": "达到内存上限", "gpu_memory_limit": "达到显存上限",
    "basis_breakdown": "构基中断", "verification_mismatch": "终值复算不一致",
    "tolerance_missed": "终值复算未达标",
}
STYLE = {
    "dgmres": ("#656565", (0, (6, 2.5)), "o"),
    "sdgmres16": ("#282828", (0, (5, 1.8, 1, 1.8)), "s"),
    "two16": ("#000000", "-", "^"),
}
MIB = 2**20


def _check(records):
    runs = {r["method"]: r for r in records}
    if len(records) != len(NAMES) or runs.keys() != NAMES.keys():
        raise ValueError("Expected one record per method: " + ", ".join(NAMES))
    for keys in (("env", "gpu"), ("problem", "operator_hash"), ("problem", "rhs_hash"),
                 ("config", "tol"), ("config", "maxit"), ("config", "seconds")):
        vals = {r.get(keys[0], {}).get(keys[1]) for r in records} - {None}
        if len(vals) > 1:
            raise ValueError(f"Comparison inputs differ: {keys} {vals}")
    for r in records:
        tr = r["trace"]
        if not tr or tr[0]["step"] != 0 or tr[0]["seconds"] != 0 or tr[0]["residual"] != 1:
            raise ValueError(f"Unexpected initial point in {r['method']}")
        if tr[-1]["step"] != r["steps"] or not math.isclose(
                tr[-1]["residual"], r["residual"], rel_tol=1.e-8, abs_tol=1.e-14):
            raise ValueError(f"Terminal point inconsistent in {r['method']}")
        for key in ("step", "seconds", "residual"):
            values = np.array([t[key] for t in tr], dtype=float)
            if not (np.isfinite(values).all() and np.all(values >= 0)) or (
                    key != "residual" and np.any(np.diff(values) < 0)):
                raise ValueError(f"Invalid {key} trajectory in {r['method']}")
    return {m: runs[m] for m in NAMES}


def _summary(r, tol, levels):
    m, tr = r["method"], r["trace"]
    sk = r.get("sketch_residual", tr[-1].get("sketch_residual"))
    passed = (r["status"] == "converged" and r["residual"] <= tol and
              r["dense_check"] <= tol and (m == "dgmres" or sk is None or sk <= tol))
    host = r.get("host_basis_bytes", r.get("memory", {}).get("host_basis_bytes", 0))
    peak = r.get("peak_allocated_bytes")
    best = min(tr, key=lambda t: t["residual"])
    row = dict(method=m, algorithm=NAMES[m], gpu=r["env"]["gpu"], status=r["status"],
               converged=int(passed), tol=tol, steps=r["steps"], online_s=r["online"],
               accepted_s=r["online"] if passed else None, extra_s=r.get("extra"),
               wall_s=r.get("wall"), verify_s=r.get("verification_seconds"),
               residual=r["residual"], dense_check=r["dense_check"], rel_error=r.get("rel_error"),
               check_difference=abs(r["residual"] - r["dense_check"]),
               sketch_residual=sk if m != "dgmres" else None,
               model_residual=sk if m == "dgmres" else None,
               best_residual=best["residual"], best_step=best["step"],
               checks=len(tr)-1, peak_basis_bytes=r["peak_basis_bytes"],
               basis_MiB=r["peak_basis_bytes"]/MIB, host_basis_bytes=host,
               peak_allocated_bytes=peak, peak_allocated_MiB=peak/MIB if peak is not None else None,
               peak_tt_rank=r.get("peak_rank") if m=="two16" else None)
    row.update(reference_check=r.get("reference_check"), null_fraction=r.get("null_fraction"),
               avg_ms_per_step=1000*r["online"]/r["steps"])
    for key in ["main_map_s","aux_map_s","selector_s","main_ls_s","reconstruction_s","check_s"]:
        row[key]=r.get("stats",{}).get(key)
    for level in levels:
        hit = {} if r["status"]=="verification_mismatch" else next(
            (t for t in tr if t["residual"] <= level), {})
        key = f"first_{level:.0e}"
        row[key+"_step"] = hit.get("step")
        row[key+"_s"] = hit.get("seconds")
        row[key+"_residual"] = hit.get("residual")
    return row


def _draw(runs, tol, root):
    rc = {"font.family":"serif", "mathtext.fontset":"stix", "font.size":10.4,
          "axes.linewidth":.85, "xtick.direction":"in", "ytick.direction":"in",
          "xtick.top":True, "ytick.right":True, "pdf.fonttype":42, "path.simplify":False}
    tr = [t for r in runs.values() for t in r["trace"]]
    ys = [v["residual"] for v in tr if v["residual"] > 0]+[tol]
    lo, hi = math.log10(min(ys)), math.log10(max(ys))
    stride = max(1, math.ceil((hi-lo)/6))
    ticks = [10.**p for p in range(math.ceil(lo-.15), math.floor(hi+.15)+1) if p%stride==0]
    times = [r["online"] for r in runs.values() if r["online"] > 0]
    logtime = bool(times) and max(times) > max(12*min(times), 20.)
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(10.25, 4.28), sharey=True)
        fig.subplots_adjust(left=.078, right=.984, bottom=.145, top=.786, wspace=.105)
        handles = []
        for m,(color,style,marker) in STYLE.items():
            handles.append(Line2D([], [], label=NAMES[m], color=color, ls=style, lw=1.4,
                                  marker=marker, ms=4.8, mec=color, mew=.95, mfc="white"))
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, handlelength=3.,
                   columnspacing=2.7, bbox_to_anchor=(.53,1.), fontsize=11.5)
        for i, (ax, key) in enumerate(zip(axes, ("step", "seconds"))):
            ax.set_title(("(a) Iteration history", "(b) Time history")[i], fontsize=11.8, pad=8)
            ax.set_yscale("log")
            ax.set_ylim(10**(lo-.42), 10**(hi+.32))
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(LogFormatterMathtext())
            ax.yaxis.set_minor_locator(FixedLocator([10.**p for p in range(math.floor(lo), 1) if p%stride]))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(axis="y", color=".85", ls=":", lw=.62)
            ax.set_axisbelow(True)
            ax.axhline(tol, color=".51", ls=(0,(1.2,2)), lw=.95, zorder=1)
            xmax = max([t[key] for t in tr] + [1.e-3])
            if i and logtime:
                ax.set_xscale("symlog", linthresh=1., linscale=.7)
                ts = [0, .5, 1]+[t for t in [2,5,10,30,100,300,1000] if t<=xmax*1.06]
                ax.set_xticks(ts, [f"{t:g}" for t in ts])
                ax.set_xlim(-.09, 1.16*xmax)
                ax.set_xlabel("Cumulative solve time (s, log scale above 1 s)", labelpad=6)
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=i==0, steps=[1,2,2.5,5,10]))
                ax.set_xlim(-.025*xmax, 1.045*xmax)
                ax.set_xlabel(("Iteration", "Cumulative solve time (s)")[i], labelpad=6)
            for j,(m,r) in enumerate(runs.items()):
                x = np.array([t[key] for t in r["trace"]])
                y = np.array([t["residual"] for t in r["trace"]])
                xx = ax.xaxis.get_transform().transform(x)
                color,style,marker = STYLE[m]
                ax.plot(x, y, color=color, ls=style, lw=1.24 if j!=2 else 1.4, zorder=2)
                marks = np.arange(.135+.055*j, .9, .245)
                idx = sorted(({int(np.argmin(abs(xx-f*xx[-1]))) for f in marks} | {len(x)-1}) - {0})
                ax.plot(x[idx], y[idx], color=color, ls="none", marker=marker, ms=4.6, mfc="white",
                        mew=1., zorder=3)
            ax.plot(0, 1, marker="o", color="black", ms=3.8, zorder=4)
        axes[0].set_ylabel("True relative transformed residual", labelpad=6)
        fig.savefig(root/"convergence.pdf")
        fig.savefig(root/"convergence.png", dpi=275)
        plt.close(fig)
    return logtime


def _fmt(x, spec=".3f"):
    return format(x,spec) if x is not None else "—"


def _notes(runs, rows, levels, logtime):
    ref, sk, tt = rows
    cfg = runs["two16"].get("config",{})
    lines = [r"# $12^7$ Neumann–Poisson 同策略对比", "",
             f"在 {ref['gpu']} 上以双精度、零初值运行三种方法，每种运行一次。"
             f"问题规模为 35,831,808，停止容差为 {tt['tol']:.0e}，"
             f"上限为 {cfg.get('maxit',300)} 个修正方向或 {cfg.get('seconds',1000):g} 秒净求解时间。", "",
             "全向量 sDGMRES 和 TT-sDGMRES 均采用双侧草图选列。主草图和辅助草图均为 480 行的 TTStack，块秩为 8。"
             "列数超过 16 时，保留最近两列，再从其余列中无放回抽取 14 列。"
             "在候选列上求解辅助最小二乘问题，按系数绝对值选出至多 4 个方向用于正交化。主最小二乘问题保留全部历史列。"
             f"TT 版采用历史秩预测的随机 KRP 截断，截断容差为 {cfg.get('round_eps',1e-8):.0e}，"
             f"秩上限为 {cfg.get('rank_cap',200)}。普通 DGMRES 用全向量及完整正交化。三种方法均不重启。", "",
             "## 求解结果", "", "|方法|停止原因|步数|净时间（秒）|独立复算的相对变换残差|相对解误差|峰值基存储（MiB）|峰值显存（MiB）|",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        state = STATUS.get(row["status"],row["status"])
        if not row["converged"] and state=="收敛":
            state = "复核未达标"
        lines.append(f"|{row['algorithm']}|{state}|{row['steps']}|{row['online_s']:.3f}|"
                     f"{row['dense_check']:.4e}|{_fmt(row['rel_error'],'.4e')}|{row['basis_MiB']:,.2f}|"
                     f"{_fmt(row['peak_allocated_MiB'],',.2f')}|")
    lines+=[""]
    if sk["accepted_s"] and tt["accepted_s"]:
        lines.append(f"按实际停止时的净时间，全向量 sDGMRES 与 TT-sDGMRES 的耗时比为 "
                     f"{sk['accepted_s']/tt['accepted_s']:.3f}。")
    else:
        lines.append("两种草图方法未能同时通过停止检验，故不报告收敛加速比。")
    if tt["basis_MiB"] and sk["basis_MiB"]:
        lines[-1]+=f"全向量 sDGMRES 的峰值基存储是 TT 版的 {sk['basis_MiB']/tt['basis_MiB']:.2f} 倍。"
    lines+=["", "![三种算法随步数和时间变化的收敛曲线](convergence.png)", "",
            r"曲线连接原问题的实测点，纵轴为 $\|A(b-Ax_k)\|_2/\|Ab\|_2$，水平点线表示停止容差。"
            "两种草图方法停止时要求真实残差与草图残差均达标。"
            +("右图在 1 秒以上使用对数刻度。" if logtime else ""), "",
            "## 首次实测达到相同精度", "",
            "表中给出步数及该步累计净时间（秒），不在检查点间插值。破折号表示未在有效记录中观测到达标。"
            "每行最后一列为该精度下全向量 sDGMRES 的耗时除以 TT 版耗时。", "",
            "|真实相对变换残差上限|DGMRES|sDGMRES|TT-sDGMRES|耗时比|", "|---|---:|---:|---:|---:|"]
    for level in levels:
        key = f"first_{level:.0e}"
        times = [row[key+"_s"] for row in rows]
        cells = [f"{row[key+'_step']} 步 / {t:.3f}" if t is not None else "—" for row,t in zip(rows,times)]
        cells.append(f"{times[1]/times[2]:.3f}" if times[1] and times[2] else "—")
        lines.append(f"|{level:.0e}|"+'|'.join(cells)+"|")
    lines+=["", "## 两种草图方法的分项耗时", "",
            "|方法|平均每步（毫秒）|主草图列计算（秒）|辅助草图（秒）|重构解（秒）|残差检查（秒）|检查次数|",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for item in [sk,tt]:
        lines.append("|"+item["algorithm"]+"|"+"|".join(_fmt(item[k]) for k in
            ["avg_ms_per_step","main_map_s","aux_map_s","reconstruction_s","check_s"])+f"|{item['checks']}|")
    lines+=["",r"主草图列的计时包括计算 $SAb$ 和 $SA^2v_j$。全向量版连续施加两次算子，并复用 $Av_j$。TT 版将算子与草图直接收缩。表中列出的是部分计时项。",
            "", "## 独立复核", "",
            r"对一维 Neumann 矩阵作正交特征分解。在张量积特征基中，将右端对应各非零特征值的分量除以相应特征值，常数模态置零，得到参考解 $x_{\mathrm D}$。相对解误差为 $\|x-x_{\mathrm D}\|_2/\|x_{\mathrm D}\|_2$。",
            f"草图种子取 {cfg['seed']+31} 和 {cfg['seed']+59}，候选列采样种子取 {cfg['sample_seed']}。两版在共同执行的构基步骤中使用相同的候选集合。按系数绝对值选出的方向可以不同。",
            "", "## 统计口径", "",
            "净时间包括初始化、迭代、解重构和必要的停止检验。预热、额外诊断与终值独立复算不计入净时间。"
            "峰值基存储统计实际保留的基向量。峰值显存采用 PyTorch 统计的已分配显存，含工作空间和临时张量。"]
    for row in rows:
        if row["host_basis_bytes"]:
            lines.append(f"{row['algorithm']} 最多有 {row['host_basis_bytes']/MIB:,.2f} MiB 的基向量放在主机内存，传输耗时已计入。")
    lines+=["","[矢量图](convergence.pdf) · [汇总](summary.csv) · [检查点](trace.csv) · [原始记录](records.json)",
            "", "## 复现", "",
            "解压完整实验包后，在配有 PyTorch、Triton、NumPy、SciPy 和 psutil 的 Colab GPU 环境中运行 `python run_pair.py` 可重新求解。"
            "运行 `python plot_neumann_pair.py` 可用本次保存的 records.json 重新绘图，需安装 Matplotlib 和 NumPy。"]
    return "\n".join(lines)+"\n"


def _csv(path, data):
    fields = list(dict.fromkeys(key for item in data for key in item))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def report(records, root):
    """Validate matched Neumann runs, save all measured points, and draw one figure."""
    runs = _check(list(records))
    tol = runs["two16"].get("config",{}).get("tol",1.e-8)
    levels = sorted({1.e-2, 1.e-3, 1.e-4, 1.e-5, 1.e-6, 1.e-7, tol}, reverse=True)
    rows = [_summary(r, tol, levels) for r in runs.values()]
    points = [dict(method=m, **t) for m,r in runs.items() for t in r["trace"]]
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    (root/"records.json").write_text(json.dumps(list(runs.values()), ensure_ascii=False,
                                               allow_nan=False, indent=2), encoding="utf-8")
    _csv(root/"summary.csv",rows)
    _csv(root/"trace.csv",points)
    logtime = _draw(runs, tol, root)
    (root/"README.md").write_text(_notes(runs, rows, levels, logtime), encoding="utf-8")
    return rows


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    report(json.loads((folder/"records.json").read_text(encoding="utf-8")), folder)
