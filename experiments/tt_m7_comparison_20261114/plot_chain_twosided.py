"""Export the full-history and right-column-sampling TT-sDGMRES runs.

The input is the decoded Colab output. No solver or timing is run here.
"""
import json
import math
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MaxNLocator, NullFormatter
import numpy as np

if __package__:
    from .plot_chain_cap import CASES, RC, STATUS, _csv, _device, _summary
else:
    from plot_chain_cap import CASES, RC, STATUS, _csv, _device, _summary


SIZES = {"q4": 0, "p8": 8, "p16": 16, "p32": 32}
LABEL = {"q4": "All columns", "p8": r"$p=8$", "p16": r"$p=16$", "p32": r"$p=32$"}
STYLE = {
    "q4":  ("#20252a", "-", "o"),
    "p8":  ("#1768a8", (0, (6, 2.5)), "s"),
    "p16": ("#b34813", (0, (4, 2, 1.2, 2)), "^"),
    "p32": ("#00735c", (0, (1.6, 1.6)), "D"),
}
FILES = ("README.md", "records.json", "summary.csv", "trace.csv",
         "convergence.pdf", "convergence.png", "diagnostics.pdf", "diagnostics.png")


def _ordered(records):
    by = {(r["case"], r["strategy"]): r for r in records}
    keys = [(c, s) for c in CASES for s in SIZES]
    if len(records) != len(keys) or set(by) != set(keys):
        raise ValueError("Expected one result per case and strategy")
    if len({_device(r) for r in records}) != 1 or _device(records[0]) is None:
        raise ValueError("The comparisons must use the same GPU model")
    for case, strategy in keys:
        r, ref = by[case, strategy], by[case, "q4"]
        if r["candidate_size"] != SIZES[strategy]:
            raise ValueError(f"Candidate count inconsistent with {strategy}")
        if r["rank_cap"] != 200 or r["peak_rank"] > 200:
            raise ValueError("Unexpected TT rank cap or output rank")
        for k in ("operator_hash", "rhs_hash"):
            if r["problem"][k] != ref["problem"][k]:
                raise ValueError(f"Problem changed in {case}: {k}")
        if not 0 <= r["selector_seconds"] <= r["online"]:
            raise ValueError("Invalid selector time")
        tr = r["trace"]
        if (tr[0]["step"], tr[0]["seconds"], tr[0]["residual"]) != (0, 0, 1):
            raise ValueError("Unaligned starting point")
        for field in ("step", "seconds", "residual"):
            data = np.array([t[field] for t in tr], dtype=float)
            if not np.isfinite(data).all() or (field == "residual" and np.any(data <= 0)):
                raise ValueError(f"Cannot plot {field} for {case} {strategy}")
            if field != "residual" and np.any(np.diff(data) <= 0):
                raise ValueError(f"Nonincreasing {field} for {case} {strategy}")
    return {c: {s: by[c, s] for s in SIZES} for c in CASES}


def _row(r, ref):
    row = _summary(r)
    ids = r["stats"]["selected_indices"]
    both = sum(j - 1 in ix and j - 2 in ix for j, ix in enumerate(ids, 1) if j >= 5)
    row.update(candidate_size=r["candidate_size"], q=4,
               basis_round_s=r["stats"]["local_round_stats"]["seconds"],
               solution_round_s=r["stats"]["final_round_stats"]["seconds"],
               first_iterate_at_cap=next((t["step"] for t in r["trace"] if t.get("solution_rank")==r["rank_cap"]),None),
               iterates_at_cap=sum(t.get("solution_rank")==r["rank_cap"] for t in r["trace"]),
               selector_seconds=r["selector_seconds"],
               selector_pct=100*r["selector_seconds"]/r["online"],
               selected_both_recent_after4=both, selections_after4=max(0, len(ids)-4),
               solve_seconds_vs_all=r["online"]/ref["online"],
               final_residual_vs_all=r["residual"]/ref["residual"],
               peak_basis_vs_all=r["peak_basis_bytes"]/ref["peak_basis_bytes"])
    for power in (2, 3, 4, 5, 6, 7, 8):
        hit = next((t for t in r["trace"] if t["residual"] <= 10.**(-power)), {})
        row[f"first_1e-{power}_step"] = hit.get("step")
        row[f"first_1e-{power}_seconds"] = hit.get("seconds")
    return row


def _save(fig, root, stem):
    for suffix in ("pdf", "png"):
        fig.savefig(root / f"{stem}.{suffix}", dpi=240, facecolor="white")
    plt.close(fig)


def _curve(ax, run, field, offset):
    # Put each method's symbols on different measured checkpoints. Draw them
    # separately above all four lines so that overlap does not hide symbols.
    x = np.array([t[field] for t in run["trace"]])
    y = np.array([t["residual"] for t in run["trace"]])
    color, style, marker = STYLE[run["strategy"]]
    ax.plot(x, y, color=color, lw=1.48, ls=style, zorder=3)
    ix = np.arange(2 + offset, len(y), 5)
    ax.plot(x[ix], y[ix], color=color, ls="none", marker=marker, ms=4.7,
            mfc="white", mew=1.04, zorder=6)


def _convergence(groups, root):
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), dpi=120)
        fig.subplots_adjust(left=.088, right=.978, top=.851, bottom=.09,
                            wspace=.198, hspace=.345)
        for col, (case, group) in enumerate(groups.items()):
            axes[0, col].set_title(f"({'ab'[col]}) {CASES[case][0]}", fontsize=12.25, pad=8)
            tr = [t for r in group.values() for t in r["trace"]]
            y = [t["residual"] for t in tr]
            # Keep the vertical scale fixed within a case. Shorter plateaus can
            # then be inspected without adding eight empty decades below them.
            low, high = math.log10(min(y)), math.log10(max(y))
            pad = max(.13, .055*(high-low))
            low, high = low-pad, high+pad
            powers = range(math.floor(low), math.ceil(high)+1)
            stride = 2 if high-low > 6.5 else 1
            for row, field in enumerate(("step", "seconds")):
                ax = axes[row, col]
                xmax = max(t[field] for t in tr)
                ax.set_xlim(-.019*xmax, 1.033*xmax)
                ax.set_ylim(10**low, 10**high)
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(FixedLocator([10.**k for k in powers if k % stride == 0]))
                ax.yaxis.set_major_formatter(LogFormatterMathtext())
                minor = ([10.**k for k in powers if k % stride] if stride == 2 else
                         [m*10.**k for k in powers for m in (2, 5)])
                ax.yaxis.set_minor_locator(FixedLocator(minor))
                ax.yaxis.set_minor_formatter(NullFormatter())
                ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=xmax >= 5, steps=[1, 2, 2.5, 5, 10]))
                ax.set_xlabel("Iteration" if row == 0 else "Cumulative solve time (s)", labelpad=4)
                if col == 0:
                    ax.set_ylabel("True relative transformed residual", labelpad=5)
                ax.grid(axis="y", color=".83", ls=":", lw=.6)
                for n, run in enumerate(group.values()):
                    _curve(ax, run, field, n)
                ax.plot(0, 1, "o", ms=3.2, color=STYLE["q4"][0], zorder=7)
                if case=="overflow" and all(r["steps"]==300 for r in group.values()):
                    zoom=ax.inset_axes([.255,.415,.665,.47],zorder=9)
                    for n, run in enumerate(group.values()):
                        sample=[t for t in run["trace"] if t["step"]>=60]
                        color,style,marker=STYLE[run["strategy"]]
                        zoom.plot([t[field] for t in sample],[t["residual"] for t in sample],
                                  color=color,ls=style,marker=marker,markevery=(n+1,7),
                                  lw=1.15,ms=3.4,mew=.86,mfc="white")
                    zoom.set_title(r"Detail  ($\times 10^{-2}$)",fontsize=8.4,pad=3)
                    zoom.set_yticks([.013,.015,.017],["1.3","1.5","1.7"])
                    zoom.set_ylim(.0127,.01765)
                    zoom.set_xlim((55,305) if not row else (12,169))
                    zoom.set_xticks([60,120,180,240,300] if not row else [20,60,100,140,160])
                    zoom.tick_params(axis="both",labelsize=8,length=2.8,pad=2.5)
                    zoom.grid(axis="y",color=".83",ls=":",lw=.55)
                    for spine in zoom.spines.values():
                        spine.set_linewidth(.65)
        handles = [Line2D([], [], color=color, ls=ls, lw=1.48, marker=marker, ms=4.8,
                          mew=1.04, mfc="white", label=LABEL[s]) for s, (color, ls, marker) in STYLE.items()]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .99), ncol=4,
                   frameon=False, fontsize=11.2, columnspacing=2.15, handlelength=3.2)
        _save(fig, root, "convergence")


def _diagnostics(summary, root):
    metrics = [("selector_seconds", 1000, "Column selection (ms)", ".1f"),
               ("online_s", 1, "Solve time (s)", ".2f"),
               ("basis_MiB", 1, "Peak basis storage (MiB)", ".1f")]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(3, 2, figsize=(10.5, 7.4), dpi=120)
        fig.subplots_adjust(left=.123, right=.977, top=.919, bottom=.085,
                            wspace=.35, hspace=.61)
        for col, case in enumerate(CASES):
            axes[0, col].set_title(f"({'ab'[col]}) {CASES[case][0]}", fontsize=12.25, pad=10)
            for row, (key, scale, label, fmt) in enumerate(metrics):
                ax = axes[row, col]
                xmax = max(r[key] for r in summary)*scale or 1.
                for i, r in enumerate(r for r in summary if r["case"] == case):
                    value = r[key]*scale
                    ax.barh(i, value, height=.49, color=STYLE[r["strategy"]][0], zorder=3)
                    ax.annotate(format(value, fmt), (value, i), xytext=(5, 0),
                                textcoords="offset points", va="center", fontsize=9.5)
                ax.set_yticks(range(4), labels=list(LABEL.values()))
                ax.set_xlim(0., xmax*1.245)
                ax.set_ylim(3.6, -.6)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
                ax.grid(axis="x", color=".82", ls=":", lw=.6)
                ax.spines[["right", "top"]].set_visible(False)
                ax.tick_params(axis="y", length=0, pad=6)
                ax.tick_params(axis="x", direction="out", labelsize=9.5)
                ax.set_xlabel(label, labelpad=3.5)
        _save(fig, root, "diagnostics")


def _notes(runs, rows):
    name = {"q4": "全部列", **{s: f"$p={p}$" for s,p in SIZES.items() if p}}
    lines = [
        "# TT-sDGMRES 中辅助草图的列采样实验", "",
        f"每个算例有 $12^7=35\\,831\\,808$ 个状态。八组实验均在同一张 {_device(runs[0])} 上各运行一次，采用双精度、零初值，不重启。", "",
        r"两张固定的 TTStack 草图各有 480 行，块秩为 8。辅助草图 $\Theta$ 用于选取正交化方向，主草图 $S$ 用于求解系数。", "",
        r"第 $j$ 步，基线用增量 QR 维护 $\Theta V_j$ 的全部列。列采样方案保留最近两列，再从其余历史列中均匀无放回抽样，共保留 $\min(j,p)$ 列。"
        r"当 $j\le p$ 时使用全部列。同一步的 8、16、32 列候选集按索引嵌套。各方案在候选列上解辅助最小二乘问题，按系数绝对值选出至多 4 个方向。"
        r"最近两列进入候选集后也要参加筛选。主草图最小二乘问题仍使用全部已生成的基向量。", "",
        r"构基和解重构均用历史秩预测的随机化 TT 截断，马尔可夫链和溢出排队模型的截断容差分别为 $10^{-8}$、$10^{-6}$。"
        r"每个内部秩上限为 200，达到上限时即使局部误差检验未通过，也保留 200 个方向继续迭代。", "",
        r"真实相对变换残差 $\|A(b-Ax_k)\|_2/\|Ab\|_2$ 与草图相对残差均不超过 $10^{-8}$ 时判为收敛。每组最多 300 步或 1000 秒净求解时间。", "",
        "## 收敛情况", "",
        "上排横轴为迭代步数，下排为累计净求解时间。同一模型的两幅主图共用纵轴范围。右列插图用线性纵轴放大第 60 至 300 步的残差。曲线由实测检查点连成，符号交错放置。", "",
        "![真实相对变换残差](convergence.png)", "",
        "|模型|候选列|步数|净时间（秒）|终值真实残差|最低实测残差（步数）|终值草图残差|停止原因|",
        "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f"|{CASES[r['case']][1]}|{name[r['strategy']]}|{r['directions']}|{r['online_s']:.3f}|"
                     f"{r['residual']:.4e}|{r['best_residual']:.4e}（{r['best_step']}）|"
                     f"{r['sketch']:.4e}|{STATUS.get(r['status'], r['status'])}|")
    lines.extend(["", "## 选列开销与存储", "",
                  "净求解时间包括初始化、选列、草图映射、正交化、截断、解重构与必要的停止检验。预热、额外诊断与独立终值复核另计。"
                  "选列时间包含辅助小问题的缓存维护、增量 QR 或采样、系数求解与筛选，不含 TTStack 映射和 TT 运算。"
                  "基存储只统计保留的 Krylov 基，峰值显存按求解器记录的已分配字节数计算。", "",
                  "![选列时间、净时间与基存储](diagnostics.png)", "",
                  "|模型|候选列|选列（毫秒）|占净时间|基存储（MiB）|峰值显存（GiB）|构基强制截断次数|重构强制截断次数|",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in rows:
        lines.append(f"|{CASES[r['case']][1]}|{name[r['strategy']]}|{r['selector_seconds']*1000:.2f}|"
                     f"{r['selector_pct']:.3f}%|{r['basis_MiB']:.2f}|{r['allocated_GiB']:.3f}|"
                     f"{r['basis_forced_calls']}|{r['solution_forced_calls']}|")
    lines.extend(["", "一次 TT-round 即使在多个展开位置触发强制截断，也只计一次。", "",
                  "## 截断耗时和解的秩", "",
                  "下表列出 TT-round 函数自身的累计计时。GPU 操作可能异步执行，这两列不能分解全部 GPU 时间。"
                  "秩达到上限的次数按重构解的检查点计数，包含局部误差检验通过的情况。", "",
                  "|模型|候选列|构基截断（秒）|重构截断（秒）|解的秩首次达到 200 的步数|解的秩达到 200 的次数|",
                  "|---|---|---:|---:|---:|---:|"])
    for r in rows:
        lines.append(f"|{CASES[r['case']][1]}|{name[r['strategy']]}|{r['basis_round_s']:.3f}|"
                     f"{r['solution_round_s']:.3f}|{r['first_iterate_at_cap'] or '—'}|{r['iterates_at_cap']}|")
    lines.extend(["","## 数据说明", "",
                  "问题种子为 20261121，求解种子为 20261114。右侧列采样使用种子 20261214 与步数生成随机排列。原始记录中的列索引从 0 开始，候选索引为 null 时表示使用当步所有列。", "",
                  f"共保存 {sum(len(r['trace']) for r in runs)} 个检查点。用完整向量独立复算终值真实残差，"
                  f"与 TT 计算结果的最大绝对差为 {max(abs(r['residual']-r['dense_check']) for r in runs):.3e}。", "",
                  "汇总表中 candidate_size 为 0 表示使用全部列。以 first_ 开头的残差阈值字段记录首次实测达标的步数和时间，空白表示未观察到达标。"
                  "后缀为 _vs_all 的比值以同一模型的全列结果为分母。终值精度可能不同，净时间之比只比较本次运行。", "",
                  "[汇总表](summary.csv) · [检查点](trace.csv) · [原始记录](records.json) · "
                  "[收敛图](convergence.pdf) · [诊断图](diagnostics.pdf)"])
    return "\n".join(lines)+"\n"


def report(records, root):
    """Write the eight-run report and return rows in case/strategy order."""
    groups = _ordered(records)
    runs = [r for group in groups.values() for r in group.values()]
    rows = [_row(r, groups[r["case"]]["q4"]) for r in runs]
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    (root/"records.json").write_text(json.dumps(runs, allow_nan=False, indent=2), encoding="utf8")
    _csv(root, "summary.csv", rows)
    _csv(root, "trace.csv", [{"case": r["case"], "strategy": r["strategy"],
                             "candidate_size": r["candidate_size"], **t} for r in runs for t in r["trace"]])
    _convergence(groups, root)
    _diagnostics(rows, root)
    (root/"README.md").write_text(_notes(runs, rows), encoding="utf8")
    with zipfile.ZipFile(root/"chain_twosided.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for filename in FILES:
            archive.write(root/filename, filename)
    return rows
