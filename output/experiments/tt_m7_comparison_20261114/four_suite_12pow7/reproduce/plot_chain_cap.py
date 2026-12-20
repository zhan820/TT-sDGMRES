"""Export the four 12^7 rank-limited runs. Reads saved data only."""
import csv
import json
import math
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter
import numpy as np


REFERENCE = (Path(__file__).resolve().parents[2] / "output" / "experiments" /
             "tt_m7_comparison_20261114" / "chains_four" / "manifest.json")
CASES = {"markov": ("Interacting Markov chain", "相互作用马尔可夫链"),
         "overflow": ("Overflow queue", "溢出排队模型")}
STYLE = {
    "q4": (r"$q=4$, cap 200", "#175ca1", "-", "^"),
    "recent1": (r"$\ell=1$, cap 200", "#b4451d", (0, (5, 2, 1, 2)), "D"),
    "prior": (r"$q=4$, cap 512 (a) / 1728 (b)", "#41464b", (0, (3, 2)), "o")}
NAME = {"q4": "$q=4$", "recent1": r"$\ell=1$"}
STATUS = {"iteration_limit": "步数上限", "time_limit": "时间上限", "converged": "收敛",
          "basis_breakdown": "构基中断", "tolerance_missed": "复核未达标",
          "rank_cap": "秩上限", "gpu_memory_limit": "显存上限"}
RC = {"font.family": "serif", "mathtext.fontset": "stix", "font.size": 10.3,
      "xtick.direction": "in", "ytick.direction": "in", "axes.linewidth": .8,
      "path.simplify": False, "pdf.fonttype": 42}


def _device(r):
    return r.get("device_name") or r.get("env", {}).get("gpu") or r.get("gpu")


def _get_reference(groups):
    refs = {r["case"]: r for r in json.loads(REFERENCE.read_bytes())["runs"]
            if r["method"] == "tt_sdgmres"}
    for case, group in groups.items():
        old = refs[case]
        for r in group.values():
            for key in ("operator_hash", "rhs_hash"):
                if key in r.get("problem", {}) and old["problem"][key] != r["problem"][key]:
                    raise ValueError(f"{case} {key} differs from the historical comparison")
    return refs


def _line(ax, r, key, xkey="step", ykey="residual"):
    _, color, style, sym = STYLE[key]
    points = [(t[xkey], t[ykey]) for t in r["trace"] if ykey in t]
    if not points:
        return
    x, y = np.array(points, float).T
    if ykey == "residual" and (np.any(y <= 0.) or not np.all(np.isfinite(y))):
        raise ValueError("Logarithmic axes require finite positive residuals")
    if np.any(np.diff(x) <= 0):
        raise ValueError("Step and time must increase")
    # Stagger symbols along the actual sampled trajectories.
    target = np.arange({"q4": .10, "recent1": .17, "prior": .24}[key], .91, .215)
    mark = sorted({int(np.argmin(abs(x-f*x[-1]))) for f in target} | {len(x)-1})
    ax.plot(x, y, color=color, ls=style, lw=1.4, marker=sym, ms=4.35,
            mew=.98, mfc="white", markevery=mark, clip_on=True,
            zorder={"q4": 2, "recent1": 3, "prior": 4}[key])


def _figure(groups, refs, root, diagnostic):
    runs = [r for g in groups.values() for r in g.values()]
    allruns = runs + list(refs.values())
    end = max(r["steps"] for r in allruns)
    vals = [t["residual"] for r in allruns for t in r["trace"]]
    lo, hi = min(2.7e-9, .55*min(vals)), max(2.1, 1.5*max(vals))
    ticks = range(math.floor(math.log10(lo)), math.ceil(math.log10(hi))+1)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.25), dpi=120)
        fig.subplots_adjust(left=.086, right=.982, top=.853, bottom=.087, hspace=.35, wspace=.195)
        for j, (case, group) in enumerate(groups.items()):
            axes[0,j].set_title(f"({'ab'[j]}) {CASES[case][0]}", fontsize=12.1, pad=8)
            for i, ax in enumerate(axes[:,j]):
                xkey = "seconds" if i and not diagnostic else "step"
                ykey = ("rank", "solution_rank")[i] if diagnostic else "residual"
                xmax = end if xkey == "step" else max(r["trace"][-1]["seconds"] for r in group.values())
                xmax = max(xmax, .05)
                ax.set_xlim(-.018*xmax, 1.036*xmax)
                ax.set_xlabel("Iteration" if xkey == "step" else "Cumulative solve time (s)", labelpad=4)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=xmax>=5, steps=[1, 2, 2.5, 5, 10]))
                if diagnostic:
                    ylabel = "TT rank of the iterate" if i else "Peak basis TT rank"
                    ax.set_ylim(-6, 217)
                    ax.yaxis.set_major_locator(FixedLocator([0,50,100,150,200]))
                    ax.axhline(200, color=".42", lw=.85, ls=":")
                else:
                    ylabel = "True relative transformed residual"
                    ax.set_yscale("log")
                    ax.set_ylim(lo, hi)
                    ax.yaxis.set_major_locator(FixedLocator([10.**k for k in ticks if k%2==0]))
                    ax.yaxis.set_minor_locator(FixedLocator([10.**k for k in ticks if k%2]))
                    ax.yaxis.set_minor_formatter(NullFormatter())
                    ax.axhline(1e-8, color=".38", lw=.9, ls=(0,(1.4,2)))
                    if not i:
                        _line(ax, refs[case], "prior")
                for strategy, r in group.items():
                    _line(ax, r, strategy, xkey, ykey)
                if not diagnostic:
                    ax.plot([0], [1], "o", color="#1d2126", ms=3.4, zorder=5)
                if not j:
                    ax.set_ylabel(ylabel, labelpad=5)
                ax.grid(axis="y", color=".855", ls=":", lw=.6)
        handles = [Line2D([], [], color=col, ls=style, marker=sym, lw=1.45, mfc="white",
                          ms=4.4, label=label) for key,(label,col,style,sym) in STYLE.items()
                   if not diagnostic or key != "prior"]
        if not diagnostic:
            handles.append(Line2D([], [], color=".38", lw=.9, ls=(0,(1.4,2)),
                                  label=r"Tolerance $10^{-8}$"))
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
                   handlelength=3, columnspacing=2, fontsize=10.6, bbox_to_anchor=(.5,.99))
        for ext in ("pdf", "png"):
            fig.savefig(root/(("rank" if diagnostic else "convergence")+"."+ext), dpi=220)
        plt.close(fig)


def _csv(root, name, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (root/name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _summary(r):
    stats, cfg = r["stats"], r.get("config", {})
    best = min(r["trace"], key=lambda t:t["residual"])
    row = dict(case=r["case"], method=r["method"], strategy=r["strategy"], gpu=_device(r),
               rank_cap=r.get("rank_cap", cfg.get("rank_cap",200)),
               round_eps=r.get("round_eps",r.get("basis_eps",cfg.get("round_eps"))),
               solution_eps=r.get("solution_eps", cfg.get("solution_eps")),
               status=r["status"], directions=r["steps"], attempted=stats.get("attempted_iterations"),
               online_s=r["online"], extra_s=r.get("extra"), wall_s=r.get("wall"),
               verify_s=r.get("verification_seconds"), residual=r["residual"],
               verified=r.get("dense_check"), sketch=r.get("sketch_residual"),
               best_step=best["step"], best_residual=best["residual"], peak_rank=r["peak_rank"],
               solution_rank=r["trace"][-1].get("solution_rank"), basis_MiB=r["peak_basis_bytes"]/2**20,
               ls_rank=r["trace"][-1].get("ls_rank"), sv_ratio=r["trace"][-1].get("sv_ratio"),
               allocated_GiB=r.get("peak_allocated_bytes",0)/2**30,
               first_observed_basis_force=next((t["step"] for t in r["trace"] if t.get("forced_splits",0)), None),
               max_arnoldi_relative_defect=stats.get("max_arnoldi_relative_defect"))
    for phase, name in (("basis","local_round_stats"), ("solution","final_round_stats")):
        info=stats[name]
        for key in ("calls", "at_limit_calls", "at_limit_splits", "forced_calls", "forced_splits", "max_forced_ratio", "first_forced_call",
                    "max_output_rank", "basis_expansions", "gaussian_columns", "failures"):
            row[phase+"_"+key]=info.get(key)
        for bond in range(1,7):
            row[f"{phase}_forced_bond_{bond}"]=info.get("forced_by_split",{}).get(str(bond),0)
    return row


def _notes(runs, summary, refs):
    msg = [
        "# TT-sDGMRES 强制限秩实验", "",
        f"两个算例均有 $12^7=35\\,831\\,808$ 个状态。四组均使用 {_device(runs[0])}，各运行一次。"
        "双精度，零初值，不重启。", "",
        r"使用历史秩预测 KRP 截断。每个展开位置最多保留 200 个方向。达到上限后若局部检验仍未通过，保留当前近似并继续。"
        r"马尔可夫链和溢出排队模型的截断容差分别为 $10^{-8}$ 和 $10^{-6}$。", "",
        r"原策略 $q=4$ 用辅助草图选取至多四个历史方向，按辅助草图范数归一化。短窗口 $\ell=1$ 只对最近一个基向量正交化，采用 Frobenius 内积和范数。"
        r"两者均用全部历史方向求解草图最小二乘问题。主草图为固定的 TTStack，行数为 480，块秩为 8。", "",
        r"当真实相对变换残差 $\|A(b-Ax_k)\|_2/\|Ab\|_2$ 和草图残差均不超过 $10^{-8}$ 时判定收敛。"
        r"每组最多 300 步或 1000 秒净求解时间。计时包含必要的停止检验，额外诊断与终值复核单列。", "",
        "![迭代步数与净时间上的真实残差](convergence.png)", "",
        "## 限秩结果", "",
        "|模型|策略|步数|净时间（秒）|终值残差|最低实测残差（步数）|基峰值秩|解峰值秩|基存储（MiB）|停止原因|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in summary:
        msg.append(f"|{CASES[r['case']][1]}|{NAME[r['strategy']]}|{r['directions']}|{r['online_s']:.3f}|"
                   f"{r['residual']:.4e}|{r['best_residual']:.4e}（{r['best_step']}）|{r['basis_max_output_rank']}|"
                   f"{r['solution_max_output_rank']}|{r['basis_MiB']:.2f}|"
                   f"{STATUS.get(r['status'],r['status'])}|")
    msg.extend(["", "## 强制截断", "",
                "下表分别统计发生强制截断的 TT-round 调用次数和展开位置数。一次调用可能在多个位置触发限秩。"
                "单纯达到 200 且局部检验通过时，不计入强制截断。", "",
                "|模型|策略|构基强制调用 / 总调用|构基强制位置数|解重构强制调用 / 总调用|解重构强制位置数|",
                "|---|---|---:|---:|---:|---:|"])
    for r in summary:
        msg.append(f"|{CASES[r['case']][1]}|{NAME[r['strategy']]}|{r['basis_forced_calls']} / {r['basis_calls']}|"
                   f"{r['basis_forced_splits']}|{r['solution_forced_calls']} / {r['solution_calls']}|"
                   f"{r['solution_forced_splits']}|")
    msg.extend(["", "summary.csv 的 forced_bond_1 至 forced_bond_6 分别记录六个展开位置的强制截断次数。"
                "max_forced_ratio 表示触发限秩时局部随机误差估计与检验阈值之比的最大值。"
                "这些字段按构基（basis）和解重构（solution）分别统计。",
                "", "上排显示截至各检查点的基向量最大 TT 秩，下排显示本次重构得到的近似解的最大 TT 秩。"
                "秩上限只约束截断后保留的张量。基存储只计所有已保存的基向量，不含算子和临时张量。", "",
                "![基向量峰值秩和近似解的秩](rank.png)", "",
                "## 七维历史对照", "",
                "收敛图上排的灰色虚线来自原七维实验 chains_four，按迭代步数连接实测点。"
                "历史实验达到秩上限且检验失败时会停止，下排时间图只使用本轮数据。", "",
                "|模型|原策略|GPU|原秩上限|峰值秩|最后实测步|最后实测残差|停止原因|",
                "|---|---|---|---:|---:|---:|---:|---|"])
    for c in CASES:
        r = refs[c]
        msg.append(f"|{CASES[c][1]}|$q=4$|{_device(r)}|{r['rank_cap']}|{r['peak_rank']}|"
                   f"{r['trace'][-1]['step']}|{r['trace'][-1]['residual']:.4e}|{STATUS.get(r['status'],r['status'])}|")
    msg.extend(["", "原溢出排队实验因达到时间上限停止，最后一个完整的残差检查点在第 130 步。", "",
                "### 在相同迭代步数下比较秩上限", "",
                "各行均采用 $q=4$，左侧为原实验，右侧为限秩 200 的实验。两次使用相同的算子、右端项和随机种子。"
                "表中时间为到达同一步的累计净时间，两次的残差水平不同。", "",
                "|模型|步数|秩上限|净时间（秒）|基存储（MiB）|真实相对变换残差|残差比（本轮 / 原实验）|",
                "|---|---:|---:|---:|---:|---:|---:|"])
    for case, old in refs.items():
        now=next(r for r in runs if r["case"]==case and r["strategy"]=="q4")
        assert old["seed"]==now["seed"] and old["round_eps"]==now["round_eps"]
        prev={t["step"]:t for t in old["trace"]}
        curr={t["step"]:t for t in now["trace"]}
        step=max(prev.keys() & curr.keys())
        x,y=prev[step],curr[step]
        msg.append(f"|{CASES[case][1]}|{step}|{old['rank_cap']} → 200|{x['seconds']:.2f} → {y['seconds']:.2f}|"
                   f"{x['basis_bytes']/2**20:.1f} → {y['basis_bytes']/2**20:.1f}|"
                   f"{x['residual']:.4e} → {y['residual']:.4e}|{y['residual']/x['residual']:.2f}|")
    msg.extend(["",
                "## 数据核对", "",
                f"本轮共记录 {sum(len(r['trace']) for r in runs)} 个检查点。"
                f"终值残差与完整向量独立复算的最大绝对差为 {max(abs(r['residual']-r['dense_check']) for r in runs):.3e}。", "",
                "[汇总](summary.csv) · [本轮轨迹](trace.csv) · [历史轨迹](reference.csv) · "
                "[原始记录](records.json) · [收敛图](convergence.pdf) · [限秩图](rank.pdf)"])
    return "\n".join(msg)+"\n"


def report(records, root):
    """Create the local figures, tables and self-contained ZIP from saved records."""
    root=Path(root)
    by={(r["case"],r["strategy"]):r for r in records}
    if len(records)!=4 or set(by)!={(c,s) for c in CASES for s in NAME}:
        raise ValueError("Expected both TT strategies for both seven-mode cases")
    if len({_device(r) for r in records})!=1 or any(r["peak_rank"]>200 for r in records):
        raise ValueError("GPU or TT rank inconsistent with the rank-200 comparison")
    groups = {c:{s:by[c,s] for s in NAME} for c in CASES}
    runs = [r for g in groups.values() for r in g.values()]
    refs = _get_reference(groups)
    root.mkdir(exist_ok=True,parents=True)
    summary = [_summary(r) for r in runs]
    _csv(root, "summary.csv", summary)
    _csv(root, "trace.csv", [{**t,"case":r["case"],"strategy":r["strategy"]} for r in runs for t in r["trace"]])
    _csv(root, "reference.csv", [dict(case=c, strategy="q4", rank_cap=r["rank_cap"], gpu=_device(r),
         status=r["status"], **t) for c,r in refs.items() for t in r["trace"]])
    (root/"records.json").write_text(json.dumps(records,allow_nan=False,indent=2), encoding="utf8")
    _figure(groups, refs, root, False)
    _figure(groups, refs, root, True)
    (root/"README.md").write_text(_notes(runs,summary,refs),encoding="utf8")
    with zipfile.ZipFile(root/"chain_cap.zip","w",zipfile.ZIP_DEFLATED) as z:
        for fn in ("README.md","records.json","summary.csv","trace.csv","reference.csv",
                   "convergence.png","convergence.pdf","rank.png","rank.pdf"):
            z.write(root/fn, fn)
    return summary
