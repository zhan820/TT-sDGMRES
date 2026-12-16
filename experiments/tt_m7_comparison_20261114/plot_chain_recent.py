"""Offline export for the paired q=4 / last-vector experiment."""
import csv
import json
import math
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter, NullLocator
import numpy as np

CASES = {
    "markov": ("Interacting Markov chain", "相互作用马尔可夫链"),
    "overflow": ("Overflow queue", "溢出排队模型"),
}
STYLES = {
    ("sdgmres", "q4"): ("sDGMRES", r"$q=4$", "#20252c", "-", "o"),
    ("sdgmres", "recent1"): ("sDGMRES", r"$\ell=1$", "#107353", (0, (5, 2.5)), "s"),
    ("predictive", "q4"): ("TT-sDGMRES", r"$q=4$", "#175cb0", (0, (6, 2, 1.5, 2)), "^"),
    ("predictive", "recent1"): ("TT-sDGMRES", r"$\ell=1$", "#b44319", (0, (2, 1.8)), "D"),
}
STATUS = {"converged": "收敛", "iteration_limit": "步数上限", "time_limit": "时间上限",
          "basis_breakdown": "构基中断", "rank_cap": "秩上限", "tolerance_missed": "复核未达标",
          "gpu_memory_limit": "显存上限"}
TARGETS = [10. ** -k for k in range(2, 9)]


def _xy(r, key):
    tr = r["trace"]
    xs = np.array([t[key] for t in tr], dtype=float)
    ys = np.array([t["residual"] for t in tr], dtype=float)
    if not (tr[0]["step"] == 0 and ys[0] == 1 and tr[-1]["step"] == r["steps"]
            and np.all(np.isfinite(ys)) and np.all(ys > 0) and np.all(np.diff(xs) > 0)):
        raise ValueError(f"Invalid trace: {r['case']}, {r['method']}, {r['strategy']}")
    xs[0] = 0.
    return xs, ys


def _lines(ax, group, key, inset=False):
    # Stagger symbols at observed points to separate overlapping trajectories.
    markers = []
    for j, (pair, (_, _, color, style, sym)) in enumerate(STYLES.items()):
        x, y = _xy(group[pair], key)
        ax.plot(x, y, color=color, lw=1.02 if inset else 1.48, ls=style)
        visible = np.flatnonzero((x > 0) & (x <= ax.get_xlim()[1]))
        if not len(visible):
            continue
        pos = ax.transData.transform(np.column_stack((x, y)))
        order = [len(x)-1] if x[-1] <= ax.get_xlim()[1] else []
        for frac in np.linspace(.14, .78, 3 if inset else 4):
            target = (frac+(j-1.5)*.047)*x[visible[-1]]
            order.append(visible[np.argmin(abs(x[visible]-target))])
        chosen = []
        for i in order:
            if any(np.linalg.norm(pos[i]-p) < (9 if inset else 13) for p in markers):
                continue
            if any(np.linalg.norm(pos[i]-pos[k]) < (17 if inset else 30) for k in chosen):
                continue
            chosen.append(i)
            markers.append(pos[i])
        ax.plot(x[chosen], y[chosen], ls="none", marker=sym, mfc="white", color=color,
                ms=3.1 if inset else 4.4, mew=.8 if inset else 1., zorder=5)
    ax.plot([0.], [1.], "o", color="#20252c", ms=2.7 if inset else 3.5, zorder=6)


def _zoom(ax, group, end):
    """Choose an empty region using the actual lines in normalized coordinates."""
    x0, x1 = ax.get_xlim()
    lo, hi = np.log10(ax.get_ylim())
    spaces = [(.12, .99)]
    for r in group.values():
        x, y = _xy(r, "seconds")
        u = (x-x0)/(x1-x0)
        v = (np.log10(y)-lo)/(hi-lo)
        if u[-1] >= .637:
            heights = [np.interp(.637, u, v), *v[u >= .637]]
            spaces = [(a,b) for l,h in spaces for a,b in
                      [(l,min(h,min(heights))), (max(l,max(heights)),h)] if b-a > .36]
    if not spaces:
        return
    l,h = max(spaces, key=lambda p:p[1]-p[0])
    height = min(.32, h-l-.12)
    zoom = ax.inset_axes([.71, h-.07-height, .26, height])
    zoom.set_yscale("log")
    zoom.set_xlim(-.025*end, end)
    zoom.set_ylim(ax.get_ylim())
    zoom.yaxis.set_major_locator(FixedLocator([1, 1e-4, 1e-8]))
    zoom.yaxis.set_minor_locator(NullLocator())
    zoom.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    zoom.tick_params(labelsize=7.25, width=.5, length=2, pad=1.5)
    zoom.set_title(f"First {end:g} s", fontsize=8, pad=2)
    for spine in zoom.spines.values():
        spine.set_linewidth(.6)
    _lines(zoom, group, "seconds", True)


def _figure(groups, root):
    runs = [r for g in groups.values() for r in g.values()]
    vals = [t["residual"] for r in runs for t in r["trace"]]
    ymin, ymax = min(2.4e-9, min(vals)*.55), max(2.1, max(vals)*1.5)
    low = math.floor(math.log10(ymin))
    high = math.ceil(math.log10(ymax))
    major = [10.**k for k in range(low, high+1) if k % 2 == 0]
    minor = [10.**k for k in range(low, high+1) if k % 2]
    max_step = max(1, max(r["steps"] for r in runs))
    zoom_end = math.ceil(1.1*max(r["trace"][-1]["seconds"] for r in runs if r["method"]=="sdgmres"))
    with plt.rc_context({"font.family":"serif", "font.size":10.3, "mathtext.fontset":"stix",
                         "pdf.fonttype":42, "axes.linewidth":.8, "xtick.direction":"in",
                         "ytick.direction":"in", "path.simplify":False}):
        fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.95), dpi=120)
        fig.subplots_adjust(left=.083, right=.984, top=.854, bottom=.082, hspace=.31, wspace=.18)
        for col, (case, group) in enumerate(groups.items()):
            axes[0,col].set_title(f"({'ab'[col]}) {CASES[case][0]}", fontsize=12.3, pad=8)
            for row, key in enumerate(("step", "seconds")):
                ax = axes[row,col]
                stop = max_step if not row else max(.01, max(r["trace"][-1][key] for r in group.values()))
                ax.set_yscale("log")
                ax.set_ylim(ymin, ymax)
                ax.set_xlim(-.018*stop, 1.035*stop)
                ax.yaxis.set_major_locator(FixedLocator(major))
                ax.yaxis.set_minor_locator(FixedLocator(minor))
                ax.yaxis.set_minor_formatter(NullFormatter())
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=stop>=5, steps=[1,2,2.5,5,10]))
                ax.grid(which="major", axis="y", color=".87", ls=":", lw=.6)
                ax.axhline(1e-8, color=".37", ls=(0,(2,2)), lw=.85)
                if not col:
                    ax.set_ylabel("True relative transformed residual", labelpad=6)
                ax.set_xlabel("Cumulative solve time (s)" if row else "Iteration", labelpad=4)
                _lines(ax, group, key)
                if row and zoom_end and stop > 4*zoom_end:
                    _zoom(ax, group, zoom_end)
        handles = [Line2D([], [], color=c, lw=1.5, ls=l, marker=m, ms=4.4, mfc="white",
                          label=f"{name} ({q})") for name,q,c,l,m in STYLES.values()]
        handles.append(Line2D([], [], ls=(0,(2,2)), lw=.85, color=".37",
                              label=r"Tolerance $10^{-8}$"))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .998), ncol=3,
                   columnspacing=3.2, frameon=False, handlelength=3.1, fontsize=10.7)
        for ext in ("pdf", "png"):
            fig.savefig(root/f"convergence.{ext}", dpi=230)
        plt.close(fig)


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def _label(pair):
    method, window = STYLES[pair][:2]
    return f"{method}（{window}）"


def _summarize(records, root):
    summary, trace, hits = [], [], []
    for r in records:
        tags = {k:r[k] for k in ("case", "method", "strategy")}
        last = r["trace"][-1]
        best = min(r["trace"], key=lambda t:t["residual"])
        stats = r.get("stats", {})
        row = dict(**tags, device=r["device_name"], n=r["config"]["n"], d=r["config"]["d"],
                   basis_eps=r.get("basis_eps"), solution_eps=r.get("solution_eps"),
                   status=r["status"], directions=r["steps"], online_s=r["online"], extra_s=r["extra"],
                   verify_s=r.get("verification_seconds"), wall_s=r["wall"], residual=r["residual"],
                   sketch=r.get("sketch_residual"), verified=r["dense_check"], best_residual=best["residual"],
                   best_step=best["step"], before_round=last.get("before_round"),
                   round_impact=last.get("round_impact"), peak_rank=r.get("peak_rank") or None,
                   solution_rank=last.get("solution_rank"), basis_MiB=r["peak_basis_bytes"]/2**20,
                   max_arnoldi_relative_defect=last.get("max_arnoldi_relative_defect"))
        for name, k in [("basis", "local_round_stats"), ("solution", "final_round_stats")]:
            row["expansions_"+name] = stats.get(k, {}).get("basis_expansions")
        summary.append(row)
        trace.extend({**t, **tags} for t in r["trace"])
        for target in TARGETS:
            t = next((t for t in r["trace"] if t["residual"]<=target), {})
            hits.append(dict(**tags, target=target, step=t.get("step"), seconds=t.get("seconds"),
                             residual=t.get("residual")))
    for filename, data in (("summary",summary), ("trace",trace), ("first_observed",hits)):
        _write_csv(root/f"{filename}.csv", data)
    return summary, hits


def _notes(groups, summary, hits):
    allruns = [r for g in groups.values() for r in g.values()]
    one = allruns[0]
    cfg = one["config"]
    err = max(abs(r["residual"]-r["dense_check"]) for r in allruns)
    count = sum(len(r["trace"]) for r in allruns)
    lines = [
        "# 只对最近一个基向量正交化的效果", "",
        f"每个算例的规模为 {cfg['n']} 的 {cfg['d']} 次方，共 {cfg['n']**cfg['d']:,} 个未知量。"
        f"八组计算均使用 {one['device_name']}，每组一次。零初值，双精度，不重启。", "",
        "![真实相对变换残差随迭代步数和净求解时间的变化](convergence.png)", "",
        r"纵轴为真实相对变换残差 $\|A(b-Ax_k)\|_2/\|Ab\|_2$。只连接实测点，标记仅显示其中一部分。", "",
        "## 比较方式", "",
        r"- $q=4$ 按辅助最小二乘系数的绝对值选取至多四个历史方向，用辅助草图的范数归一化。$\ell=1$ 只对最近的基向量正交化，用原空间内积和范数，省去辅助草图。两者均用全部已生成的搜索方向求解草图最小二乘问题。",
        r"- 主草图为 480 行的正交 TTStack，块秩 8。模型种子 20261121，算法种子 20261114。每 10 步、草图残差达标或达到限制时检查真实残差。",
        r"- 两个 TT 版本均采用历史秩预测的随机化 TT-round。马尔可夫链的构基与解重构容差均为 $10^{-8}$，溢出排队均为 $10^{-6}$。",
        rf"- 真实残差和草图残差均不超过 $10^{{-8}}$ 时判定收敛。上限为 {cfg['maxit']} 步或 {cfg['seconds']:g} 秒净求解时间。",
        "- 净时间含初始化、构造草图、正交化、截断、解重构和必要的停止检验。额外诊断与终值复核单列，预热不计时。",
        "- 对比两种策略时，先看是否达到相同精度。未收敛的运行只报告截至停止时的耗时。", ""]
    for case, group in groups.items():
        lines.extend(["## "+CASES[case][1], "",
            "|方法|步数|净时间（秒）|终值残差|最低实测残差|峰值 TT 秩|基存储（MiB）|停止原因|",
            "|---|---:|---:|---:|---:|---:|---:|---|"])
        for row in summary:
            if row["case"] != case:
                continue
            pair = row["method"], row["strategy"]
            lines.append(f"|{_label(pair)}|{row['directions']}|{row['online_s']:.3f}|{row['residual']:.4e}|"
                         f"{row['best_residual']:.4e}|{row['peak_rank'] or '—'}|{row['basis_MiB']:.2f}|"
                         f"{STATUS.get(row['status'], row['status'])}|")
        lines.extend(["", "### 首次观测到指定精度的净时间（秒）", "",
                      "|方法|"+"|".join(f"$10^{{-{k}}}$" for k in range(2,9))+"|",
                      "|---|"+"---:|"*len(TARGETS)])
        for pair in group:
            vals = [h["seconds"] for h in hits if h["case"]==case and (h["method"],h["strategy"])==pair]
            lines.append("|"+_label(pair)+"|"+"|".join(f"{t:.4f}" if t is not None else "—" for t in vals)+"|")
        lines.extend(["", "仅按实测真实相对变换残差统计，不作插值。横线表示所有检查点均未达到该阈值。", ""])
    lines.extend(["## 正交化与小矩阵的数值秩", "",
        r"下表中的数值秩由最小二乘求解器 GELSD 返回，针对 $SA^2V_k$。TT 秩描述单个张量的存储结构。两者分别记录在 trace.csv 的 ls_rank 和 rank 列。", "",
        "|算例|方法|第 100 步数值秩|最后一步数值秩 / 列数|最后一步重构前残差|重构后残差|",
        "|---|---|---:|---:|---:|---:|"])
    for case, group in groups.items():
        for pair, rec in group.items():
            t=rec['trace'][-1]
            k100=next((v.get('ls_rank','—') for v in rec['trace'] if v['step']==100),'—')
            pre=t.get('before_round',t['residual'])
            lines.append(f"|{CASES[case][1]}|{_label(pair)}|{k100}|{t.get('ls_rank','—')} / {t['step']}|{pre:.4e}|{t['residual']:.4e}|")
    lines.extend(["",r"重构前的计算使用同一组已生成的基向量和同一组系数，直接在原空间求和。重构后使用实际保存的 TT 近似解。对全向量法，两者相同。", "",
        "## 核对记录", "",
        f"共 {count} 个检查点。各组终值与独立全向量复算的最大绝对差为 {err:.3e}。", "",
        "[汇总](summary.csv) · [实测序列](trace.csv) · [首次达到阈值](first_observed.csv) · "
        "[原始记录](records.json) · [矢量图](convergence.pdf)"])
    return "\n".join(lines)+"\n"


def report(records, root):
    """Write one self-contained report from eight saved runs. Return the summary rows."""
    root = Path(root)
    by = {(r["case"], r["method"], r["strategy"]):r for r in records}
    if len(by)!=8 or len(records)!=8 or len({r["device_name"] for r in records})!=1:
        raise ValueError("Expected eight distinct runs on a single GPU.")
    groups = {case:{pair:by[(case,*pair)] for pair in STYLES} for case in CASES}
    ordered = [r for g in groups.values() for r in g.values()]
    root.mkdir(parents=True, exist_ok=True)
    _figure(groups, root)
    summary, hits = _summarize(ordered, root)
    (root/"records.json").write_text(json.dumps(records, indent=2, allow_nan=False), encoding="utf8")
    (root/"README.md").write_text(_notes(groups, summary, hits), encoding="utf8")
    with zipfile.ZipFile(root/"chain_recent.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in ["summary.csv","trace.csv","first_observed.csv","records.json",
                     "README.md","convergence.pdf","convergence.png"]:
            z.write(root/name, name)
    return summary
