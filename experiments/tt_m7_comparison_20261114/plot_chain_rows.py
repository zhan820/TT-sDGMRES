"""Export the paired 480- and 100-row TTStack runs from saved Colab records."""

from pathlib import Path
import json
import math
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MaxNLocator, NullFormatter
import numpy as np

if __package__:
    from .plot_chain_cap import CASES, RC, STATUS, _csv, _device, _summary
else:
    from plot_chain_cap import CASES, RC, STATUS, _csv, _device, _summary


ROWS = {"base": (480, 480), "aux100": (480, 100), "both100": (100, 100)}
LABELS = {s: f"{m}/{a}" for s, (m, a) in ROWS.items()}
STYLE = {"base": ("#20252a", "-", "o"),
         "aux100": ("#166ca1", (0, (5.4, 2.2)), "s"),
         "both100": ("#b44414", (0, (4.5, 1.7, 1.3, 1.7)), "^")}
TIMING = ("main_map_s", "aux_map_s", "selector_s", "main_ls_s", "check_s")
FILES = ("README.md", "records.json", "trace.csv", "summary.csv",
         "convergence.pdf", "convergence.png", "diagnostics.pdf", "diagnostics.png")


def _groups(records):
    by = {(r["case"], r["strategy"]): r for r in records}
    keys = [(c,s) for c in CASES for s in ROWS]
    if len(records) != len(keys) or set(by) != set(keys):
        raise ValueError("Expected one paired record for each model and row configuration")
    if len({_device(r) for r in records}) != 1 or not _device(records[0]):
        raise ValueError("The paired runs must report the same GPU")
    for c,s in keys:
        r,ref = by[c,s], by[c,"base"]
        if (r["main_rows"], r["aux_rows"]) != ROWS[s]:
            raise ValueError(f"Unexpected row pair for {s}")
        for key in ("operator_hash","rhs_hash"):
            if r["problem"][key] != ref["problem"][key]:
                raise ValueError(f"{key} mismatch for {c}")
        if r["rank_cap"] != 200 or r["peak_rank"] > 200:
            raise ValueError("Wrong TT rank cap or output rank")
        t = r["trace"]
        if (t[0]["step"], t[0]["seconds"], t[0]["residual"]) != (0, 0, 1):
            raise ValueError(f"Unaligned initial point for {c} {s}")
        for key in ("step","seconds","residual","sketch_residual"):
            vals = np.array([a[key] for a in t])
            if not np.all(np.isfinite(vals)) or np.min(vals) < 0:
                raise ValueError(f"Invalid {key} for {c} {s}")
            if key in ("step","seconds") and np.any(np.diff(vals) <= 0):
                raise ValueError(f"Nonincreasing {key} for {c} {s}")
        if any(u["ls_rank"] > min(u["step"], r["main_rows"]) for u in t[1:]):
            raise ValueError("Invalid rank for the main least squares matrix")
    return {c: {s: by[c,s] for s in ROWS} for c in CASES}


def _miss(t, tol):
    return t["sketch_residual"] <= tol < t["residual"]


def _trace_fields(t, tol):
    return dict(map_s=t.get("main_map_s",0.)+t.get("aux_map_s",0.),
                ls_nullity=t["step"]-t.get("ls_rank",0), sketch_only_hit=int(_miss(t,tol)))


def _summaries(group):
    checkpoints = {s: {t["step"]: t for t in r["trace"]} for s,r in group.items()}
    common = set.intersection(*(set(d) for d in checkpoints.values()))
    early = max(k for k in common if k <= 90)
    if early == 0:
        raise ValueError("No common positive checkpoint at or below 90 steps")
    rows = []
    for strategy,r in group.items():
        row = _summary(r)
        tol = r["config"]["tol"]
        misses = [t for t in r["trace"] if _miss(t,tol)]
        first = misses[0] if misses else {}
        row.update(main_rows=r["main_rows"], aux_rows=r["aux_rows"], q=4,
                   main_blocks=math.ceil(r["main_rows"]/8), aux_blocks=math.ceil(r["aux_rows"]/8),
                   n_checks=r["n_checks"], **{k:r[k] for k in TIMING},
                   map_s=r["main_map_s"]+r["aux_map_s"], sketch_only_count=len(misses),
                   first_sketch_only_step=first.get("step"),
                   first_sketch_only_residual=first.get("residual"),
                   first_sketch_only_sketch=first.get("sketch_residual"),
                   ls_nullity=r["trace"][-1]["step"]-r["trace"][-1]["ls_rank"],
                   basis_round_s=r["stats"]["local_round_stats"]["seconds"],
                   solution_round_s=r["stats"]["final_round_stats"]["seconds"])
        for prefix,k in (("early",early), ("k90",90), ("k100",100), ("common",max(common))):
            t = checkpoints[strategy].get(k)
            if t is None:
                continue
            row[prefix+"_step"] = k
            for key in ("seconds","residual","sketch_residual","ls_rank","n_checks",*TIMING):
                row[prefix+"_"+key] = t[key]
            row[prefix+"_map_s"] = t["main_map_s"]+t["aux_map_s"]
            if k in common:
                base = checkpoints["base"][k]
                for key in ("map_s","seconds","residual"):
                    denom = (base["main_map_s"]+base["aux_map_s"]) if key=="map_s" else base[key]
                    row[f"{prefix}_{key}_vs_base"] = row[prefix+"_"+key]/denom if denom else None
        for power in range(2,9):
            hit = next((t for t in r["trace"] if t["residual"]<=10.**-power), {})
            row[f"first_1e-{power}_step"] = hit.get("step")
            row[f"first_1e-{power}_seconds"] = hit.get("seconds")
        rows.append(row)
    return rows


def _save(fig,root,stem):
    for ext in ("pdf","png"):
        fig.savefig(root/f"{stem}.{ext}", dpi=235, facecolor="white")
    plt.close(fig)


def _log_axis(ax,values):
    lo, hi = math.log10(min(values)), math.log10(max(values))
    pad = max(.12,.055*(hi-lo))
    lo, hi = lo-pad, hi+pad
    stride = max(1,math.ceil((hi-lo)/6.7))
    powers = range(math.floor(lo),math.ceil(hi)+1)
    ax.set_yscale("log")
    ax.set_ylim(10.**lo,10.**hi)
    ax.yaxis.set_major_locator(FixedLocator([10.**k for k in powers if k%stride==0]))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    subticks = ([10.**k for k in powers if k%stride] if stride>1 else
                [i*10.**k for k in powers for i in (2,5)])
    ax.yaxis.set_minor_locator(FixedLocator(subticks))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="y", color=".84", ls=":", lw=.62)


def _xaxis(ax,xmax,step):
    ax.set_xlim(-.018*xmax,1.032*xmax)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7,integer=step,steps=[1,2,2.5,5,10]))
    if step and xmax>=100:
        ax.axvline(100,color=".48",ls=(0,(1.4,2)),lw=.95,zorder=1)
    ax.set_xlabel("Iteration" if step else "Cumulative solve time (s)",labelpad=4)


def _curve(ax,trace,field,target,strategy,offset):
    x=np.array([t[field] for t in trace],float)
    y=np.array([t[target] for t in trace],float)
    if target=="sketch_residual":
        y=np.maximum(y,1.e-16)
    color,style,marker = STYLE[strategy]
    ax.plot(x,y,color=color,ls=style,lw=1.42,zorder=3)
    # Locate symbols by position rather than record number because the
    # 100-row problem can trigger residual checks at every iteration.
    marks=np.arange(.07+.06*offset,.98,.21)
    idx=sorted({int(np.argmin(abs(x-f*x[-1]))) for f in marks}-{0})
    ax.plot(x[idx],y[idx],ls="none",marker=marker,ms=4.45,color=color,
            mfc="white",mew=1.04,zorder=6)


def _convergence(groups,root):
    with plt.rc_context(RC):
        fig,axes=plt.subplots(2,2,figsize=(10.5,7.25))
        fig.subplots_adjust(left=.086,right=.98,top=.856,bottom=.091,wspace=.205,hspace=.34)
        for col,(case,group) in enumerate(groups.items()):
            axes[0,col].set_title(f"({'ab'[col]}) {CASES[case][0]}",fontsize=12.4,pad=8)
            tr=[t for r in group.values() for t in r["trace"]]
            for row,field in enumerate(("step","seconds")):
                ax=axes[row,col]
                _log_axis(ax,[t["residual"] for t in tr])
                _xaxis(ax,max(t[field] for t in tr),row==0)
                for i,(s,r) in enumerate(group.items()):
                    _curve(ax,r["trace"],field,"residual",s,i)
                ax.plot(0,1,"o",color=STYLE["base"][0],ms=3.2,zorder=7)
                if not col:
                    ax.set_ylabel("True relative transformed residual",labelpad=5)
        handles=[Line2D([],[],color=c,ls=ls,marker=m,ms=4.7,lw=1.45,mfc="white",
                        label=rf"$s_S={ROWS[s][0]},\ s_\Theta={ROWS[s][1]}$")
                 for s,(c,ls,m) in STYLE.items()]
        fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.986),
                   ncol=3,frameon=False,fontsize=11.5,handlelength=3.1,columnspacing=2.7)
        _save(fig,root,"convergence")


def _diagnostics(groups,rows,root):
    with plt.rc_context(RC):
        fig,axes=plt.subplots(3,2,figsize=(10.75,8.85),gridspec_kw={"height_ratios":[1,1,1.46]})
        fig.subplots_adjust(left=.112,right=.978,top=.893,bottom=.118,wspace=.29,hspace=.57)
        blue,grey="#17649d","#a9c8de"
        for col,(case,group) in enumerate(groups.items()):
            axes[0,col].set_title(f"({'ab'[col]}) {CASES[case][0]}",fontsize=12.3,pad=9)
            rr=[r for r in rows if r["case"]==case]
            k=rr[0]["early_step"]
            for i in (0,1):
                ax=axes[i,col]
                vals=[a["early_seconds" if i else "early_map_s"] for a in rr]
                size=max(vals) or 1.
                ax.set_xlim(0,1.255*size)
                ax.set_ylim(2.53,-.54)
                for j,r in enumerate(rr):
                    if i==0:
                        ax.barh(j,r["early_main_map_s"],.5,color=blue)
                        ax.barh(j,r["early_aux_map_s"],.5,left=r["early_main_map_s"],color=grey)
                    else:
                        ax.barh(j,vals[j],.5,color=STYLE[r["strategy"]][0])
                    ax.text(vals[j]+.023*size,j,f"{vals[j]:.3f}" if not i else f"{vals[j]:.2f}",
                            va="center",ha="left",fontsize=9.6)
                ax.set_yticks(range(3), list(LABELS.values()),fontsize=9.9)
                ax.tick_params(axis="y",length=0,pad=6)
                ax.tick_params(axis="x",labelsize=9.3,direction="out")
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
                ax.spines[["right","top"]].set_visible(False)
                label="Net solve time" if i else "TTStack mapping time"
                ax.set_xlabel(f"{label} through step {k} (s)",labelpad=4)
            ax=axes[2,col]
            r=group["both100"]
            tr=r["trace"]
            tol=r["config"]["tol"]
            _log_axis(ax,[v for t in tr for v in (t["residual"],max(1.e-16,t["sketch_residual"]),tol)])
            _xaxis(ax,tr[-1]["step"],True)
            ax.axhline(tol,color=".35",lw=.95,ls=(0,(1.5,2)))
            _curve(ax,tr,"step","residual","base",0)
            _curve(ax,tr,"step","sketch_residual","both100",1)
            if not col:
                ax.set_ylabel("Relative transformed residual")
            ax.set_title(r"$s_S=s_\Theta=100$",fontsize=11,pad=6)
        fig.legend(handles=[Patch(color=blue,label=r"Main sketch $S$"),
                            Patch(color=grey,label=r"Auxiliary sketch $\Theta$")],
                   loc="upper center",bbox_to_anchor=(.5,.995),frameon=False,ncol=2,fontsize=10.8)
        handles=[Line2D([],[],color=STYLE[s][0],ls=STYLE[s][1],marker=STYLE[s][2],mfc="white",
                        lw=1.4,ms=4.55,label=label)
                 for s,label in (("base","True residual"),("both100","Sketch residual"))]
        handles.append(Line2D([],[],color=".35",ls=(0,(1.5,2)),lw=.95,label=r"Tolerance $10^{-8}$"))
        fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.002),
                   ncol=3,frameon=False,fontsize=10.6,handlelength=3)
        _save(fig,root,"diagnostics")


def _notes(runs,rows):
    lines=[
        "# TT-sDGMRES 单侧草图行数对比","",
        r"行数按主草图 $S$ / 辅助草图 $\Theta$ 排列。主草图用于求解变换残差最小二乘问题，辅助草图用于选取至多 4 个正交化方向并归一化。各组都从全部历史基向量中选取方向。","",
        rf"两个问题的规模均为 $12^7=35\,831\,808$。六组在同一张 {_device(runs[0])} 上各运行一次，双精度，零初值，不重启。每组最多 300 步或 1000 秒净时间。"
        r"真实相对变换残差 $\|A(b-Ax_k)\|_2/\|Ab\|_2$ 与草图残差都不超过 $10^{-8}$ 时判定收敛。","",
        r"两张固定的正交 TTStack 草图块秩均为 8。初始化生成 480 行所需的 60 个块。100 行版本每次映射仅计算前 13 个块，保留 104 行中的前 100 行，并按 100 行归一化。"
        r"因此每次映射的块数从 60 减至 13。实际耗时还受张量秩、矩阵乘法批次和残差检查次数影响。","",
        r"构基和解重构使用历史秩预测的随机化 TT 截断，马尔可夫链的截断容差为 $10^{-8}$，溢出排队的截断容差为 $10^{-6}$。各内部秩至多为 200，达到上限后继续迭代。","",
        "## 真实残差随迭代步数和净时间的变化","",
        "上排的竖虚线标出第 100 步。下排横轴为累计净求解时间。每条曲线仅连接实测检查点。","",
        "![真实相对变换残差](convergence.png)","",
        "|算例|主/辅行数|最后检查步|净时间（秒）|最后真实残差|最低实测残差（步数）|基存储（MiB）|停止原因|",
        "|---|---|---:|---:|---:|---:|---:|---|"]
    def model(r):
        return CASES[r["case"]][1]+"|"+LABELS[r["strategy"]]
    for r in rows:
        lines.append(f"|{model(r)}|{r['directions']}|{r['online_s']:.3f}|{r['residual']:.4e}|"
                     f"{r['best_residual']:.4e}（{r['best_step']}）|{r['basis_MiB']:.1f}|{STATUS.get(r['status'], r['status'])}|")
    lines.extend(["","## 相同步数下的耗时","",
                  "采用第 90 步或此前最后一个共同检查点。主辅映射合计只统计两张草图的应用时间。净计时包括初始化、映射、选列、正交化、截断、解重构和必要的停止检验。预热、额外诊断与终值复核另计。"
                  "各项按主机时钟累计，GPU 异步执行可能影响分项归属。","",
                  "|算例|主/辅行数|步数|主映射（秒）|辅映射（秒）|映射合计（秒）|净时间（秒）|真实残差|",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in rows:
        lines.append(f"|{model(r)}|{r['early_step']}|{r['early_main_map_s']:.3f}|{r['early_aux_map_s']:.3f}|"
                     f"{r['early_map_s']:.3f}|{r['early_seconds']:.3f}|{r['early_residual']:.4e}|")
    lines.extend(["","![同一步数的分项计时与两张草图均取 100 行时的残差](diagnostics.png)","",
                  "诊断图前两排的条形标签依次给出主草图和辅助草图的行数。底排仅显示两张草图均为 100 行的结果，竖线标出第 100 步，横线标出停止容差。"
                  r"低于 $10^{-16}$ 的草图残差按 $10^{-16}$ 显示，CSV 保留原值。","",
                  "## 停止检验","",
                  "单独记录草图残差达标而真实残差仍超出容差的检查点。主草图为 100 行时，第 100 步后主最小二乘问题的列数超过行数。"
                  "下表的数值秩取自最后一个检查点，指主最小二乘矩阵的秩。","",
                  "|算例|主/辅行数|检查次数|仅草图达标次数|首次仅草图达标步数|当步真实残差|末次草图残差|数值秩/列数|",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in rows:
        val=r["first_sketch_only_residual"]
        lines.append(f"|{model(r)}|{r['n_checks']}|{r['sketch_only_count']}|{r['first_sketch_only_step'] or '—'}|"
                     f"{'—' if val is None else format(val,'.4e')}|{r['sketch']:.4e}|{r['ls_rank']}/{r['directions']}|")
    lines.extend(["","## 全程分项耗时（秒）","",
                  "辅助小问题包括 QR 更新、最小二乘求解与方向选择。辅助草图为 100 行时，第 101 列起辅助系统为欠定系统，程序用 SVD 求最小范数解。"
                  "真实残差检查一列只统计得到 TT 近似解后的残差计算，解重构另计入净时间。所列分项不涵盖全部求解操作。","",
                  "|算例|主/辅行数|主映射|辅映射|辅助小问题|辅映射与辅助小问题合计|主小问题|真实残差检查|净时间|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in runs:
        lines.append(f"|{model(r)}|{r['main_map_s']:.3f}|{r['aux_map_s']:.3f}|{r['selector_s']:.3f}|"
                     f"{r['aux_map_s']+r['selector_s']:.3f}|{r['main_ls_s']:.3f}|{r['check_s']:.3f}|{r['online']:.3f}|")
    lines.extend(["","## 数据核对","",
                  f"共 {sum(len(r['trace']) for r in runs)} 个检查点，包含初值。终值真实残差与完整向量独立复算的最大绝对差为 "
                  f"{max(abs(r['residual']-r['dense_check']) for r in runs):.3e}。","",
                  "汇总表中的 early 指第 90 步或该步前的最后共同检查点，common 指各组最后的共同检查点，k90 与 k100 分别指第 90 和 100 步。"
                  "后缀 _vs_base 表示相对于同一算例、相同步数 480/480 基线的比值。首次实测达标的步数与累计时间以 first_1e 开头，空白表示没有相应记录。","",
                  "[汇总](summary.csv) · [轨迹](trace.csv) · [原始记录](records.json) · [收敛图](convergence.pdf) · [诊断图](diagnostics.pdf)"])
    return "\n".join(lines)+"\n"


def report(records,root):
    """Save paired timing and accuracy comparisons. No solve is performed here."""
    groups=_groups(records)
    runs=[r for group in groups.values() for r in group.values()]
    rows=[row for group in groups.values() for row in _summaries(group)]
    root=Path(root)
    root.mkdir(exist_ok=True,parents=True)
    (root/"records.json").write_text(json.dumps(runs,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
    _csv(root,"summary.csv",rows)
    _csv(root,"trace.csv",[dict(case=r["case"],strategy=r["strategy"],main_rows=r["main_rows"],
                                aux_rows=r["aux_rows"],**{**t,**_trace_fields(t,r["config"]["tol"])})
                            for r in runs for t in r["trace"]])
    _convergence(groups,root)
    _diagnostics(groups,rows,root)
    (root/"README.md").write_text(_notes(runs,rows),encoding="utf8")
    with zipfile.ZipFile(root/"chain_rows.zip","w",zipfile.ZIP_DEFLATED) as archive:
        for f in FILES:
            archive.write(root/f,f)
    return rows
