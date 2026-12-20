"""Report paired tensor-product projection runs. This module does not solve systems."""
from pathlib import Path
import json
import math
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

if __package__:
    from .plot_chain_cap import CASES, RC, STATUS, _csv, _device
    from .plot_chain_rows import _log_axis, _save
else:
    from plot_chain_cap import CASES, RC, STATUS, _csv, _device
    from plot_chain_rows import _log_axis, _save


MIB = 2**20
WIDTH_COLORS = {5:"#1769a5",8:"#b64514",11:"#744391"}


def _style(r):
    s,m=r["strategy"],r["projection"]["width"]
    if s=="base":
        return "#20252a","-","o","TT-sDGMRES"
    col=WIDTH_COLORS.get(m,"#007861")
    if s.startswith("x"):
        return col,(0,(5.3,2.3)),"^",rf"Extended Krylov, $m={m}$"
    return col,"-","s",rf"Krylov, $m={m}$"


FILES = ("README.md", "records.json", "summary.csv", "trace.csv", "ranks.csv",
         "convergence.pdf", "convergence.png", "rank.pdf", "rank.png")


def _groups(records):
    by = {(r["case"],r["strategy"]): r for r in records}
    arms = {s for _,s in by}
    if ("base" not in arms or len(arms)<2 or len(by) != len(records)
            or set(by) != {(c,s) for c in CASES for s in arms}):
        raise ValueError("Expected one base and matched projection widths per model")
    if len({_device(r) for r in records})!=1 or not _device(records[0]):
        raise ValueError("Expected a single named device")
    order = ["base"] + sorted(arms-{"base"},key=lambda s:(s[0],by["markov",s]["projection"]["width"]))
    for (c,s),r in by.items():
        base = by[c,"base"]
        if any(r["problem"][k]!=base["problem"][k] for k in ("operator_hash","rhs_hash")):
            raise ValueError(f"Original problem differs for {c} {s}")
        if (r["seed"],r["rank_cap"],r["main_rows"],r["aux_rows"]) != (base["seed"],200,480,480):
            raise ValueError(f"Unmatched configuration for {c} {s}")
        tr=r["trace"]
        if (tr[0]["step"],tr[0]["seconds"],tr[0]["residual"]) != (0,0,1):
            raise ValueError(f"Unaligned initial residual for {c} {s}")
        if tr[-1]["step"]!=r["steps"] or abs(tr[-1]["residual"]-r["dense_check"])>=5e-10:
            raise ValueError(f"Final check mismatch for {c} {s}")
        for k in ("step","seconds","residual","reduced_residual"):
            a=np.array([t[k] for t in tr],dtype=float)
            if (not np.isfinite(a).all() or a.min()<0
                    or (k in ("step","seconds") and np.any(np.diff(a)<=0))):
                raise ValueError(f"Invalid {k} for {c} {s}")
    return {c:{s:by[c,s] for s in order} for c in CASES}


def _basis(r):
    """Compute the storage of the actual TT cores for v_1,...,v_k."""
    p=r["projection"]
    d=len(r["problem"]["shape"])
    dims=p.get("reduced_dims") or [p["width"]]*d
    if len(dims)!=d or math.prod(dims)!=p["reduced_N"]:
        raise ValueError("Incorrect reduced shape")
    ranks=np.array(r["basis_ranks"],dtype=np.int64)
    if ranks.shape!=(r["steps"],d-1) or ranks.min()<1 or ranks.max()>r["rank_cap"]:
        raise ValueError("Expected all internal TT ranks, one row per Krylov vector")
    padded=np.pad(ranks,((0,0),(1,1)),constant_values=1)
    sizes=8*((padded[:,:-1]*padded[:,1:])@np.array(dims,dtype=np.int64))
    cumulative=np.cumsum(sizes)
    values=ranks.max(axis=1)
    for t in r["trace"][1:]:
        j=t["step"]-1
        if int(values[j])!=t["last_basis_rank"] or int(cumulative[j])!=t["basis_bytes"]:
            raise ValueError(f"Rank or storage check failed at {r['case']} {r['strategy']} step {j+1}")
    return [dict(case=r["case"],strategy=r["strategy"],step=j+1,
                 **{f"r{k}":int(q) for k,q in enumerate(row,1)},
                 basis_rank=int(values[j]),at_cap=int(values[j]==r["rank_cap"]),
                 vector_bytes=int(sizes[j]),basis_bytes=int(cumulative[j]),
                 basis_MiB=cumulative[j]/MIB)
            for j,row in enumerate(ranks)]


def _summary(r,basis):
    tr,p=r["trace"],r["projection"]
    best=min(tr,key=lambda t:t["residual"])
    peak=[x["basis_rank"] for x in basis]
    local,final=r["stats"]["local_round_stats"],r["stats"]["final_round_stats"]
    hits=[x for x in basis if x["at_cap"]]
    rec=dict(case=r["case"],strategy=r["strategy"],gpu=_device(r),seed=r["seed"],
             width=p["width"],reduced_N=p["reduced_N"],rhs_error=p["rhs_error"],
             rank_cap=r["rank_cap"],round_eps=r["round_eps"],orth_error=p.get("orth_error"),
             projection_bytes=p["projection_bytes"],setup_s=p["setup_s"],lift_s=p["lift_s"],
             status=r["status"],steps=r["steps"],online_s=r["online"],extra_s=r["extra"],
             wall_s=r["wall"],verify_s=r["verification_seconds"],checks=r["n_checks"],
             residual=r["residual"],dense_check=r["dense_check"],reduced_residual=tr[-1]["reduced_residual"],
             sketch_residual=tr[-1]["sketch_residual"],best_step=best["step"],best_residual=best["residual"],
             best_s=best["seconds"],mean_basis_rank=sum(peak)/len(peak),peak_basis_rank=max(peak),
             at_cap_vectors=len(hits),at_cap_fraction=len(hits)/len(peak),
             first_at_cap=hits[0]["step"] if hits else None,
             basis_MiB=basis[-1]["basis_MiB"],solution_rank=tr[-1].get("solution_rank"),
             basis_forced_calls=local["forced_calls"],solution_forced_calls=final["forced_calls"],
             basis_round_s=local["seconds"],solution_round_s=final["seconds"],
             peak_allocated_GiB=r["peak_allocated_bytes"]/2**30)
    for k in ("main_map_s","aux_map_s","selector_s","main_ls_s","check_s"):
        rec[k]=r.get(k)
    for power in range(1,9):
        t=next((v for v in tr if v["residual"]<=10.**-power),{})
        rec[f"first_1e-{power}_step"]=t.get("step")
        rec[f"first_1e-{power}_s"]=t.get("seconds")
    return rec


def _name(row):
    if row["strategy"]=="base":
        return "原空间"
    return ("扩展投影 " if row["strategy"].startswith("x") else "普通投影 ")+str(row["width"])


def _draw(groups,bases,root,rank=False):
    n=len(groups["markov"])
    with plt.rc_context(RC):
        fig,axes=plt.subplots(2,2,figsize=(10.6,7.3))
        fig.subplots_adjust(left=.09,right=.978,top=.854 if n<=4 else .819,bottom=.087,
                            wspace=.206,hspace=.35)
        handles=[]
        for col,(case,group) in enumerate(groups.items()):
            axes[0,col].set_title(f"({'ab'[col]}) {CASES[case][0]}",fontsize=12.2,pad=8)
            for row,ax in enumerate(axes[:,col]):
                field="step" if rank or not row else "seconds"
                target=("basis_rank","basis_MiB")[row] if rank else "residual"
                xmax=max(r["trace"][-1][field] for r in group.values())
                ax.set_xlim(-.018*xmax,1.034*xmax)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=7,integer=field=="step",steps=[1,2,2.5,5,10]))
                ax.set_xlabel("Iteration" if field=="step" else "Cumulative solve time (s)",labelpad=4)
                if rank:
                    top=max(bases[case,s][-1]["basis_MiB"] for s in group) if row else 200
                    ax.set_ylim(-.026*top,1.085*top)
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=not row,steps=[1,2,2.5,5,10]))
                    ax.grid(axis="y",color=".84",ls=":",lw=.62)
                    label="Krylov basis storage (MiB)" if row else r"Maximum TT rank of $v_k$"
                else:
                    _log_axis(ax,[max(t[target],1.e-16) for r in group.values() for t in r["trace"]])
                    label="True relative transformed residual"
                if not col:
                    ax.set_ylabel(label,labelpad=5)
                for i,(s,r) in enumerate(group.items()):
                    tr=bases[case,s] if rank else r["trace"]
                    x=np.array([v[field] for v in tr],dtype=float)
                    y=np.array([v[target] for v in tr],dtype=float)
                    if not rank:
                        y=np.maximum(y,1.e-16)
                    elif row:
                        x,y=np.r_[0,x],np.r_[0,y]
                    color,ls,marker,name=_style(r)
                    ax.plot(x,y,color=color,ls=ls,lw=1.35,zorder=3)
                    # Interlace the markers so that coincident rank plateaus are visible.
                    marks=np.arange(.048+.18*i/n,.996,.208)
                    idx=sorted({int(np.argmin(abs(x-f*x[-1]))) for f in marks}-{0})
                    ax.plot(x[idx],y[idx],ls="none",marker=marker,ms=4.35,color=color,
                            mfc="white",mew=1.02,zorder=5)
                    if not row and not col:
                        handles.append(Line2D([],[],color=color,ls=ls,lw=1.45,marker=marker,
                                              ms=4.5,mfc="white",label=name))
                if not rank:
                    ax.plot(0,1,"o",color="#20252a",ms=3.2,zorder=6)
        if list(groups["markov"])==["base","p5","p8","p11","x5","x11"]:
            handles=[handles[i] for i in (0,2,1,4,3,5)]
        fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.985),frameon=False,
                   handlelength=3.1,ncol=n if n<=4 else math.ceil(n/2),columnspacing=1.8,fontsize=10.6)
        _save(fig,root,"rank" if rank else "convergence")


def _notes(runs,rows):
    lines=["# TT-sDGMRES 张量积投影对比","",
           rf"两个算例均有 $12^7=35\,831\,808$ 个状态。在同一块 {_device(runs[0])} 上，每种配置运行一次。"
           r"原空间组直接求解。投影组在各维选取 $m$ 个方向，在固定的张量积子空间内求解，再将近似解映回原空间。","",
           r"投影空间的构造参考 Kressner 和 Tobler 的 *Krylov subspace methods for linear systems with tensor product structure*（算法 2 和第 6 节）。"
           r"两种投影都在各维保留常向量和末状态方向。普通投影用局部算子 $-L_i$ 生成其余方向。扩展投影交替求解"
           r" $(-L_i+\mathbf 1\mathbf 1^T/12)z=v$ 并施加 $-L_i$。这一修正仅用于构造逆方向。投影原算子时保留所有耦合项。"
           r"图中相同颜色对应相同宽度，实线方块标记普通投影，虚线三角标记扩展投影。","",
           r"双精度，零初值，不重启。主草图和辅助草图均为 480 行，每步从已有方向中选取至多 4 个做正交化。"
           r"TT 秩上限为 200，超过上限时截断并继续。马尔可夫链和溢出排队的截断容差分别为 $10^{-8}$ 和 $10^{-6}$。"
           r"草图残差和原空间真实相对变换残差均不超过 $10^{-8}$ 才判定收敛。上限为 300 步或净时间 1000 秒。","",
           "## 原空间残差与耗时","",
           r"用原算子和原右端项计算 $\|A(b-Ax_k)\|_2/\|Ab\|_2$。图中仅连接实测检查点。"
           "净时间计入投影构造、求解、解重构、映回原空间和必要的残差检查。预热、额外诊断和独立复核另计。","",
           "![真实相对变换残差随迭代步数和净时间的变化](convergence.png)","",
           "|算例|方法|步数|净时间（秒）|终值真实残差|最低实测残差（步数）|停止原因|",
           "|---|---|---:|---:|---:|---:|---|"]
    def key(r):
        return CASES[r["case"]][1]+"|"+_name(r)
    for r in rows:
        lines.append(f"|{key(r)}|{r['steps']}|{r['online_s']:.3f}|{r['residual']:.4e}|"
                     f"{r['best_residual']:.4e}（{r['best_step']}）|{STATUS.get(r['status'],r['status'])}|")
    lines.extend(["","## 达到相同原空间残差所需的时间","",
                  r"为比较两条最接近的曲线，事后选取各算例可观察到的几个残差水平。表中给出第一次实测达到该水平的步数和累计净时间，不做插值。破折号表示全部检查点均未达到。各组正式停止容差仍为 $10^{-8}$。","",
                  "|算例|残差水平|原空间（步 / 秒）|扩展投影 11（步 / 秒）|",
                  "|---|---:|---:|---:|"])
    for case,levels in (("markov",(1.e-3,1.e-4,1.e-5,5.e-6)),("overflow",(.1,.05,.02,.015))):
        group={r["strategy"]:r for r in runs if r["case"]==case}
        if "x11" not in group: continue
        for level in levels:
            cells=[]
            for arm in ("base","x11"):
                t=next((p for p in group[arm]["trace"] if p["residual"]<=level),None)
                cells.append(f"{t['step']} / {t['seconds']:.3f}" if t else "—")
            lines.append(f"|{CASES[case][1]}|{level:.1e}|{cells[0]}|{cells[1]}|")
    lines.extend(["","## 基向量的 TT 秩与存储量","",
                  r"对每个 $v_k$，取六个内部 TT 秩的最大值。表中均值和峰值分别对全部基向量的这一指标取平均和最大值。"
                  "达上限的向量指至少一个内部秩为 200 的基向量。每次构基时若达到上限仍未通过截断检验，记录一次强制截断。","",
                  "基存储按双精度 TT 核的元素总数计算，投影组存储降维坐标下的基向量。投影矩阵、临时张量和解向量占用的空间另计。"
                  r"对 $m^7$ 张量，第 $j$ 个展开矩阵的秩至多为 $m^{\min(j,7-j)}$。当 $m=5$ 时，最大展开秩至多为 $125$。"
                  "比较秩的同时应核对原空间残差。","",
                  "![逐步基向量最大 TT 秩与累计基存储](rank.png)","",
                  "|算例|方法|平均秩|峰值秩|达上限向量数|首次达上限步数|构基强制截断次数|基存储（MiB）|",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in rows:
        lines.append(f"|{key(r)}|{r['mean_basis_rank']:.2f}|{r['peak_basis_rank']}|{r['at_cap_vectors']}|"
                     f"{r['first_at_cap'] or '—'}|{r['basis_forced_calls']}|{r['basis_MiB']:.2f}|")
    lines.extend(["","## 投影误差与分项耗时","",
                  r"本例的 $L_i$ 都是三对角矩阵。普通投影从 $e_{12}$ 出发，$(-L_i)^j e_{12}$ 只在最后 $j+1$ 个位置可能非零。"
                  r"因此保留常数和 $m-1$ 个普通 Krylov 方向时，每条模纤维的前 $13-m$ 个分量被限制为相同值。扩展投影中的逆方向可以突破这一限制。","",
                  r"若 $b=UU^Tb$，令 $P=UU^T$，则 $b-AUy_k=U(U^Tb-Hy_k)-(I-P)AUy_k$。"
                  r"当 $AU$ 含有投影空间外的分量时，小空间内的残差无法反映全部误差，故收敛曲线使用原空间的变换残差。","",
                  r"设 $U=U_1\otimes\cdots\otimes U_7$，$H=U^T A U$。投影组在小空间内计算"
                  r" $\|H(U^T b-Hy_k)\|_2/\|HU^T b\|_2$，原空间用 $x_k=Uy_k$ 检查。"
                  r"右端项投影误差为 $\|b-UU^Tb\|_2/\|b\|_2$。","",
                  "|算例|方法|小空间维数|右端项投影误差|投影构造（秒）|映回原空间（秒）|小空间终值残差|原空间终值残差|",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in rows:
        if r["strategy"]!="base":
            lines.append(f"|{key(r)}|{r['reduced_N']:,}|{r['rhs_error']:.3e}|{r['setup_s']:.4f}|"
                         f"{r['lift_s']:.4f}|{r['reduced_residual']:.4e}|{r['residual']:.4e}|")
    gap=max(abs(r["residual"]-r["dense_check"]) for r in rows)
    lines.extend(["",f"以完整向量独立复核终值真实残差，最大绝对差为 {gap:.3e}。"
                  "汇总表中 first_1e 字段给出原空间残差首次实测达标的步数和净时间，空白表示没有达标记录。"
                  "common 字段取各方法与基线的最后共同检查步。加速比为基线耗时除以当前耗时，存储比和残差比为当前值除以基线值。","",
                  "[汇总](summary.csv) · [残差轨迹](trace.csv) · [逐步内部秩](ranks.csv) · [原始记录](records.json) · "
                  "[收敛图](convergence.pdf) · [秩与存储图](rank.pdf)"])
    return "\n".join(lines)+"\n"


def report(records,root):
    groups=_groups(records)
    runs=[r for g in groups.values() for r in g.values()]
    bases={(r["case"],r["strategy"]):_basis(r) for r in runs}
    rows=[_summary(r,bases[r["case"],r["strategy"]]) for r in runs]
    for rec in rows:
        case=rec["case"]
        arm=rec["strategy"]
        group=groups[case]
        # Ratios are paired at the last shared positive checkpoint, never at unlike step counts.
        left={t["step"]:t for t in group["base"]["trace"][1:]}
        right={t["step"]:t for t in group[arm]["trace"][1:]}
        if not left.keys() & right.keys():
            continue
        k=max(left.keys() & right.keys())
        rec.update(common_step=k,common_s=right[k]["seconds"],common_residual=right[k]["residual"],
                   common_time_speedup=left[k]["seconds"]/right[k]["seconds"],
                   common_storage_ratio=right[k]["basis_bytes"]/left[k]["basis_bytes"],
                   common_residual_ratio=right[k]["residual"]/left[k]["residual"] if left[k]["residual"] else None)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    (root/"records.json").write_text(json.dumps(runs,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
    _csv(root,"summary.csv",rows)
    _csv(root,"trace.csv",[dict(case=r["case"],strategy=r["strategy"],**t) for r in runs for t in r["trace"]])
    _csv(root,"ranks.csv",[v for group in bases.values() for v in group])
    _draw(groups,bases,root)
    _draw(groups,bases,root,rank=True)
    (root/"README.md").write_text(_notes(runs,rows),encoding="utf8")
    with zipfile.ZipFile(root/"chain_projection.zip","w",zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            z.write(root/name,name)
    return rows
