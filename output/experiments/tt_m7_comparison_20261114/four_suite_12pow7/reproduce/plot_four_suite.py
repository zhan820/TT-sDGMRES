"""Publish the four 12^7 comparisons from saved measurements. No solver calls."""
import json
import math
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

if __package__:
    from .plot_chain_cap import RC, STATUS, _csv, _device
    from .plot_chain_rows import _log_axis, _save
else:
    from plot_chain_cap import RC, STATUS, _csv, _device
    from plot_chain_rows import _log_axis, _save


CASES = {
    "poisson": ("Neumann–Poisson", "Neumann–Poisson", 1),
    "convection": ("Singular convection–diffusion", "奇异对流扩散", 1),
    "birth": ("Independent birth–death", "独立生灭过程", 1),
    "jordan": ("Coupled Jordan system", "Jordan 耦合系统", 3),
}
LABELS = {
    "dgmres": ("DGMRES", "普通 DGMRES，不重启"),
    "dgmres40": ("DGMRES(40)", "普通 DGMRES，重启长度 40"),
    "det": ("QR + SVD", "最近 1 个方向，确定性 TT 截断"),
    "orig": ("KRP", "最近 1 个方向，原始随机 KRP 截断"),
    "hist": (r"History, $\ell=1$", "最近 1 个方向，历史秩预测"),
    "l2": (r"History, $\ell=2$", "最近 2 个方向，历史秩预测"),
    "q4": (r"TT, $q=4$", "按辅助草图的最小二乘系数选取至多 4 个方向，历史秩预测"),
    **{f"two{p}": (rf"Sample {p}", f"双侧草图，候选数 {p}") for p in (8, 16, 32)},
    "aux100": ("480/100", "主草图 480 行，辅助草图 100 行"),
    "both100": ("100/100", "主草图和辅助草图各 100 行"),
    **{f"p{m}": (rf"Krylov {m}", f"普通张量积投影，目标宽度 {m}") for m in (5, 8, 11)},
    **{f"x{m}": (rf"Extended {m}", f"扩展张量积投影，目标宽度 {m}") for m in (5, 11)},
}
DENSE = ("dgmres", "dgmres40")
FAMILIES = (
    ("TT rounding", ("dgmres", "dgmres40", "det", "orig", "hist")),
    ("Orthogonalization", ("dgmres", "dgmres40", "hist", "l2", "q4")),
    ("Candidate sampling", ("dgmres", "q4", "two8", "two16", "two32")),
    ("Sketch rows", ("dgmres", "q4", "aux100", "both100")),
    ("Krylov projection", ("dgmres", "q4", "p5", "p8", "p11")),
    ("Extended projection", ("dgmres", "q4", "x5", "x11")),
)
STYLE = (
    ("#20252a", "-", "o"), ("#155fa0", (0, (5.4, 2)), "s"),
    ("#bc4817", (0, (4.6, 1.9, 1.3, 1.9)), "^"), ("#007862", (0, (1.5, 1.6)), "D"),
    ("#784590", (0, (7, 2.4)), "v"),
)
MIB = 2**20


def _order(runs):
    index = {(r["case"], r["method"]): r for r in runs}
    if not runs or len(runs) != len(index):
        raise ValueError("Expected distinct measurements for each (case, method)")
    if set(c for c, _ in index) - CASES.keys():
        raise ValueError("Unexpected test case")
    if len({_device(r) for r in runs}) != 1 or not _device(runs[0]):
        raise ValueError("Comparing solve times requires a single identified device")
    observed = {s for _, s in index}
    methods = [s for s in LABELS if s in observed] + sorted(observed - LABELS.keys())
    groups = {}
    for case in CASES:
        group = {s: index[case, s] for s in methods if (case, s) in index}
        if not group:
            continue
        for key in ("operator_hash", "rhs_hash"):
            vals = {r["problem"][key] for r in group.values() if r.get("problem", {}).get(key)}
            if len(vals) > 1:
                raise ValueError(f"Different {key} for {case}")
        groups[case] = group
    return groups, methods


def _basis(r):
    """Storage of each TT basis vector, measured in its own coordinate space."""
    if not r.get("basis_ranks"):
        return []
    ranks = np.asarray(r["basis_ranks"], dtype=np.int64)
    projection = r.get("projection") or {}
    dims = projection.get("reduced_dims") or r["problem"]["shape"]
    cap = r.get("rank_cap", r.get("config", {}).get("rank_cap"))
    if (ranks.ndim != 2 or ranks.shape[1] != len(dims)-1 or ranks.min() < 1
            or (cap and ranks.max() > cap)):
        raise ValueError(f"Invalid basis ranks for {r['case']} {r['method']}")
    padded = np.pad(ranks, ((0, 0), (1, 1)), constant_values=1)
    sizes = 8 * ((padded[:, :-1] * padded[:, 1:]) @ np.array(dims, dtype=np.int64))
    stored = np.cumsum(sizes)
    for point in r.get("trace") or []:
        k = point["step"]
        if k and (k > len(ranks) or point.get("basis_bytes", stored[k-1]) != stored[k-1]
                  or point.get("last_basis_rank", ranks[k-1].max()) != ranks[k-1].max()):
            raise ValueError(f"Inconsistent TT storage at step {k} for {r['case']} {r['method']}")
    return [dict(case=r["case"], method=r["method"], step=j+1,
                 **{f"r{k}": int(x) for k, x in enumerate(row, 1)},
                 basis_rank=int(row.max()), at_cap=int(row.max() == cap),
                 vector_bytes=int(sizes[j]), basis_bytes=int(stored[j]), basis_MiB=stored[j]/MIB)
            for j, row in enumerate(ranks)]


def _summary(r, basis, tol):
    case, method, tr = r["case"], r["method"], r.get("trace") or []
    cfg, p, stats = r.get("config") or {}, r.get("projection") or {}, r.get("stats") or {}
    end = tr[-1] if tr else {}
    best = min(tr, key=lambda t: t["residual"], default={})
    if tr:
        if tr[0]["step"] != 0 or tr[0]["residual"] != 1:
            raise ValueError(f"Unexpected starting point for {case} {method}")
        for key in ("step", "seconds", "residual"):
            a = np.array([t[key] for t in tr], dtype=float)
            if (not np.isfinite(a).all() or a.min() < 0
                    or (key != "residual" and (np.diff(a) < 0).any())):
                raise ValueError(f"Invalid trace for {case} {method} ({key})")
        if r.get("residual") is not None and not math.isclose(
                r["residual"], end["residual"], abs_tol=5.e-10, rel_tol=1.e-7):
            raise ValueError(f"Terminal residual mismatch for {case} {method}")
    stored = r.get("peak_basis_bytes", end.get("basis_bytes"))
    allocated = r.get("peak_allocated_bytes")
    peaks = [b["basis_rank"] for b in basis]
    status = r["status"]
    residual = r.get("residual", end.get("residual"))
    passed = (status == "converged" and residual is not None and residual <= tol
              and (r.get("dense_check") is None or r["dense_check"] <= tol)
              and (method in DENSE or r.get("sketch_residual") is None or r["sketch_residual"] <= tol))
    rec = dict(case=case, method=method, gpu=_device(r),
               index=CASES[case][2], seed=r.get("seed"), status=status, converged=int(passed),
               steps=r.get("steps"), online_s=r.get("online"), extra_s=r.get("extra"),
               wall_s=r.get("wall"), verify_s=r.get("verification_seconds"),
               residual=residual, dense_check=r.get("dense_check"), rel_error=r.get("rel_error"),
               reduced_residual=end.get("reduced_residual"),
               sketch_residual=end.get("sketch_residual") if method not in DENSE else None,
               model_residual=end.get("sketch_residual") if method in DENSE else None,
               best_residual=best.get("residual"), best_step=best.get("step"), best_s=best.get("seconds"),
               checks=len(tr)-1 if tr else 0, basis_MiB=stored/MIB if stored is not None else None,
               peak_allocated_GiB=allocated/2**30 if allocated is not None else None,
               mean_basis_rank=sum(peaks)/len(peaks) if peaks else None,
               peak_basis_rank=max(peaks) if peaks else r.get("peak_rank") or None,
               at_cap_vectors=sum(b["at_cap"] for b in basis) if peaks else None,
               solution_rank=end.get("solution_rank"), tol=tol,
               arnoldi_steps=r.get("arnoldi_steps"), cycles=r.get("cycles"),
               host_basis_MiB=r.get("host_basis_bytes", 0)/MIB,
               allocated_basis_MiB=r["allocated_basis_bytes"]/MIB if "allocated_basis_bytes" in r else None,
               reconstruction_s=stats.get("reconstruction_s"))
    for key in ("rank_cap", "round_eps", "solution_eps", "main_rows", "aux_rows", "candidate_size",
                "maxit", "seconds_limit", "main_map_s", "aux_map_s", "selector_s", "main_ls_s", "check_s"):
        value = r.get(key, cfg.get("seconds" if key == "seconds_limit" else key))
        rec[key] = value if method not in DENSE or key in ("maxit", "seconds_limit") else None
    for key in ("width", "reduced_dims", "reduced_N", "rhs_error", "projection_bytes", "setup_s", "lift_s"):
        rec[key] = p.get(key)
    for phase, field in (("basis", "local_round_stats"), ("solution", "final_round_stats")):
        info = stats.get(field) or {}
        for key in ("seconds", "calls", "forced_calls", "basis_expansions", "natural_cap_failures", "last_natural_cap", "max_natural_ratio"):
            rec[f"{phase}_round_{key}"] = info.get(key)
    return rec


def _ranking(groups, methods, rows, tol):
    """Compare like-for-like times. Only matched four-case series receive a score."""
    hits, rankings = [], []
    for level in sorted(set([tol, *(10.0**-j for j in range(1, 9))]), reverse=True) + [None]:
        times = {}
        label = "accepted" if level is None else f"{level:.0e}"
        for case, group in groups.items():
            selected = {}
            for arm, r in group.items():
                row = rows[case, arm]
                if level is None:
                    t = (dict(step=row["steps"], seconds=row["online_s"], residual=row["residual"])
                         if row["converged"] else {})
                else:
                    t = ({} if r["status"] == "verification_mismatch" else
                         next((v for v in r.get("trace") or [] if v["residual"] <= level), {}))
                    row[f"first_{label}_s"] = t.get("seconds")
                    row[f"first_{label}_step"] = t.get("step")
                selected[arm] = t
            valid = {s: t["seconds"] for s, t in selected.items() if t.get("seconds", 0) > 0}
            for arm, t in selected.items():
                sec = valid.get(arm)
                baseline = valid.get("dgmres")
                rank = 1 + sum(x < sec for x in valid.values()) if sec else None
                ratio = sec/min(valid.values()) if sec else None
                speedup = baseline/sec if baseline and sec else None
                speedup40 = valid["dgmres40"]/sec if sec and "dgmres40" in valid else None
                if sec:
                    times[case, arm] = (sec, ratio, rank)
                hits.append(dict(case=case, method=arm, target=label, step=t.get("step"),
                                 time_s=sec, residual=t.get("residual"), rank=rank,
                                 speedup_vs_dgmres=speedup, speedup_vs_dgmres40=speedup40,
                                 time_vs_fastest=ratio))
                if level is None:
                    rows[case, arm].update(rank=rank, speedup_vs_dgmres=speedup,
                                           speedup_vs_dgmres40=speedup40)
        table = []
        for arm in methods:
            vals = {c: times[c, arm][0] if (c, arm) in times else None for c in CASES}
            full = all(vals.values())
            ratio = math.prod(times[c, arm][1] for c in CASES)**(1/len(CASES)) if full else None
            def paired(base):
                if full and all((c, base) in times for c in CASES):
                    return math.prod(times[c, base][0]/vals[c] for c in CASES)**(1/len(CASES))
            table.append(dict(target=label, method=arm, n_tested=sum(arm in g for g in groups.values()),
                              n_reached=sum(v is not None for v in vals.values()),
                              wins=sum(v is not None and times[c, arm][2] == 1 for c, v in vals.items()),
                              **{c+"_s": v for c, v in vals.items()},
                              geomean_vs_fastest=ratio, geomean_speedup_vs_dgmres=paired("dgmres"),
                              geomean_speedup_vs_dgmres40=paired("dgmres40")))
        table.sort(key=lambda r: (-r["n_reached"], r["geomean_vs_fastest"] or math.inf))
        for item in table:
            ratio = item["geomean_vs_fastest"]
            item["rank"] = (1 + sum((v["geomean_vs_fastest"] or math.inf) < ratio
                                     for v in table) if ratio else None)
        rankings.extend(table)
    return hits, rankings


def _label(arm):
    return LABELS.get(arm, (arm, arm))[0]


def _styles(arms):
    fixed = {"dgmres": 0, "dgmres40": 1, "hist": 4, "q4": 3}
    free = iter(i for i in range(len(STYLE)) if i not in {fixed.get(a) for a in arms})
    return [STYLE[fixed[a] if a in fixed else next(free)] for a in arms]


def _curves(ax, group, arms, key, tol):
    data = {s: group[s].get("trace") or [] for s in arms}
    first = [v for tr in data.values() for v in tr]
    if not first:
        ax.text(.5, .5, "No measured trace", ha="center", transform=ax.transAxes)
        return
    xmax = max([t[key] for t in first] + [1.e-3])
    compressed = key=="seconds" and xmax>35.
    if compressed:
        ax.set_xscale("symlog",linthresh=1., linscale=.72,base=10)
        ticks=[x for x in (0,.5,1,2,5,10,30,100,300,1000) if x<=1.08*xmax]
        ax.set_xticks(ticks,[f"{x:g}" for x in ticks])
        ax.set_xlim(-.095,1.20*xmax)
    else:
        ax.set_xlim(-.02*xmax, 1.04*xmax)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=key == "step", steps=[1, 2, 2.5, 5, 10]))
    _log_axis(ax, [max(v["residual"], 1.e-16) for v in first] + [tol])
    ax.axhline(tol, ls=(0, (1.8, 2.5)), color=".43", lw=.86)
    ax.set_xlabel("Iteration" if key == "step" else ("Cumulative solve time (s, log scale above 1 s)" if compressed else "Cumulative solve time (s)"), labelpad=3)
    for j, (arm, tr) in enumerate(data.items()):
        if len(tr) <= 1:
            continue
        x = np.array([v[key] for v in tr], dtype=float)
        y = np.maximum([v["residual"] for v in tr], 1.e-16)
        x[0] = 0.
        color, ls, mark = _styles(arms)[j]
        ax.plot(x, y, color=color, ls=ls, lw=1.35, zorder=2)
        fractions = np.arange(.065+.168*j/len(data), .93, .218)
        xp=ax.xaxis.get_transform().transform(x) if compressed else x
        idx = sorted({int(np.argmin(abs(xp-f*xp[-1]))) for f in fractions} - {0} | {len(x)-1})
        ax.plot(x[idx], y[idx], color=color, marker=mark, ms=4.2, mew=1.,
                mfc="white", ls="none", zorder=4)
    ax.plot(0., 1., color="#20252a", marker="o", ms=3.4, zorder=5)


def _handles(arms):
    return [Line2D([], [], color=col, ls=style, lw=1.4, marker=sym, ms=4.4, mfc="white",
                   label=_label(arm)) for arm, (col, style, sym) in zip(arms, _styles(arms))]


def _details(case, group, root, tol):
    panels, listed = [], set()
    for title, family in FAMILIES:
        members = [a for a in family if a in group]
        if set(members) - listed:
            panels.append((title, members))
        listed.update(members)
    rest = [a for a in group if a not in listed]
    for i in range(0, len(rest), 3):
        panels.append(("Other variants", [s for s in ("dgmres", "q4") if s in group] + rest[i:i+3]))
    n = len(panels)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(n, 2, figsize=(10.6, 3.48*n+.52), squeeze=False)
        fig.suptitle(CASES[case][0], fontsize=13.4, y=1.-.115/fig.get_figheight())
        fig.subplots_adjust(left=.089, right=.976, top=1.-.96/fig.get_figheight(),
                            bottom=.49/fig.get_figheight(), wspace=.206, hspace=.416)
        for i, (title, arms) in enumerate(panels):
            for ax, key in zip(axes[i], ("step", "seconds")):
                _curves(ax, group, arms, key, tol)
            axes[i, 0].set_ylabel("True relative transformed residual", fontsize=9.4)
            y = axes[i, 0].get_position().y1 + .29/fig.get_figheight()
            fig.text(.052, y, f"({chr(97+i)})  {title}", fontsize=10.6, va="center")
            fig.legend(handles=_handles(arms), loc="center right", bbox_to_anchor=(.988, y),
                       frameon=False, ncol=len(arms), handlelength=2.7, columnspacing=1.35, fontsize=9.55)
        _save(fig, root, "convergence_"+case)


def _overview(groups, rows, root, tol):
    """Use fixed reference methods and the fastest accepted TT run per case."""
    picks = {}
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 2, figsize=(10.7, 7.85))
        fig.subplots_adjust(left=.09, right=.976, top=.884, bottom=.078, hspace=.54, wspace=.202)
        for i, (case, ax) in enumerate(zip(CASES, axes.flat)):
            ax.set_title(f"({'abcd'[i]}) {CASES[case][0]}", pad=31, fontsize=12.1)
            group = groups.get(case, {})
            if not group:
                ax.text(.5, .5, "No measurements", ha="center", transform=ax.transAxes)
                continue
            anchors = [a for a in (*DENSE, "q4") if a in group]
            tt = [rows[case, s] for s in group if s not in DENSE and group[s].get("trace")
                  and group[s]["status"] != "verification_mismatch"]
            solved = [r for r in tt if r["converged"]]
            if tt:
                pick = (min(solved, key=lambda r: r["online_s"]) if solved else
                        min(tt, key=lambda r: r["best_residual"]))
                picks[case] = pick
                if pick["method"] not in anchors:
                    anchors.append(pick["method"])
            if anchors:
                _curves(ax, group, anchors, "seconds", tol)
                ax.legend(handles=_handles(anchors), loc="lower center", bbox_to_anchor=(.5, 1.008),
                          frameon=False, ncol=len(anchors), handlelength=2.0,
                          columnspacing=.95, handletextpad=.45, fontsize=8.95, borderaxespad=.3)
            if i % 2 == 0:
                ax.set_ylabel("True relative transformed residual", fontsize=9.7)
        _save(fig, root, "convergence")
    return picks


def _fmt(x, spec=".3f"):
    return "—" if x is None else format(x, spec)


def _matrix(methods, rows, root, storage):
    """Print actual numbers, with a separate shading scale per metric."""
    labels = ["Poisson", "Conv.–diff.", "Birth–death", "Jordan"]
    if storage:
        panels = (("Peak TT rank of the basis vectors", "peak_basis_rank", ".0f"),
                  ("Peak Krylov basis storage (MiB)", "basis_MiB", ".1f"))
    else:
        panels = (("Final true relative transformed residual", "residual", ".1e"),
                  ("Net time to convergence (s)", "accepted_s", ".3f"))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 1.05+.353*len(methods)))
        fig.subplots_adjust(left=.157, right=.986, wspace=.092,
                            top=1.-.83/fig.get_figheight(), bottom=.15/fig.get_figheight())
        for j, (ax, (title, name, spec)) in enumerate(zip(axes, panels)):
            def value(case, arm):
                row = rows.get((case, arm), {})
                if name == "accepted_s":
                    return row.get("online_s") if row.get("converged") else None
                return row.get(name)
            arr = np.array([[value(c, s) for c in CASES] for s in methods], dtype=float)
            valid = np.isfinite(arr)
            tint = np.log10(np.maximum(arr, 1.e-16)) if name != "peak_basis_rank" else arr.copy()
            if valid.any():
                t = tint[valid]
                tint[valid] = .035+.465*(t-t.min())/max(1.e-12, t.max()-t.min())
            ax.imshow(tint, aspect="auto", interpolation="none", cmap="Blues", vmin=0., vmax=1.)
            ax.set_xticks(range(4), labels, fontsize=10.)
            ax.set_yticks(range(len(methods)), [_label(s) if not j else "" for s in methods], fontsize=10.4)
            ax.xaxis.tick_top()
            ax.set_title(title, fontsize=11.5, pad=11)
            ax.tick_params(axis="both", which="both", length=0, pad=6)
            for i, method in enumerate(methods):
                for k in range(4):
                    ax.text(k, i, _fmt(arr[i, k] if valid[i, k] else None, spec),
                            color="#142232" if valid[i, k] else "#77818d",
                            ha="center", va="center", fontsize=9.65)
                if i < len(methods)-1:
                    ax.axhline(i+.5, lw=.7, color="#97a6b4" if method in ("dgmres40", "q4") else "white")
            for x in (.5, 1.5, 2.5):
                ax.axvline(x, lw=.9, color="white")
            for sp in ax.spines.values():
                sp.set_edgecolor("#a9b7c1")
                sp.set_linewidth(.6)
        _save(fig, root, "storage" if storage else "comparison")


def _common(groups,root):
    methods=('dgmres','dgmres40','two8','two16')
    rows=[]
    for c in CASES:
        for m in methods:
            r=groups.get(c,{}).get(m,{})
            if r.get('status')=='verification_mismatch':
                return []
            hit=next((t for t in r.get('trace',[]) if t['residual']<=1.e-5),None)
            if hit is None:
                return []
            peak=max(t['basis_bytes'] for t in r['trace'] if t['step']<=hit['step'])
            rows.append(dict(case=c,method=m,step=hit['step'],seconds=hit['seconds'],
                             residual=hit['residual'],peak_basis_MiB=peak/MIB))
    with plt.rc_context(RC):
        fig,axes=plt.subplots(1,2,figsize=(10.55,5.5))
        fig.subplots_adjust(left=.163,bottom=.11,top=.806,right=.979,wspace=.1)
        fig.suptitle(r'First measured relative transformed residual $\leq 10^{-5}$',y=.985,fontsize=14.)
        names=['DGMRES','DGMRES(40)',r'TT-sDGMRES, $p=8$',r'TT-sDGMRES, $p=16$']
        handles=[]
        colors=['#24272b','#245e91','#20765c','#bf4a1c']
        markers=['o','s','D','^']
        for i in range(4):
            handles.append(Line2D([],[],marker=markers[i],color=colors[i],lw=1.15,ms=4.9,
                                  mfc='white' if i<3 else colors[i],label=names[i]))
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.942),ncol=4,
                   fontsize=10.25,frameon=False,columnspacing=2.)
        for j,ax in enumerate(axes):
            ax.set_title(('Cumulative solve time (s)','Peak basis storage (MiB)')[j],fontsize=11,pad=8)
            if j:
                ax.set_xscale('log')
                ax.set_xlim(1,320000)
                ax.set_xticks([1,10,100,1000,10000,100000])
            else:
                ax.set_xlim(0,9.3)
                ax.set_xticks(range(9))
            ax.set_ylim(3.49,-.49)
            ax.set_yticks(range(4), [] if j else ['Neumann–Poisson','Convection–diffusion','Birth–death','Jordan'])
            ax.tick_params(axis='y',length=0,pad=9,labelsize=10.6)
            ax.tick_params(axis='x',labelsize=10,top=False)
            ax.grid(axis='x',color='.85',linestyle=':',lw=.68)
            for y in (.5,1.5,2.5):
                ax.axhline(y,color='.78',lw=.55)
            for k,row in enumerate(rows):
                i=k%4
                y=k//4+.213*(i-1.5)
                x=row['peak_basis_MiB' if j else 'seconds']
                label=(f'{x:,.0f}' if x>=1000 else f'{x:,.2f}') if j else f'{x:.3f}'
                ax.plot([1 if j else 0,x],[y,y],color=colors[i],lw=1.,alpha=.85)
                ax.plot(x,y,marker=markers[i],ms=4.8,mew=.92,mfc='white' if i<3 else colors[i],color=colors[i])
                ax.annotate(label,(x,y),xytext=(6,0),textcoords='offset points',va='center',
                            color=colors[i],fontsize=9.45)
        _save(fig,root,"matched")
    return rows


def _status(row):
    if row["status"] == "converged" and not row["converged"]:
        return "复核未达标"
    if row["status"] == "verification_mismatch":
        return "终值复核不一致"
    if row["status"] == "memory_limit":
        return "内存上限"
    return STATUS.get(row["status"], row["status"])


def _notes(groups, methods, rows, rankings, picks, tol):
    sample = next(iter(next(iter(groups.values())).values()))
    size = sample.get("problem", {}).get("shape", ())
    shape = (f"${size[0]}^{{{len(size)}}}$ = {math.prod(size):,}" if size and len(set(size)) == 1
             else str(tuple(size)) if size else "见原始记录")
    n = sum(r["converged"] for r in rows.values())
    cfg = sample.get("config", {})
    limit = cfg.get("maxit", sample.get("maxit"))
    seconds = cfg.get("seconds", sample.get("seconds_limit"))
    lines = ["# 四个奇异线性系统上的 DGMRES 与 TT-sDGMRES", "",
             f"问题规模为 {shape}。在 {_device(sample)} 上记录 {len(rows)} 组，其中 {n} 组通过收敛检验。"
             f"每个配置运行一次，停止容差为 {tol:.0e}。"]
    if limit and seconds:
        lines[-1] += f"每组至多 {limit} 个修正方向或 {seconds:g} 秒。"
    if len(rows) < len(CASES)*len(LABELS):
        lines += ["", f"本次只收到计划中 {len(CASES)*len(LABELS)} 组记录的部分数据。缺失的配置不参加比较。"]
    accepted = [r for r in rankings if r["target"] == "accepted"]
    all_tt = [r for r in accepted if r["rank"] and r["method"] not in DENSE]
    if all_tt:
        win = all_tt[0]
        lines += ["", f"四个算例都收敛的 TT 方案中，**{win['method']}** 的相对耗时几何平均值最小"
                  f"（{win['geomean_vs_fastest']:.3f}）。"]
        for key, label in (("dgmres", "不重启 DGMRES"), ("dgmres40", "DGMRES(40)")):
            speedup = win["geomean_speedup_vs_"+key]
            if speedup:
                lines[-1] += f"相对{label}的几何平均加速比为 {speedup:.3f}。"
    else:
        lines += ["", "尚无 TT 方案在四个算例上都通过收敛检验，因此未排出跨四例的 TT 方案总名次。"]
    if len(groups)==4:
        for target in ("1e-08","1e-07","1e-06","1e-05","1e-04","1e-03","1e-02","1e-01"):
            qualified=[r for r in rankings if r["target"]==target and r["rank"] and r["method"] not in DENSE]
            if qualified:
                winner=qualified[0]
                lines += ["",f"在表中考察的各级残差中，同一 TT 方案在四例全部达到的最严格阈值为 {target}。"
                          f"共有 {len(qualified)} 种 TT 配置在四例都达到该阈值，首次实测达标时间的几何平均值最小的是 **{winner['method']}**。"
                          "正式停止容差仍为 $10^{-8}$。"]
                break
    lines += ["", "## 各算例的结果", "",
              "每例优先列出收敛耗时最短的 TT 方案。若全部 TT 方案均未收敛，改列最低实测残差对应的方案。"
              "加速比只在两种方法都收敛时计算，取不重启 DGMRES 的净时间除以该方案的净时间。", "",
              "|算例|DGMRES（秒）|DGMRES(40)（秒）|TT 方案|停止原因|TT 净时间（秒）|最低实测残差|加速比|",
              "|---|---:|---:|---|---|---:|---:|---:|"]
    for case, row in picks.items():
        def base(arm):
            rec = rows.get((case, arm))
            if not rec:
                return "—"
            return _fmt(rec["online_s"]) if rec["converged"] else "未收敛"
        lines.append(f"|{CASES[case][1]}|{base('dgmres')}|{base('dgmres40')}|{row['method']}|"
                     f"{_status(row)}|{_fmt(row['online_s'])}|{_fmt(row['best_residual'], '.3e')}|"
                     f"{_fmt(row['speedup_vs_dgmres'])}|")
    lines += ["", "![基线、单侧选列和各例所列 TT 方案](convergence.png)", "",
              "![终值残差和收敛时间](comparison.png)", "", "## 四例计时排名", "",
              "同一算例内，将每种收敛方法的净时间除以最快收敛方法的净时间，再对四个比值取几何平均。"
              "相对耗时越小越好。四例都收敛才计算总名次。各列给出收敛所用的净时间（秒）。", ""]
    def timing_table(data):
        lines.extend(["|名次|方法|达标例数|Poisson|对流扩散|生灭过程|Jordan|相对耗时|",
                      "|---:|---|---:|---:|---:|---:|---:|---:|"])
        for entry in data:
            cells = "|".join(_fmt(entry[c+"_s"]) for c in CASES)
            lines.append(f"|{entry['rank'] or '—'}|{entry['method']}|{entry['n_reached']}/4|{cells}|"
                         f"{_fmt(entry['geomean_vs_fastest'])}|")
    timing_table(accepted)
    lines += ["", "## 首次达到相同真实残差的时间", "",
              "只取首次实测达到相应残差的累计净时间（秒），不在相邻检查点之间插值。"
              "这个时间可能早于求解器正式停止的时间。破折号表示没有达标记录。"
              "各级残差的步数、时间与相对 DGMRES 的加速比见 [首次达标记录](targets.csv)。"]
    for target in dict.fromkeys(("1e-04", "1e-05", "1e-06", f"{tol:.0e}")):
        lines += ["", f"### 真实相对变换残差不超过 {target}", ""]
        if target=="1e-05" and (len(groups)==4 and all(
                any(r["method"]==m and r["target"]==target and r["rank"] for r in rankings)
                for m in ("dgmres","dgmres40","two8","two16"))):
            lines += ["![四例共同精度下的首次实测达标时间和基存储](matched.png)","",
                      "图中统计首次达标及之前检查点的最大基存储，原始数值见 [matched.csv](matched.csv)。"
                      "这里按保存的残差轨迹回看，求解器实际仍按原容差运行。",""]
        timing_table([r for r in rankings if r["target"] == target])
    lines += ["", "## 方法与统计口径", "", "|方法代号|设置|", "|---|---|"]
    for s in methods:
        lines.append(f"|{s}|{LABELS.get(s, (s, s))[1]}|")
    lines += ["", "除两种 DGMRES 外，表中均为不重启 TT-sDGMRES。双侧草图、缩减草图行数与张量积投影各组均以 q4 为基础。"
              "辅助选列时，若历史方向多于候选数 $p$，保留最近两个方向，从其余方向无放回均匀抽取 $p-2$ 个，"
              "再按辅助最小二乘系数绝对值选取四个方向。候选抽样使用种子 20261214，主最小二乘仍使用全部方向。"
              "投影宽度是各维的目标值。Jordan 算例保留完整的首模。实际维数见 summary.csv 的 reduced_dims 列。", "",
              r"曲线使用原空间真实相对变换残差 $\|A^a(b-Ax_k)\|_2/\|A^ab\|_2$。"
              "前三个算例的指标为 1，Jordan 算例的指标为 3。横轴步数表示累计修正方向数。"
              "每条曲线从零初值出发，仅连接实测点。横虚线表示停止容差。横轴超过 35 秒的时间图在 1 秒以内用线性刻度，在 1 秒以上用对数刻度。"
              "TT 方案要求草图残差与真实残差同时达标。终值独立复核不一致的记录不参与排名。", "",
              "累计净时间计入求解器初始化、投影构造、迭代、解重构、映回原空间和必要的停止检验。"
              "额外诊断和终值独立复核单列。各表的终值和最低值均为真实残差。相对解误差只对有参考解的算例报告。", "",
              "## 算例构造", "",
              r"各维长度均为 12，$L=D^\top D$，$D$ 为一阶前向差分矩阵。记 $B(u,v)$ 为反射边界生灭过程的负行生成矩阵，上、下对角元分别为 $-u,-v$，对角元由各行和为零确定。记 $f(c)_i=\exp[-10((i+1/2)/12-c)^2]$，$0\le i<12$。", "",
              r"1. Neumann–Poisson 取七个 $144L$ 的 Kronecker 和，右端为 $f(0.5)^{\otimes 7}$。中心对称使每维 Krylov 空间至多为六维，p8 与 p11 的实际维数相同。",
              r"2. 奇异对流扩散取 $B(14.4,14.4+12\beta_j)$ 的 Kronecker 和，$\beta_j$ 从 0.5 到 1 等距分布。右端为 $f(0.35)^{\otimes 7}$。",
              r"3. 独立生灭过程取 $B(\lambda_j,1)$ 的 Kronecker 和，$\lambda_j$ 从 0.5 到 1.2 等距分布。只要有一维处于满状态，右端分量就为 1，其余为 0。",
              r"4. Jordan 算例保留首模的九维正则块与三维幂零块。正则块为单位阵加上形状 $(9,12,\ldots,12)$ 的七维无尺度 Neumann 差分算子，幂零块为 $J_3(0)\otimes I$。用秩一归一化高斯乘积作正则块上的参考解，另在右端加入单位范数的三级广义零空间分量。投影方向由右端展开构造。", "",
              r"使用双精度、零初值和固定算法种子 20261114。TT 截断容差 $10^{-8}$，内部秩上限 200，超限截到 200 继续。每 10 步、小问题达到容差或到达预算时核验原问题。达到时间预算后，完成当前候选解重构与核验，所以记录时间可能高于 1000 秒。", "",
              "## 存储与 TT 秩", "",
              "基存储列统计保留的 Krylov 基向量占用的峰值空间。TT 方法按各核的双精度元素数计，投影组在降维空间存基。"
              "基存储与包含工作区和临时张量的峰值显存分开记录。每个基向量取内部 TT 秩的最大值，再对所有基向量求均值与峰值。"
              "全向量 DGMRES 可将部分基向量存至主机内存，数据传输计入净耗时。", "",
              "![基向量峰值秩与峰值存储](storage.png)"]
    corrected = [r for group in groups.values() for r in group.values() if r["config"].get("only")]
    if corrected:
        lines+=["","### 展开矩阵的秩上限","",
                "以下配置首次运行时，KRP 已取满可用方向但局部误差抽检未通过。补跑保留到达上限时的所有方向，逐次记录未通过次数，再按原问题的真实残差检验。表中只计补跑时间。","",
                "|算例|方案|构基时未通过次数|解重构时未通过次数|","|---|---|---:|---:|"]
        for r in corrected:
            st=r["stats"]
            lines.append(f"|{CASES[r['case']][1]}|{r['method']}|{st['local_round_stats'].get('natural_cap_failures',0)}|{st['final_round_stats'].get('natural_cap_failures',0)}|")
    offloaded = [row for row in rows.values() if row["host_basis_MiB"]]
    if offloaded:
        lines += ["", "### 全向量基的存储位置", "", "以下耗时包含主机与显卡之间的数据传输，不能将其时间差全归因于算法。", "", "|算例|方法|保存在主机内存的基（MiB）|全部基（MiB）|", "|---|---|---:|---:|"]
        for row in offloaded:
            lines.append(f"|{CASES[row['case']][1]}|{row['method']}|{row['host_basis_MiB']:.2f}|"
                         f"{_fmt(row['basis_MiB'], '.2f')}|")
    for c, group in groups.items():
        lines += ["", f"## {CASES[c][1]}", "",
                  "|方法|停止原因|步数|净时间（秒）|终值|最低值（步）|相对解误差|基秩均值 / 峰值|基存储（MiB）|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for s in group:
            row = rows[c, s]
            rank = (_fmt(row["mean_basis_rank"], ".1f") + " / " + str(row["peak_basis_rank"])
                    if row["peak_basis_rank"] else "—")
            best = (_fmt(row["best_residual"], ".3e") + f"（{row['best_step']}）"
                    if row["best_step"] is not None else "—")
            lines.append(f"|{s}|{_status(row)}|{_fmt(row['steps'], '.0f')}|{_fmt(row['online_s'])}|"
                         f"{_fmt(row['residual'], '.3e')}|{best}|{_fmt(row['rel_error'], '.3e')}|"
                         f"{rank}|{_fmt(row['basis_MiB'], '.2f')}|")
        lines += ["", f"[分组收敛曲线 PDF](convergence_{c}.pdf)", "",
                  f"![{CASES[c][1]} 按迭代步和净时间比较](convergence_{c}.png)"]
    lines += ["", "## 数据文件", "",
              "[汇总表](summary.csv) · [四例排名](ranking.csv) · [达标时间](targets.csv) · "
              "[真实残差轨迹](trace.csv) · [各基向量的内部秩](ranks.csv) · [原始记录](records.json)", "",
              "[收敛总图](convergence.pdf) · [终值与时间](comparison.pdf) · [秩与存储](storage.pdf)"]
    return "\n".join(lines)+"\n"


def report(records, root):
    """Write the matched results, figures and Chinese report to root."""
    groups, methods = _order(records)
    runs = [r for group in groups.values() for r in group.values()]
    tolerances = {r.get("config", {}).get("tol", 1.e-8) for r in runs}
    if len(tolerances) != 1:
        raise ValueError("Inconsistent stopping tolerances")
    tol = tolerances.pop()
    rows, ranks, traces = {}, [], []
    for r in runs:
        case, arm = r["case"], r["method"]
        basis = _basis(r)
        ranks.extend(basis)
        rows[case, arm] = _summary(r, basis, tol)
        traces.extend(dict(case=case, method=arm, **t) for t in r.get("trace") or [])
    hits, rankings = _ranking(groups, methods, rows, tol)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root/"records.json").write_text(json.dumps(runs, ensure_ascii=False, allow_nan=False, indent=2),
                                     encoding="utf8")
    tables = dict(summary=list(rows.values()), trace=traces, ranks=ranks,
                  targets=hits, ranking=rankings)
    matched=_common(groups,root)
    if matched:
        tables["matched"]=matched
    for key, data in tables.items():
        _csv(root, key+".csv", data)
    picks = _overview(groups, rows, root, tol)
    _matrix(methods, rows, root, storage=False)
    _matrix(methods, rows, root, storage=True)
    for case, group in groups.items():
        _details(case, group, root, tol)
    (root/"README.md").write_text(_notes(groups, methods, rows, rankings, picks, tol), encoding="utf8")
    figures = ["convergence", "storage", "comparison"] + ["convergence_"+case for case in groups]
    if matched:
        figures.append("matched")
    files = ["README.md", "records.json"] + [key+".csv" for key in tables]
    files.extend(stem+"."+ext for stem in figures for ext in ("png", "pdf"))
    with zipfile.ZipFile(root/"four_suite.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for filename in files:
            z.write(root/filename, filename)
    return tables["summary"]
