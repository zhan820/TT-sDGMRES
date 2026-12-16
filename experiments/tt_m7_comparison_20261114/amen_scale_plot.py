"""Measured solve times. This script never starts a solver.

python amen_scale_plot.py [--input PATH] [--axis both|d|n]
python amen_scale_plot.py --axis n --fixed-d 5 --n-values 4 8 16 32

Use the median time to first reach the common solution-error target at
every point. Continued sweeps are reported separately in the sweep audit.
Empty groups break the curve, including at absent intermediate grid sizes.
time_d combines both grids whenever mode-size records are available. The
two rows use linear dimension ticks and equal-spaced doubling mode sizes.
"""
import argparse
import csv
import json
import logging
import math
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, NullLocator


HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parents[1] / "output" / "experiments" / HERE.name / "highdim" / "amen_equal"
CASES = {"neumann": "Neumann–Poisson", "repair": "Machine repair",
         "convection": "Convection–diffusion"}
METHODS = {
    "tt_sdgmres": dict(label="TT-sDGMRES", color="blue", marker="^", ms=2.60),
    "amen": dict(label="AMEn", color="black", marker="d", ms=2.65),
}
TOL = 1.e-6
RC = {"font.family": ["cmr10", "DejaVu Serif", "Arial"], "mathtext.fontset": "cm",
      "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
      "font.size": 9.95, "axes.linewidth": .398, "pdf.fonttype": 42, "svg.fonttype": "none",
      "path.simplify": False, "lines.scale_dashes": False}


def read_records(root):
    if (root/'gap'/'matched').is_dir():
        paths=list((root/'matched').glob('repair_*.json'))+list((root/'gap'/'matched').glob('*.json'))
    else:
        paths=list(root.glob('*.json'))
    for path in sorted(paths):
        r=json.loads(path.read_text(encoding='utf-8-sig'))
        if r.get('case') in CASES and r.get('method') in METHODS:
            r['file']=path.relative_to(root).as_posix()
            yield r


def load(root,field='seconds'):
    records = {}
    for row in read_records(root):
        path=Path(row['file'])
        if not isinstance(row, dict) or row.get("case") not in CASES:
            continue
        if row.get("method") not in METHODS or not {"n", "d", "seed"} <= row.keys():
            continue
        group = row["case"], row["method"], int(row["n"]), int(row["d"])
        seed = int(row["seed"])
        samples = records.setdefault(group, {})
        if seed in samples:
            raise ValueError(f"Duplicate result for {group}, seed {seed}")
        elapsed = None
        if row.get("success") is True:
            error = float(row["solution_rel"])
            if not math.isfinite(error) or error < 0:
                raise ValueError(f"Invalid relative solution error in {path.name}")
            if error <= TOL:
                elapsed = float(row[field])
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError(f"Invalid solver time in {path.name}")
        samples[seed] = elapsed
    return records


def collect(records, axis, fixed, values):
    measurements = {}
    present = False
    for case in CASES:
        rows = measurements[case] = {}
        for method in METHODS:
            ys = rows[method] = []
            for x in values:
                n, d = (fixed, x) if axis == "d" else (x, fixed)
                samples = records.get((case, method, n, d), {})
                present |= bool(samples)
                times = [t for t in samples.values() if t is not None]
                if len(times)!=len(samples):
                    times=[]
                ys.append(median(times) if times else math.nan)
                if samples and (len(times) < 3 or len(times) != len(samples)):
                    print(f"{case} {method} n={n} d={d}: {len(times)}/{len(samples)} at target")
    return measurements if present else None


def time_scale(rows, positions):
    """Leave room for the in-panel legend, including for near-flat series."""
    vals = [math.log10(y) for series in rows.values() for y in series if math.isfinite(y)]
    if not vals:
        return -2., 1.
    low, top = min(vals), max(vals)
    pad = max(.085 * (top - low), .09)
    lower, upper = low - pad, top + pad
    # A narrow range still needs two labelled decades. Add the nearest
    # missing decade instead of leaving most of the plot empty above it.
    while math.floor(upper) - math.ceil(lower) < 1:
        left = math.ceil(lower) - 1.055
        right = math.floor(upper) + 1.055
        if lower - left <= right - upper:
            lower = left
        else:
            upper = right
    # The longer preconditioning label covers 82% of the frame.
    # Include marks and adjoining segments at the legend's right edge.
    boundary = positions[0] + .91 * (positions[-1] - positions[0])
    for series in rows.values():
        for i, (x, y) in enumerate(zip(positions, series)):
            if not math.isfinite(y):
                continue
            height = math.log10(y)
            if x > boundary:
                if positions[i - 1] > boundary or not math.isfinite(series[i - 1]):
                    continue
                s = (boundary - positions[i - 1]) / (x - positions[i - 1])
                height = (1 - s) * math.log10(series[i - 1]) + s * height
            upper = max(upper, lower + (height - lower) / .724)
    return lower, upper


def panel(ax, title, axis, values, rows, *, panel_id=None, fixed=None):
    positions = values if axis == "d" else list(range(len(values)))
    margin = .1 * (positions[-1] - positions[0])
    ax.set_xlim(positions[0] - margin, positions[-1] + margin)
    ax.set_xticks(positions, [f"{x:,}" for x in values])
    ax.xaxis.set_minor_locator(NullLocator())
    xlabel = r"$d$" if axis == "d" else r"$n_i$"
    if fixed is not None:
        xlabel += (rf"  $(n_i={fixed})$" if axis=="d" else rf"  $(d={fixed})$")
    ax.set_xlabel(xlabel, labelpad=2.0)
    ax.set_ylabel("Time (s)", labelpad=1.6)
    heading = f"({panel_id})  {title}" if panel_id else title
    ax.set_title(heading, pad=7., fontsize=10.0, fontfamily="STIXGeneral")
    lower, upper = time_scale(rows, positions)
    ax.set_yscale("log")
    stride = max(1, math.ceil((upper - lower) / 6))
    exponents = range(math.ceil(lower / stride) * stride, math.floor(upper) + 1, stride)
    ax.set_yticks([10.**k for k in exponents], [rf"$10^{{{k}}}$" for k in exponents])
    ax.set_ylim(10.**lower, 10.**upper)
    ax.yaxis.set_minor_locator(LogLocator(base=10., subs=range(2, 10), numticks=30))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(which="both", direction="in", right=True, top=True,
                   color=".5", width=.2, length=4.2, pad=2.2)
    ax.tick_params(which="minor", length=2.8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", lw=.398, color=".75", ls=(0, (2.99, 2.99)))
    for method, style in METHODS.items():
        options=dict(style)
        if method=='tt_sdgmres' and title!=CASES['repair']:
            options['label']='TT-sDGMRES (PC)'
        ax.plot(positions, rows[method], ls="-", lw=.797, mew=.70,
                solid_capstyle="butt", **options)
    legend = ax.legend(loc="upper left", frameon=True, fancybox=False, facecolor="white",
                       edgecolor="black", framealpha=1, fontsize=9.2, borderpad=.32,
                       borderaxespad=.44, labelspacing=.22, handlelength=1.87, handletextpad=.32)
    legend.get_frame().set_linewidth(.398)


def sweep_medians(root):
    """Keep the three continued runs separate from the primary comparison."""
    source = root/'sweep_audit'/'sweeps.csv'
    if not source.exists():
        return []
    with source.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    seeds = {20261114, 20261115, 20261116}
    assert len(rows) == 24 and {(int(r['seed']),int(r['sweep'])) for r in rows} == {
        (s,k) for s in seeds for k in range(8)}
    med = []
    for k in range(1,8):
        runs = [r for r in rows if int(r['sweep']) == k]
        for r in runs:
            assert (int(r['backward']),int(r['forward'])) == (15,16)
            assert (r['native_last']=='True') == (k==7)
            assert (float(r['solution_rel'])<=TOL) == (k>=3)
        med.append(dict(sweep=k, **{c:median(float(r[c]) for r in runs)
                        for c in ('sweep_s','net_s','monitored_s','solution_rel','rank')}))
        times = [float(r['net_s']) for r in runs]
        med[-1].update(seconds=med[-1]['net_s'], min_s=min(times), max_s=max(times))
    return med


def sweep_table(root, med):
    """A typeset three-rule table, with one independent median per column."""
    folder = root/'sweep_audit'
    width, height = 412., 204.
    with mpl.rc_context({**RC,'mathtext.fontset':'stix'}), TemporaryDirectory(dir=folder) as tmp:
        fig = plt.figure(figsize=(width/72, height/72))
        def label(x, y, text, size=10.5, family='STSong', align='center'):
            fig.text(x/width, y/height, text, va='center', ha=align, fontsize=size,
                     fontfamily=family, color='black')
        try:
            label(206, 190, r'Neumann–Poisson 算例（$20^{16}$）中 AMEn 的逐轮扫描结果', 11.7)
            for y, lw in [(176,.85),(154,.48),(30,.85)]:
                fig.add_artist(mpl.lines.Line2D([8/width,404/width],[y/height]*2,
                               transform=fig.transFigure, lw=lw, color='black',solid_capstyle='butt'))
            xs = (35,103,185,279,370)
            for x, name in zip(xs, ('轮次','本轮耗时 (s)','累计耗时 (s)','相对解误差','最大 TT 秩')):
                label(x,165,name)
            for row in med:
                k = row['sweep']
                mantissa, exp = f"{row['solution_rel']:.2e}".split('e')
                cells = (str(k),f"{row['sweep_s']:.3f}",f"{row['net_s']:.3f}",
                         rf"${mantissa}\times 10^{{{int(exp)}}}$",str(int(row['rank'])))
                for x, val in zip(xs, cells):
                    label(x,144.5-(k-1)*17.5,val,11.,'Times New Roman')
            label(8,15,r'各列取三次复跑的中位数。第 3 轮首次达到 $10^{-6}$ 的精度要求，第 7 轮满足 AMEn 内部停止条件。',
                  8.6,align='left')
            for ext in ('pdf','png','svg'):
                fig.savefig(Path(tmp)/('sweeps.'+ext),dpi=600,facecolor='white')
        finally:
            plt.close(fig)
        for ext in ('pdf','png','svg'):
            (Path(tmp)/('sweeps.'+ext)).replace(folder/('sweeps.'+ext))


def draw(root, axis, fixed, values, records, suffix='', *, neumann_only=False, n_grid=None):
    if len(values) < 2 or values != sorted(set(values)) or min(values) < 2 or fixed < 2:
        raise ValueError("Use at least two ascending, distinct sizes and n,d >= 2")
    data = collect(records, axis, fixed, values)
    if data is None:
        return False
    stem = "time_" + axis + suffix
    cases = CASES
    width, foot = 573, 15 if axis=='d' else 0
    if neumann_only:
        assert axis=='d' and not suffix
        cases = {'neumann': CASES['neumann']}
        stem, width, foot = 'neumann_d', 196, 29
    grids = [(axis, fixed, values, data)]
    if n_grid is not None:
        assert axis=='d' and not neumann_only
        fixed_d, sizes = n_grid
        if len(sizes)<2 or sizes != sorted(set(sizes)) or min(sizes)<2 or fixed_d<2:
            raise ValueError("Use at least two ascending, distinct sizes and d >= 2")
        by_n = collect(records, 'n', fixed_d, sizes)
        if by_n is not None:
            grids.append(('n', fixed_d, sizes, by_n))
    height = 180*len(grids) + foot
    groups = []
    with mpl.rc_context(RC), TemporaryDirectory(dir=root) as tmp:
        # The SIAM reference has a 139.7 x 125.3 pt plotting area per panel.
        fig = plt.figure(figsize=(width / 72, height / 72))
        try:
            for j, (mode, param, xs, points) in enumerate(grids):
                bottom = 31 + foot + 180*(len(grids)-1-j)
                ids = []
                for i, (case, title) in enumerate(cases.items()):
                    key = chr(ord('a') + j*len(cases) + i)
                    ids.append(key)
                    ax = fig.add_axes([(43+i*190)/width, bottom/height, 139.7/width, 125.3/height])
                    panel(ax, title, mode, xs, points[case],
                          panel_id=key if len(grids)>1 else None,
                          fixed=param if len(grids)>1 else None)
                groups.append(ids)
            if foot:
                if neumann_only:
                    note = (r'Median time to relative solution error' '\n'
                            r'$\leq 10^{-6}$ over three runs.')
                else:
                    note = r'Median time to relative solution error $\leq 10^{-6}$ over three runs.'
                fig.text(.5, (foot/2+1.5)/height, note, ha='center', va='center',
                         fontsize=8.1 if neumann_only else 8.6, fontfamily='STIXGeneral')
            fig.canvas.draw()
            # Leave the legend area free of paths, also in editable vector files.
            for ax in fig.axes:
                box = ax.get_legend().get_window_extent().transformed(ax.transAxes.inverted())
                for line in ax.get_ygridlines():
                    y = line.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted()).y0
                    if box.y0 <= y <= box.y1:
                        line.set_xdata([box.x1,1.])
            if len(cases)>1 and os.environ.get('FIGURE_QA_DIR'):
                from audit_panel_alignment import require_matplotlib_panel_alignment
                qa = Path(os.environ['FIGURE_QA_DIR'])
                qa.mkdir(exist_ok=True, parents=True)
                require_matplotlib_panel_alignment(fig,json_out=qa/(stem+'.alignment.json'),
                                                   panel_ids=[i for row in groups for i in row],
                                                   row_groups=groups,
                                                   column_groups=[list(col) for col in zip(*groups)] if len(grids)>1 else [],
                                                   tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
            for ext in ("pdf", "png", "svg"):
                fig.savefig(Path(tmp) / f"{stem}.{ext}", dpi=600, facecolor="white")
        finally:
            plt.close(fig)
        for ext in ("pdf", "png", "svg"):
            file = f"{stem}.{ext}"
            (Path(tmp) / file).replace(root / file)
    print(f"Saved {stem}.pdf, {stem}.svg and {stem}.png in {root}")
    return True


def summarize(root):
    names={'neumann':'Neumann–Poisson','repair':'设备维修','convection':'奇异对流扩散'}
    seeds={20261114,20261115,20261116}
    keys=('seconds','monitored_s','solution_rel','steps','rank','peak_rank','eta','projection_s',
          'extra_reconstruction_s','check_s','check_only_s','null_rel')
    rows=list(read_records(root))
    indexed={}
    for r in rows:
        c,m,n,d=r['case'],r['method'],r['n'],r['d']
        assert r['tol']==1.e-6 and r['threads']==1 and r['rank_cap']==600 and not r['config']['smoke']
        assert r['config']['heat_pc']==(c!='repair')
        if c!='repair':
            assert r['config']['heat_order']==11
        if r['success']:
            assert r['steps']==r['trace'][-1]['step']
            assert all(a['solution_rel']>1.e-6 for a in r['trace'][:-1])
            assert max(r['solution_rel'],r['trace'][-1]['solution_rel'])<=1.e-6
            assert r['projection_count']==1
            assert abs(r['monitored_s']-r['seconds']-r['extra_reconstruction_s']-r['check_s'])<1e-6
        r['reference']=r['ref_checks']['method']
        r['ref_centered_rel']=r['ref_checks']['centered_rel']
        r['ref_refinement_rel']=r['ref_checks'].get('refinement_rel')
        r['amen_eps']=r['config']['amen_eps'] if m=='amen' else None
        r['heat_pc']=c!='repair' and m=='tt_sdgmres'
        indexed.setdefault((c,n,d,m),{})[r['seed']]=r
    def write(name,fields,entries):
        with (root/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
            writer.writeheader()
            writer.writerows(entries)
    write('runs.csv',('case','n','d','size','method','seed','status','success',*keys,'reference',
                      'ref_centered_rel','ref_refinement_rel','heat_pc','pc_setup_s','pc_apply_s',
                      'amen_eps','cpu','threads','torch_version','file','error'),rows)
    write('traces.csv',('case','n','d','method','seed','step','solution_rel','rank','basis_rank',
                        'seconds','monitored_s','scheduled','sketch_residual','local_residual'),
          (dict(p,**{k:r[k] for k in ('case','n','d','method','seed')}) for r in rows for p in r.get('trace',[])))
    stats={}
    for group,samples in indexed.items():
        c,n,d,m=group
        ok=[x for x in samples.values() if x['success']]
        data=dict(case=c,n=n,d=d,method=m,successes=len(ok),count=len(samples))
        if set(samples)==seeds and len(ok)==3:
            data.update({k:median(t[k] for t in ok) for k in keys},min_s=min(t['seconds'] for t in ok),
                        max_s=max(t['seconds'] for t in ok),worst_error=max(t['solution_rel'] for t in ok))
        stats[group]=data
    write('medians.csv',('case','n','d','method','successes','count',*keys,'min_s','max_s','worst_error'),stats.values())
    if len(rows)!=162:
        return
    assert len(stats)==54 and all(set(r)==seeds for r in indexed.values())
    assert all(len({r['source_sha256'] for r in rows if r['case']==c})==1 for c in names)
    print('Measured',len(rows),'at target',sum(r['success'] for r in rows),'max verification discrepancy',
          max(abs(r['pre_error']-r['solution_rel']) for r in rows if r['success']))
    audit = sweep_medians(root)
    if audit:
        sweep_table(root,audit)
    md=['# AMEn 与 TT-sDGMRES 的求解时间','',
        '在 AMD Ryzen 5 6600H 上采用单线程、双精度计算。每个规模用三个预定种子 20261114、20261115 和 20261116，交替运行两种方法。TT-sDGMRES 每步检查，AMEn 每次完整扫描后检查。图表均记录相对解误差首次达到 10⁻⁶ 的时间。仅当三个种子都达标时报告耗时中位数。','',
        '蓝色三角形表示 TT-sDGMRES，黑色菱形表示 AMEn。PC 表示使用指数和预条件器。用时以秒计，包含预条件器构造和应用、正常重构、末次谱投影，扣除专为比较解误差而增加的检查和中间重构。括号内为三个种子的最小、最大时间。','']
    md += ['## 不同维数和单维规模下的求解时间','',
           '![三类算例的六幅求解时间对比图](time_d.png)','',
           '上排（a）至（c）固定每维大小为 20，维数依次为 4、8、12、16、20。'
           '下排（d）至（f）固定维数为 5，每维大小依次为 4、8、16、32。各列从左到右依次为 Neumann–Poisson、设备维修和奇异对流扩散。','',
           '[六联图 PDF](time_d.pdf) · [可编辑的 SVG](time_d.svg) · [含误差检测时间的六联图](time_d_monitored.pdf)','']
    for axis,combos in [('d',[(20,d) for d in (4,8,12,16,20)]),('n',[(n,5) for n in (4,8,16,32)])]:
        md += ['## '+('上排（a）至（c）　固定每维大小，改变维数' if axis=='d' else '下排（d）至（f）　固定五维，改变单维规模'),'']
        if axis=='d' and audit:
            md += [f'[Neumann–Poisson 单图](neumann_d.pdf) 中，AMEn 在 16 维时于第 3 轮首次达标（{stats["neumann",20,16,"amen"]["seconds"]:.3f} 秒）。','']
        md += ['|算例|规模|AMEn 时间|TT-sDGMRES 时间|AMEn 解误差|TT-sDGMRES 解误差|',
               '|---|---|---:|---:|---:|---:|']
        for c in names:
            for n,d in combos:
                pair=[stats[c,n,d,m] for m in ('amen','tt_sdgmres')]
                clock=[f"{t['seconds']:.3f} ({t['min_s']:.3f}–{t['max_s']:.3f})" if 'seconds' in t else
                       f"{t['successes']}/3 达标" for t in pair]
                err=[f"{t['solution_rel']:.2e}" if 'seconds' in t else '—' for t in pair]
                md.append('|'+ '|'.join([names[c],f'{n}^{d}',*clock,*err])+'|')
        md+=['']
        if axis=='d' and audit:
            first = stats['neumann',20,16,'amen']['seconds']
            md += ['### Neumann–Poisson 算例中 AMEn 的完整扫描（20¹⁶）','',
                   f'原实验在第 3 轮达标，耗时 {first:.3f} 秒。'
                   f'复跑也在第 3 轮达标，耗时 {audit[2]["net_s"]:.3f} 秒。继续到第 7 轮，AMEn 按内部条件停止，'
                   f'累计耗时 {audit[-1]["net_s"]:.3f} 秒。图（a）和上表采用原实验首次达标的时间。','',
                   '![AMEn 逐轮扫描结果](sweep_audit/sweeps.png)','',
                   '每轮均完成 15 次反向和 16 次正向核访问。累计耗时包含初始化和一次输出投影，'
                   '扣除额外的误差检测时间。最大 TT 秩取自本轮投影前的迭代解。各列分别取中位数，单轮耗时之和可能与累计耗时不同。','',
                   '[三线表 PDF](sweep_audit/sweeps.pdf) · [可编辑的 SVG 表格](sweep_audit/sweeps.svg) · [三次复跑记录](sweep_audit/sweeps.csv)','']
    md+=['## 计算口径','',
        '三例均已知归一化左零向量 π。只在输出时对解投影一次。AMEn 先将投影右端用于带常数约束的非奇异方程，采用 TorchTT 实现。TT-sDGMRES 采用窗口 1、历史秩预测、480 行 BTTS 草图和 600 的秩上限。设备维修保留模型专用的不变子空间过滤。两种 PDE 在 TT-sDGMRES 中均采用指数和预条件器，按最小正谱隙选择时间上限。AMEn 内部容差在 Neumann 组取 10⁻¹⁰，其余取 10⁻⁷。','',
        '设备维修取解析解。其余两例用两套独立于求解器的加密求积结果互验，以精细求积为参考。参考误差只用于测量。达到同一个阈值时实际终值可不同。完整计时、误差、秩和每步轨迹见 [全部运行](runs.csv)、[中位数](medians.csv) 和 [检查记录](traces.csv)。','',
        '预试验中，未预条件的 Neumann 20¹² 在第 100 步仍有 1.81×10⁻⁵ 的解误差。原固定积分上限的 Neumann 20⁸ 与对流扩散 20²⁰ 在第 40 步和第 9 步仍未达标，这些试跑已中途停止。正式结果只比较上文列出的完整配置。','',
        '绘图样式参考 Bucci、Palitta 和 Robol，[SIAM J. Sci. Comput. 47 (2025)，图 5，第 A2823 页](https://doi.org/10.1137/24M1694999)。']
    (root/'results.md').write_text('\n'.join(md)+'\n',encoding='utf8')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=DEFAULT)
    cli.add_argument("--axis", choices=["d", "n", "both"], default="both")
    cli.add_argument("--fixed-n", type=int, default=20)
    cli.add_argument("--fixed-d", type=int, default=5)
    cli.add_argument("--d-values", nargs="+", type=int, default=[4, 8, 12, 16, 20])
    cli.add_argument("--n-values", nargs="+", type=int, default=[4, 8, 16, 32])
    args = cli.parse_args()
    logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)
    root = args.input.resolve()
    made = False
    for name,suffix in [('seconds',''),('monitored_s','_monitored')]:
        records = load(root,name)
        if args.axis in ("d", "both"):
            made |= draw(root, "d", args.fixed_n, args.d_values, records, suffix,
                         n_grid=(args.fixed_d, args.n_values))
            if not suffix and args.fixed_n==20 and 16 in args.d_values and sweep_medians(root):
                draw(root, "d", args.fixed_n, args.d_values, records,neumann_only=True)
        if args.axis in ("n", "both"):
            made |= draw(root, "n", args.fixed_d, args.n_values, records,suffix)
    if (root/'gap'/'matched').exists():
        summarize(root)
    if not made:
        cli.error(f"No matching known-projector runs in {root}")


if __name__ == "__main__":
    main()
