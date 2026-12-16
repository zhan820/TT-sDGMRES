"""Plot measured overflow queue residuals for the Chinese manuscript.

The default, --small, reads the 7^7 experiment in trace.csv. Use --legacy
explicitly to reproduce the original 12^7 study, plot and tables.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'output'/'experiments'/HERE.name
OUT=ROOT/'overflow_comparison'
MANIFEST=ROOT/'chains_four'/'manifest.json'
CAPPED=ROOT/'chains_cap_12pow7'/'records.json'
LABELS=('DGMRES(40)','TT-sDGMRES (200)','TT-sDGMRES (1728)')


def query(records,method,**filters):
    (row,)=[r for r in records if r['case']=='overflow' and r['method']==method
            and all(r[k]==v for k,v in filters.items())]
    return row


def records():
    group=json.loads(MANIFEST.read_text(encoding='utf-8-sig'))['runs']
    others=json.loads(CAPPED.read_text(encoding='utf-8-sig'))
    a=query(group,'dgmres')
    b=query(others,'tt_sdgmres',strategy='q4')
    c=query(group,'tt_sdgmres')
    assert a['settings']['m']==40 and a['settings']['tol']==1e-8
    assert a['correction_directions']==300
    assert b['rank_cap']==200 and c['rank_cap']==1728
    assert a['env']==b['env']==c['env'] and a['env']['gpu']=='NVIDIA L4'
    assert a['problem']==b['problem']==c['problem']
    assert a['problem']['shape']==[12]*7 and a['problem']['index']==1
    assert a['problem']['ranks']==[3]*6
    assert a['status']==b['status']=='iteration_limit' and c['status']=='time_limit'
    for r in (b,c):
        assert r['seed']==20261114 and r['round_eps']==r['config']['solution_eps']==1e-6
        assert r['config']['restart'] is None and r['config']['rows']==480 and r['config']['tol']==1e-8
    for r in (a,b,c):
        assert r['maxit']==300 and r['seconds_limit']==1000
        assert abs(r['dense_check']-r['trace'][-1]['residual'])<1e-12
    return a,b,c


def series(r):
    # Ordinary DGMRES records include the extra Arnoldi step in each cycle.
    # Use the number of corrections as the common x-axis.
    pts=[]
    for p in r['trace']:
        k=p['step']
        if r['method']=='dgmres':
            k=max(p['cycle']-1,0)*r['settings']['m']+p['correction_dim']
            assert k==p['step']-p['cycle']
        assert k==10*len(pts)
        pts.append(dict(k=k,seconds=p['seconds'],residual=p['residual'],
                        basis_max_rank=p.get('rank'),kind=p['kind']))
    assert pts[0]['residual']==1 and pts[-1]['seconds']<=r['online']+1e-8
    assert all(u['seconds']<v['seconds'] for u,v in zip(pts,pts[1:]))
    return pts


def save_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


TEMPLATE=r"""\documentclass[border=4pt]{standalone}
\usepackage{amsmath,pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
% k counts correction directions. The log-time panel begins at k=10.
@DATA@
\pgfplotsset{
  ordinary/.style={black!88,dash pattern=on 3.4pt off 2.3pt,line width=.8pt,mark=*,mark size=1.62pt,mark options={solid,fill=white,line width=.65pt}},
  capped/.style={red,line width=.8pt,mark=triangle*,mark size=2pt,mark options={solid,fill=white,line width=.7pt}},
  large/.style={blue,line width=.8pt,mark=square*,mark size=1.22pt,mark options={solid,fill=blue,line width=.45pt}}
}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1,horizontal sep=42pt},
  width=241pt,height=150pt,scale only axis,
  ymode=log,log basis y=10,ymin=.0006,ymax=1.55,
  ytick={.001,.01,.1,1},yticklabels={$10^{-3}$,$10^{-2}$,$10^{-1}$,$10^0$},
  tick label style={font=\normalsize},
  xlabel style={font=\normalsize},axis lines=box,axis line style={black,line width=.4pt},
  tick align=inside,tick pos=both,major tick length=3.5pt,
  major tick style={black!50,line width=.25pt},minor tick num=0,minor ytick={},
  ymajorgrids=true,xmajorgrids=false,major grid style={black!25,line width=.4pt,dash pattern=on 3pt off 3pt},
  legend style={font=\footnotesize,at={(1.0871,1.065)},anchor=south,
    draw=black,fill=white,line width=.4pt,inner sep=3pt,
    /tikz/every even column/.append style={column sep=9pt},legend cell align=left},
  legend columns=-1,/tikz/line join=round]
\nextgroupplot[xlabel={Iteration},xmin=-8,xmax=308,xtick={0,50,100,150,200,250,300},
  ylabel={$\displaystyle\frac{\|A(b-Ax_k)\|_2}{\|Ab\|_2}$},ylabel style={font=\footnotesize}]
\addlegendimage{ordinary,mark repeat=3,mark phase=2}\addlegendentry{DGMRES(40)}
\addlegendimage{capped,mark repeat=3,mark phase=2}\addlegendentry{TT-sDGMRES ($r_{\max}=200$)}
\addlegendimage{large,mark repeat=3,mark phase=2}\addlegendentry{TT-sDGMRES ($r_{\max}=1728$)}
\addplot[ordinary,mark repeat=4,mark phase=3,forget plot] table[x=k,y=residual] {\densepoints};
\addplot[capped,mark repeat=4,mark phase=1,forget plot] table[x=k,y=residual] {\lowpoints};
\addplot[large,mark repeat=2,mark phase=2,forget plot] table[x=k,y=residual] {\highpoints};
\nextgroupplot[xlabel={Time (s)},xmode=log,log basis x=10,xmin=.19,xmax=1300,
   xtick={1,10,100,1000},xticklabels={$1$,$10$,$100$,$1000$},minor xtick={}]
\addplot[ordinary,mark repeat=4,mark phase=2,forget plot] table[x=seconds,y=residual] {\densetime};
\addplot[capped,mark repeat=4,mark phase=1,forget plot] table[x=seconds,y=residual] {\lowtime};
\addplot[large,mark repeat=2,mark phase=1,forget plot] table[x=seconds,y=residual] {\hightime};
\end{groupplot}
\end{tikzpicture}
\end{document}
"""


def draw(groups,dest):
    buf=[]
    for group,name in zip(groups,['dense','low','high']):
        for points,tag in [(group,'points'),(group[1:],'time')]:
            buf.append(r'\pgfplotstableread{'+'\nk seconds residual')
            buf.extend('{k} {seconds:.17g} {residual:.17g}'.format(**p) for p in points)
            buf.append('}\\'+name+tag)
    source=TEMPLATE.replace('@DATA@','\n'.join(buf))
    with tempfile.TemporaryDirectory(prefix='overflow_') as d:
        root=Path(d)
        (root/'overflow.tex').write_text(source,encoding='ascii')
        for args in (['pdflatex','-no-shell-escape','-interaction=nonstopmode','-halt-on-error','overflow.tex'],
                     ['pdftoppm','-r','360','-singlefile','-png','overflow.pdf','overflow']):
            p=subprocess.run(args,cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
            if p.returncode:
                raise RuntimeError(p.stdout.decode('utf8','replace')[-1160:])
        for ext in ('png','tex','pdf'):
            shutil.copyfile(root/('overflow.'+ext),dest/('overflow.'+ext))


SMALL_LABELS = {
    'dgmres40': 'DGMRES(40)',
    'tt200': r'TT-sDGMRES ($r_{\max}=200$)',
    'tt343': r'TT-sDGMRES ($r_{\max}=343$)',
}


def read_small(path):
    """Read all measured checkpoints in correction-step order."""
    import numpy as np
    groups = {key: [] for key in SMALL_LABELS}
    with path.open(encoding='utf-8-sig', newline='') as src:
        reader = csv.DictReader(src)
        if not {'method', 'step', 'seconds', 'residual'}.issubset(reader.fieldnames or []):
            raise ValueError(f'{path} must contain 7^7 results with method, step, seconds, residual')
        for row in reader:
            if row['method'] not in groups:
                raise ValueError(f"Unknown 7^7 run {row['method']!r}")
            groups[row['method']].append((int(row['step']), float(row['seconds']),
                                          float(row['residual'])))
    for key, rows in groups.items():
        if len(rows) < 2:
            raise ValueError(f'Missing measurements for {key}')
        k, sec, rho = np.asarray(sorted(rows), dtype=float).T
        if not (np.isfinite([k, sec, rho]).all() and np.all(rho > 0)
                and k[0] == 0 and sec[0] >= 0 and np.isclose(rho[0], 1.)
                and np.all(np.diff(k) > 0) and np.all(np.diff(sec) > 0)):
            raise ValueError(f'Invalid steps, times or residuals for {key}')
        # The initial residual belongs to x_0. Do not subtract setup costs
        # from any measured solve time, including the first correction.
        sec[0] = 0.
        groups[key] = k, sec, rho
    return groups


def draw_small(dest, submission=False):
    """Compare convergence per correction and per second, retaining all vertices."""
    import sys
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogFormatterMathtext, MaxNLocator, NullLocator
    import numpy as np
    if __package__:
        from .plot_convection_sketches import time_axis, time_ticks
    else:
        from plot_convection_sketches import time_axis, time_ticks

    groups = read_small(dest / 'trace.csv')
    durations = sorted(t[-1] for _, t, _ in groups.values())
    zoom = durations[-1] > 4 * durations[0]
    mpl.rcParams.update({
        'font.family': ['cmr10', 'DejaVu Serif', 'Arial'], 'mathtext.fontset': 'cm',
        'font.size': 9.3, 'axes.formatter.use_mathtext': True,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.linewidth': .36,
        'legend.fancybox': False, 'legend.framealpha': 1., 'legend.edgecolor': 'black',
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True,
        'ytick.right': True, 'path.simplify': False, 'lines.scale_dashes': False,
    })
    fig, axes = plt.subplots(1, 3 if zoom else 2, figsize=(7.205, 2.65), sharey=True)
    fig.subplots_adjust(left=.101, right=.989, bottom=.16, top=.837, wspace=.115)
    k_max = max(k[-1] for k, _, _ in groups.values())
    axes[0].set_xlim(-.04 * k_max, 1.046 * k_max)
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=5 if zoom else 7, integer=True,
                                                steps=[1, 2, 2.5, 5, 10]))
    axes[0].set_xlabel('(a) Correction step')
    axes[0].set_ylabel(r'$\frac{\|A(b-Ax_k)\|_2}{\|Ab\|_2}$', fontsize=12, labelpad=3)
    time_axis(axes[1], time_ticks(durations[-1]), '(b) Time (s)')
    if zoom:
        # Cover either the fast pair or the single fast solver, whichever
        # is sufficiently compressed on the full linear time axis.
        short = durations[1] if durations[1] <= durations[-1]/3 else durations[0]
        first = max(t[1] for _, t, _ in groups.values())
        ticks = time_ticks(max(short, min(first, 2.5 * durations[0])))
        time_axis(axes[2], ticks, f'(c) First {ticks[-1]:g} s')
    log_rho = np.log10(np.concatenate([v[2] for v in groups.values()]))
    low, high = np.floor(log_rho.min() + .12), np.ceil(log_rho.max() - .12)
    stride = 1 if high - low <= 5 else 2
    pad = max(.16, .04 * (high - low))
    # Only the last measured point of each run is filled. This distinguishes
    # true endpoints from the last visible checkpoints in the 2.5 s close-up.
    styles = {
        'dgmres40': dict(color='black', marker='D', ms=2.7, dashes=(3.1, 2.1), zorder=4),
        'tt200': dict(color='red', marker='s', ms=2.9, zorder=2),
        'tt343': dict(color='blue', marker='^', ms=3.5, zorder=3),
    }
    for i, ax in enumerate(axes):
        ax.set_yscale('log')
        ax.set_yticks(10.**np.arange(high, low-.1, -stride))
        ax.set_ylim(10.**(min(low, log_rho.min()) - pad), 10.**(max(high, log_rho.max()) + pad))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(which='major', length=3.1, width=.24, color='.5', pad=2.5)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, lw=.36, color='.75', ls=(0, (2.65, 2.65)))
        for idx, (key, label) in enumerate(SMALL_LABELS.items()):
            x, rho = groups[key][min(i, 1)], groups[key][2]
            end = len(x) if i < 2 else np.searchsorted(x, ticks[-1], side='right')
            # Stagger markers to expose overlapping lines. Keep every data
            # point in the path; never interpolate a point at the zoom limit.
            markers = max(1, int(np.ceil(end / 11)))
            indices = np.arange(1 + idx % markers, end, markers)
            if i == 1 and zoom:
                indices = indices[x[indices] > ticks[-1]]
            if end == len(x):
                # Leave room for the filled terminal symbol at the last check.
                indices = indices[x[-1] - x[indices] > .042 * np.ptp(ax.get_xlim())]
            ax.plot(x[:end], rho[:end], label=label, lw=.72, mfc='white', mew=.58,
                    markevery=indices.tolist(), solid_joinstyle='round', **styles[key])
            if end == len(x):
                ax.plot(x[-1], rho[-1], marker=styles[key]['marker'],
                        ms=styles[key]['ms']+.95, mew=0,
                        color=styles[key]['color'], zorder=5)
        ax.plot(0, 1, 'D', mfc='white', mec='black', ms=2.7, mew=.58, zorder=6)
    key = fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
                     bbox_to_anchor=(.545, .985), fontsize=8.2, ncol=3, handlelength=2.15,
                     borderaxespad=0, borderpad=.46, columnspacing=1.6, handletextpad=.48)
    key.get_frame().set_linewidth(.36)
    fig.canvas.draw()
    audit = Path(__file__).resolve().parents[2]
    if (audit / 'audit_panel_alignment.py').is_file():
        sys.path.insert(0, str(audit))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=str(dest / 'overflow.alignment.json'),
                                           strict=True)
    fig.savefig(dest / 'overflow.pdf')
    fig.savefig(dest / 'overflow.png', dpi=600)
    if submission:
        fig.savefig(dest / 'overflow.svg')
        fig.savefig(dest / 'overflow.tiff', dpi=600, pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)
    print('Checkpoints:', {name: len(v[0]) for name, v in groups.items()})
    print('Linear time panels:', [ax.get_xlabel() for ax in axes[1:]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--small', action='store_true', help='Plot the measured 7^7 comparison (default)')
    mode.add_argument('--legacy', action='store_true', help='Rebuild the old 12^7 comparison')
    parser.add_argument('--directory', type=Path, default=OUT, help='Input and output directory')
    parser.add_argument('--submission', action='store_true', help='Also write 7^7 SVG and 600-dpi TIFF')
    args = parser.parse_args()
    if not args.legacy:
        draw_small(args.directory, args.submission)
        return
    dest = args.directory
    if (dest/'trace.csv').exists():
        with (dest/'trace.csv').open(encoding='utf-8-sig',newline='') as src:
            if 'step' in next(csv.reader(src)):
                parser.error('7^7 data present. Use --legacy --directory with a different folder.')
    runs=records()
    groups=[series(r) for r in runs]
    assert [g[-1]['k'] for g in groups]==[300,300,130]
    rows=[]
    checks=[]
    for name,r,pts in zip(LABELS,runs,groups):
        checks.extend(dict(method=name,**p) for p in pts)
        hit=next((p for p in pts if p['residual']<=1.e-2),{})
        best=min(pts,key=lambda x:x['residual'])
        rows.append(dict(method=name,gpu=r['env']['gpu'],status=r['status'],
          seconds_40=pts[4]['seconds'],residual_40=pts[4]['residual'],
          first_k_1e2=hit.get('k'),first_seconds_1e2=hit.get('seconds'),
          best_k=best['k'],best_residual=best['residual'],
          last_k=pts[-1]['k'],last_seconds=pts[-1]['seconds'],last_residual=pts[-1]['residual'],
          verified=r['dense_check'],total_s=r['online'],peak_basis_MiB=r['peak_basis_bytes']/2**20,
          peak_basis_rank=r['peak_rank'] or None,peak_GPU_MiB=r['peak_allocated_bytes']/2**20))
    dest.mkdir(parents=True,exist_ok=True)
    draw(groups,dest)
    save_csv(dest/'summary.csv',rows)
    save_csv(dest/'trace.csv',checks)
    (dest/'records.json').write_text(json.dumps(runs,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
    print('Measurements:',[len(g) for g in groups])
    for row in rows:print(row['method'],row['seconds_40'],row['first_seconds_1e2'],row['peak_basis_MiB'])

if __name__=='__main__':
    main()
