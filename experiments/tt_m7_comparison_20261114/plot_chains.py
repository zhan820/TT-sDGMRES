"""Compare the measured transformed residuals of the two L4 chain problems."""
import csv
import json
import math
from pathlib import Path

from plot_a100 import chart, digest, LogLocator, MaxNLocator, NullFormatter, TOL

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'output' / 'experiments' / HERE.name / 'chains_L4'
CASES = {'markov': 'Interacting Markov chain', 'overflow': 'Overflow queue'}
STYLE = {
    'dgmres': ('DGMRES(40), original', '.30', '--', 's'),
    'fast_dgmres': ('DGMRES(40), optimized', chart.trial_style.COLORS[0], '-', '.'),
    'sdgmres': (r'sDGMRES ($q=4$)', chart.trial_style.COLORS[1], (0, (5, 1.5)), 'D'),
    'tt_sdgmres': (r'TT-sDGMRES ($q=4$)', chart.trial_style.COLORS[2], '-.', '^'),
}


def measured(folder):
    """Check each trace against its own final observed value, including capped runs."""
    traces = {(c, m): [] for c in CASES for m in STYLE}
    summary = {}
    for name in ('summary.csv', 'trace.csv'):
        with (folder / name).open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                key = row['case'], row['method']
                if key not in traces:
                    raise ValueError(f'Unexpected case or method in {name}: {key}')
                if name == 'summary.csv':
                    if key in summary or (row.get('gpu') and 'L4' not in row['gpu']):
                        raise ValueError(f'Duplicate run or incorrect GPU: {key}')
                    summary[key] = row
                else:
                    traces[key].append(dict(directions=int(row['directions']),
                                            seconds=float(row['seconds']),
                                            residual=float(row['residual']), kind=row['kind']))
    for key, rows in traces.items():
        if key not in summary or not rows:
            raise ValueError(f'No measurements for {key}')
        s, first, end = summary[key], rows[0], rows[-1]
        if first['directions'] != 0 or first['residual'] != 1.:
            raise ValueError(f'Initial measurement missing for {key}')
        if not all(0 <= r['seconds'] < math.inf and 0 < r['residual'] < math.inf for r in rows):
            raise ValueError(f'Invalid sample for {key}')
        if any(a['seconds'] > b['seconds'] or a['directions'] > b['directions']
               for a, b in zip(rows, rows[1:])):
            raise ValueError(f'Unordered measurements for {key}')
        if (end['directions'] > int(s['directions'])
                or not end['seconds'] <= float(s['online']) + .001
                or not math.isclose(end['residual'], float(s['residual']), rel_tol=1.e-7)):
            raise ValueError(f'Last measured residual disagrees with the summary for {key}')
        if s['status'] == 'converged' and end['residual'] > TOL:
            raise ValueError(f'Unverified convergence for {key}')
    return traces, summary


def marks(rows, method):
    # The two DGMRES curves can lie on top of each other by direction count.
    # Stagger the markers but retain each endpoint and every line segment.
    positive = [i for i, row in enumerate(rows, 1) if row['directions'] > 0]
    if len(positive) < 3:
        return positive
    last = rows[-1]['directions']
    shift = .1 if method in ('fast_dgmres', 'sdgmres') else 0.
    markers = {positive[-1]}
    for fraction in (.07, .29, .51, .73):
        target = last * (fraction + shift)
        nearest = min(positive, key=lambda i: abs(rows[i-1]['directions'] - target))
        if rows[nearest-1]['directions'] < .90 * last:
            markers.add(nearest)
    return sorted(markers)


def render_one(folder, traces, summary, field, label, name):
    plt, trial_style = chart.plt, chart.trial_style
    stem = folder / name
    panels, legend = {}, {}
    with plt.rc_context():
        trial_style.apply(plt)
        plt.rcParams['path.simplify'] = False
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.95))
        try:
            fig.subplots_adjust(left=.094, bottom=.213, right=.977, top=.82, wspace=.235)
            for index, (case, text) in enumerate(CASES.items()):
                ax = axes[index]
                ax.set(yscale='log', xlabel=label)
                if index == 0:
                    ax.set_ylabel('True relative transformed residual')
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=field == 'directions',
                                                       steps=[1, 2, 2.5, 5, 10]))
                ax.yaxis.set_major_locator(LogLocator(base=10, numticks=13))
                ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5), numticks=13))
                ax.yaxis.set_minor_formatter(NullFormatter())
                xmax, ymin = 0., 1.
                info = {}
                for method, (title, color, dash, marker) in STYLE.items():
                    rows = traces[case, method]
                    # Record the common zero guess and the original timed initialization.
                    x = [0., *[r[field] for r in rows]]
                    y = [1., *[r['residual'] for r in rows]]
                    indices = marks(rows, method)
                    xmax, ymin = max(xmax, x[-1]), min(ymin, min(y))
                    line, = ax.plot(x, y, color=color, ls=dash, label=title,
                                    lw=1.12 if method == 'fast_dgmres' else 1.,
                                    marker=marker, ms=5.3 if marker == '.' else 3.55, mew=.8,
                                    mfc=color if marker == '.' else 'white', markevery=indices,
                                    zorder=3 if method in ('dgmres', 'sdgmres') else 2)
                    legend.setdefault(title, line)
                    info[method] = dict(samples=len(rows), status=summary[case, method]['status'],
                                        marked_directions=[rows[i - 1]['directions'] for i in indices],
                                        last_check=rows[-1])
                ax.plot(0., 1., 'o', ms=3.5, mew=0, clip_on=False, color='black', zorder=5)
                # Do not force a long empty log range for high-residual runs.
                if ymin <= 5 * TOL:
                    title = r'Tolerance $10^{-8}$'
                    line = ax.axhline(TOL, color='.4', ls=':', lw=.85, zorder=1.6, label=title)
                    legend.setdefault(title, line)
                ax.set_xlim(0, 1.047 * xmax if xmax else 1.)
                ax.margins(y=.055)
                trial_style.axes(ax)
                if summary[case, 'tt_sdgmres']['status']=='rank_cap':
                    ax.grid(False,which='both')
                    end=traces[case,'tt_sdgmres'][-1]
                    blue=STYLE['tt_sdgmres'][1]
                    if field=='directions':
                        ax.annotate(r'Rank cap at $k=%d$'%end['directions'],
                                    (end[field],end['residual']),xytext=(.57,.84),
                                    textcoords='axes fraction',ha='center',va='center',
                                    fontsize=7.6,color=blue,
                                    arrowprops=dict(arrowstyle='->',lw=.7,color=blue,
                                                    shrinkB=3.5,shrinkA=3.5))
                    else:
                        zoom=ax.inset_axes([.56,.616,.395,.292])
                        zoom.set_yscale('log')
                        bound=15 if case=='markov' else 3
                        for m,(_,col,ls,mk) in STYLE.items():
                            # Clip the last visible segment in logarithmic axis coordinates.
                            zx,zy=[0.],[1.]
                            for r in traces[case,m]:
                                if r[field]>bound:
                                    t=(bound-zx[-1])/(r[field]-zx[-1])
                                    zy.append(zy[-1]*(r['residual']/zy[-1])**t)
                                    zx.append(bound)
                                    break
                                zx.append(r[field])
                                zy.append(r['residual'])
                            zoom.plot(zx,zy,color=col,ls=ls,lw=.85)
                        zoom.plot(end[field],end['residual'],'^',color=blue,mfc='white',
                                  ms=3.7,mew=.75,zorder=5)
                        zoom.set_xlim(0,bound)
                        zoom.set_ylim((.0005,1.18) if case=='markov' else (.013,1.15))
                        zoom.set_xticks([0,5,10,15] if case=='markov' else [0,1,2,3])
                        zoom.set_yticks([1.,.1,.01,.001] if case=='markov' else [1.,.1])
                        zoom.yaxis.set_minor_locator(plt.NullLocator())
                        zoom.tick_params(labelsize=7.3,pad=1.5,length=1.7,width=.45)
                        for side in zoom.spines.values(): side.set_linewidth(.46)
                        zoom.grid(False,which='both')
                        zoom.set_title(r'Rank cap at $k=%d$'%end['directions'],
                                       fontsize=7.15,color=blue,pad=3.2)
                trial_style.caption(ax, index, text, offset=42)
                panels[case] = dict(methods=info, tolerance_drawn=ymin <= 5 * TOL,
                                    x_limits=list(ax.get_xlim()), y_limits=list(ax.get_ylim()))
            fig.legend(list(legend.values()), list(legend), frameon=False, fontsize=7.7,
                       loc='upper center', bbox_to_anchor=(.535, .98), borderaxespad=.15,
                       ncol=3 if len(legend) > 4 else 2, handlelength=2.7, columnspacing=1.6)
            trial_style.save(fig, stem, True, chart)
        finally:
            plt.close(fig)
    report = stem.with_suffix('.qa.json')
    qa = json.loads(report.read_text(encoding='utf8'))
    qa.update(source_data='trace.csv', source_sha256=digest(folder / 'trace.csv'),
              summary_sha256=digest(folder / 'summary.csv'), gpu='NVIDIA L4', tolerance=TOL,
              panels=panels, common_initial_condition=[0., 1.], omitted_rows=0, x_axis=field,
              residual='True relative transformed residual in the original space.')
    report.write_text(json.dumps(qa, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    print('Figure ready:', stem)


def render(folder=OUT):
    traces, summary = measured(folder)
    render_one(folder, traces, summary, 'seconds', 'Cumulative solve time (s)', 'chains_time')
    render_one(folder, traces, summary, 'directions', 'Correction directions', 'chains_directions')


if __name__ == '__main__':
    render()
