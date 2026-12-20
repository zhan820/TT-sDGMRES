"""Measured residuals and rank histories of unrestarted TT-sDGMRES."""
import csv
import json
import math
from pathlib import Path

from plot_chains import CASES, TOL, chart, digest, LogLocator, MaxNLocator, NullFormatter

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'output' / 'experiments' / HERE.name / 'chain_limits'
STYLE = {
    # Lower rank caps are drawn over the longer runs, with open markers.
    'base': (chart.trial_style.COLORS[2], '--', 's', 4.4, 4),
    'loose': (chart.trial_style.COLORS[1], '-.', '^', 4.3, 3),
    'high': (chart.trial_style.COLORS[0], '-', '.', 5.5, 1),
    'both': (chart.trial_style.COLORS[3], (0, (4, 1, 1, 1, 1, 1)), 'D', 3.3, 2),
}


def measured(folder):
    traces = {(c, m): [] for c in CASES for m in STYLE}
    summary, params = {}, {}
    for name in ('summary.csv', 'trace.csv'):
        with (folder / name).open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                key = row['case'], row['method']
                if key not in traces:
                    raise ValueError(f'Unknown run in {name}: {key}')
                if name == 'summary.csv':
                    pair = float(row['round_eps']), int(row['rank_cap'])
                    if (key in summary or not 0 < pair[0] < 1 or pair[1] < 1
                            or params.setdefault(key[1], pair) != pair):
                        raise ValueError(f'Inconsistent TT-round parameters for {key}')
                    summary[key] = row
                else:
                    traces[key].append(dict(directions=int(row['directions']),
                                            seconds=float(row['seconds']),
                                            residual=float(row['residual']),
                                            rank=int(row['rank']) if row['rank'] else None,
                                            kind=row['kind']))
    if set(traces) != set(summary) or len(set(params.values())) != len(STYLE):
        raise ValueError('Expected two cases with four distinct parameter pairs each')
    gpus = {s['gpu'] for s in summary.values()}
    if len(gpus) != 1 or not next(iter(gpus)):
        raise ValueError('Expected one GPU model for all measurements')
    for key, rows in traces.items():
        s = summary[key]
        if not rows or rows[0]['directions'] != 0 or rows[0]['residual'] != 1.:
            raise ValueError(f'Initial measurement missing for {key}')
        if any(not (0 <= r['seconds'] < math.inf and 0 < r['residual'] < math.inf)
               for r in rows):
            raise ValueError(f'Invalid residual or time for {key}')
        ranks = [r['rank'] for r in rows if r['rank'] is not None]
        if (any(a['seconds'] > b['seconds'] or a['directions'] > b['directions']
                for a, b in zip(rows, rows[1:])) or ranks != sorted(ranks)
                or (ranks and (ranks[0] < 0 or ranks[-1] > int(s['peak_rank'])))):
            raise ValueError(f'Check the sequence of timestamps, directions and ranks for {key}')
        end = rows[-1]
        if (end['directions'] > int(s['directions'])
                or not end['seconds'] <= float(s['online']) + .001
                or not math.isclose(end['residual'], float(s['residual']), rel_tol=1.e-7)
                or (s['status'] == 'converged' and end['residual'] > TOL)):
            raise ValueError(f'Conflicting terminal measurements for {key}')
    return traces, summary, params


def label(pair):
    eps, cap = pair
    exp = math.floor(math.log10(eps))
    mantissa = eps / 10**exp
    factor = '' if math.isclose(mantissa, 1., rel_tol=1.e-13) else rf'{mantissa:g}\times '
    return rf'$\varepsilon_{{\rm TT}}={factor}10^{{{exp}}},\quad r_{{\max}}={cap}$'


def marks(rows, method):
    # Offset the symbol positions, never the actual time or residual.
    pos = [j for j, r in enumerate(rows) if r['directions'] > 0]
    if not pos:
        return [len(rows) - 1]
    shift = {'base': 0, 'loose': 2, 'high': 1, 'both': 3}[method]
    stride = max(4, math.ceil(len(pos) / 4))
    selected = pos[shift:-1:stride]
    if not selected and len(pos) > 1:
        selected = [pos[shift % (len(pos) - 1)]]
    return selected + [pos[-1]]


def figure(folder, traces, summary, params, axis, ordinate, name):
    plt, trial_style = chart.plt, chart.trial_style
    stem = folder / name
    panels, legend = {}, {}
    ranks = ordinate == 'rank'
    with plt.rc_context():
        trial_style.apply(plt)
        plt.rcParams['path.simplify'] = False
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.95))
        try:
            fig.subplots_adjust(left=.094, bottom=.213, right=.977, top=.82, wspace=.235)
            for index, (case, title) in enumerate(CASES.items()):
                ax = axes[index]
                ax.set_xlabel('Cumulative solve time (s)' if axis == 'seconds' else 'Correction directions')
                if index == 0:
                    ax.set_ylabel('Peak TT rank to date' if ranks else 'True relative transformed residual')
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=axis == 'directions',
                                                       steps=[1, 2, 2.5, 5, 10]))
                if ranks:
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
                else:
                    ax.set_yscale('log')
                    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=13))
                    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5), numticks=13))
                    ax.yaxis.set_minor_formatter(NullFormatter())
                xmax, ymin, ymax = 0., math.inf, 0.
                runs = {}
                for method, (color, dash, marker, size, order) in STYLE.items():
                    s = summary[case, method]
                    # An unrecorded initial rank is missing, not a measurement of rank zero.
                    rows = [r for r in traces[case, method] if r[ordinate] is not None]
                    runs[method] = dict(status=s['status'], samples=len(rows),
                                        last_check=rows[-1] if rows else None)
                    if not rows:
                        continue
                    xx, yy = [r[axis] for r in rows], [r[ordinate] for r in rows]
                    indices = marks(rows, method)
                    runs[method]['marked_directions'] = [rows[j]['directions'] for j in indices]
                    if not ranks and xx[0] > 0:
                        xx.insert(0, 0.)
                        yy.insert(0, 1.)
                        indices = [i + 1 for i in indices]
                    xmax, ymin, ymax = max(xmax, xx[-1]), min(ymin, min(yy)), max(ymax, max(yy))
                    entry = label(params[method])
                    line, = ax.plot(xx, yy, label=entry, color=color, lw=1., ls=dash,
                                    marker=marker, ms=size, mew=.8, markevery=indices,
                                    mfc=color if marker == '.' else 'white', zorder=2 + .1 * order)
                    legend.setdefault(entry, line)
                    # Keep each symbol visible even when two measured curves coincide.
                    ax.plot([xx[i] for i in indices], [yy[i] for i in indices], ls='none',
                            marker=marker, ms=size, mew=.8, mec=color,
                            mfc=color if marker == '.' else 'none', zorder=4 + .1 * order)
                if not ranks:
                    ax.plot(0., 1., 'o', ms=3.5, mew=0, clip_on=False, color='black', zorder=5)
                    ax.margins(y=.055)
                else:
                    ax.set_ylim(0, max(1., 1.065 * ymax))
                draw_tol = not ranks and ymin <= 5 * TOL
                if draw_tol:
                    token = r'Tolerance $10^{-8}$'
                    line = ax.axhline(TOL, color='.4', ls=':', lw=.85, zorder=1.6)
                    legend.setdefault(token, line)
                ax.set_xlim(0., 1.052 * xmax if xmax else 1.)
                trial_style.axes(ax)
                trial_style.caption(ax, index, title, offset=42)
                panels[case] = dict(methods=runs, tolerance_drawn=draw_tol,
                                    x_limits=list(ax.get_xlim()), y_limits=list(ax.get_ylim()))
            fig.legend(list(legend.values()), list(legend), frameon=False, fontsize=8.,
                       loc='upper center', bbox_to_anchor=(.535, .98), borderaxespad=.15,
                       ncol=3 if len(legend) > 4 else 2, handlelength=2.8, columnspacing=1.9)
            trial_style.save(fig, stem, True, chart)
        finally:
            plt.close(fig)
    report = stem.with_suffix('.qa.json')
    qa = json.loads(report.read_text(encoding='utf8'))
    qa.update(source_data='trace.csv', source_sha256=digest(folder / 'trace.csv'),
              summary_sha256=digest(folder / 'summary.csv'), gpu=next(iter(summary.values()))['gpu'],
              parameters=params, panels=panels, x_axis=axis, y_axis=ordinate, tolerance=TOL,
              unavailable_ranks=sum(r['rank'] is None for rows in traces.values() for r in rows),
              common_initial_residual=[0., 1.], extrapolated_points=0)
    report.write_text(json.dumps(qa, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    print('Figure ready:', stem)


def render(folder=OUT):
    data = measured(folder)
    figure(folder, *data, 'seconds', 'residual', 'chains_time')
    figure(folder, *data, 'directions', 'residual', 'chains_directions')
    figure(folder, *data, 'directions', 'rank', 'chains_rank')


if __name__ == '__main__':
    render()
