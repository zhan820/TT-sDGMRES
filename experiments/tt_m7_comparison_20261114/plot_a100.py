"""Plot the four A100 runs, using original-space checks at their measured times.

python -B experiments/tt_m7_comparison_20261114/plot_a100.py
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'output' / 'experiments' / HERE.name / 'four_A100'
sys.path.insert(0, str(HERE.parent / 'drazin_correctness'))
import plot_neumann_time as chart
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter


METHODS = {
    'dgmres_full': ('DGMRES (unrestarted)', '--', 'x', 3.8),
    'dgmres': ('DGMRES(40)', '-', '.', 5.3),
    'tt_sdgmres': ('TT-sDGMRES', '-.', '^', 3.8),
    'projected_tt_sdgmres': ('Projected TT-sDGMRES', ':', 's', 3.4),
}
TOL = 1.e-8


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measured(folder):
    """Reject mixed devices, duplicated measurements and unfinished traces."""
    with (folder / 'summary.csv').open(encoding='utf-8-sig', newline='') as f:
        records = list(csv.DictReader(f))
    summary = {r['method']: r for r in records}
    if len(records) != len(METHODS) or set(summary) != set(METHODS):
        raise ValueError('Expected one A100 record for each of the four methods')
    data = {k: [] for k in METHODS}
    with (folder / 'trace.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            k = r['method']
            t, y = float(r['seconds']), float(r['true_relative_residual'])
            if not (math.isfinite(t) and math.isfinite(y) and t >= 0 and y > 0):
                raise ValueError(f'Invalid residual or timestamp for {k}')
            data[k].append(dict(time=t, residual=y, step=int(r['step']),
                                directions=int(r['correction_directions']), kind=r['kind']))
    for k, rows in data.items():
        s = summary[k]
        if 'A100' not in s['gpu'] or float(s['extra']) < 0:
            raise ValueError(f'Check the device and timing for {k}')
        if len(rows) < 2 or rows[0]['step'] != 0 or rows[0]['residual'] != 1.:
            raise ValueError(f'Missing initial measurement for {k}')
        for prev, nxt in zip(rows, rows[1:]):
            if nxt['time'] <= prev['time'] or nxt['step'] <= prev['step']:
                raise ValueError(f'Check the sample order for {k}')
        end = rows[-1]
        if (end['step'] != int(s['steps']) or end['directions'] != int(s['correction_directions'])
                or not math.isclose(end['residual'], float(s['residual']), rel_tol=1.e-8)
                or end['time'] > float(s['online']) + .001
                or (s['status'] == 'converged' and end['residual'] > TOL)):
            raise ValueError(f'Terminal measurement differs from summary for {k}')
    return data, summary


def marker_indices(rows, method):
    # Offsets alternate symbols where the two variants follow the same path.
    # Index 0 in the plotted coordinates is the common origin, before the CSV.
    targets = {
        'dgmres_full': (10, 30, 50, 80),
        'dgmres': (20, 40, 80, 130),
        'tt_sdgmres': (10, 30, 50, 80),
        'projected_tt_sdgmres': (20, 40, 60, 90),
    }
    available = [i for i, r in enumerate(rows, 1) if r['directions'] > 0]
    if len(available) <= 5:
        return available
    markers = [available.pop()]
    for target in targets[method]:
        best = min(available, key=lambda i: abs(rows[i-1]['directions'] - target))
        markers.append(best)
        available.remove(best)
    return sorted(markers)


def graph(data, summary):
    plt = chart.plt
    chart.trial_style.apply(plt)
    plt.rcParams['path.simplify'] = False
    fig, ax = plt.subplots(figsize=(6.3, 4.05))
    fig.subplots_adjust(left=.137, bottom=.153, right=.968, top=.833)
    ax.set_yscale('log')
    ax.set_xlabel('Cumulative solve time (s)')
    ax.set_ylabel('True relative transformed residual')
    ax.set_xlim(0, max(rows[-1]['time'] for rows in data.values()) * 1.045)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=16))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5), numticks=16))
    ax.yaxis.set_minor_formatter(NullFormatter())
    marked = {}
    for color, (k, (label, dash, mark, size)) in zip(chart.trial_style.COLORS, METHODS.items()):
        rows = data[k]
        x = [0., *[r['time'] for r in rows]]
        y = [1., *[r['residual'] for r in rows]]
        indices = marker_indices(rows, k)
        marked[k] = [rows[j-1]['directions'] for j in indices]
        if summary[k]['status'] != 'converged':
            label += ' (not converged)'
        # Draw the dashed full DGMRES over the restarted solid line.
        line, = ax.plot(x, y, label=label, color=color, lw=1., ls=dash,
                        marker=mark, markersize=size, markeredgewidth=.8,
                        markerfacecolor='white' if mark in ('^', 's') else color,
                        markevery=indices, zorder=2 if k == 'dgmres' else 3)
        if list(line.get_xdata()) != x or list(line.get_ydata()) != y:
            raise RuntimeError(f'Trace coordinates changed for {k}')
    ax.plot(0., 1., 'o', ms=3.5, mew=0, color='black', clip_on=False, zorder=5)
    ax.axhline(TOL, color='.4', ls=':', lw=.85, zorder=1.6, label=r'Tolerance $10^{-8}$')
    ax.margins(y=.045)
    chart.trial_style.axes(ax)
    chart.trial_style.legend(ax, loc='lower center', bbox_to_anchor=(.5, 1.02),
                        fontsize=7.8, ncol=3, handlelength=2.7, columnspacing=1.4,
                        frameon=False, borderaxespad=.15)
    return fig, marked


def optional_detail(ax, data):
    """Reuse the inset only for nearby TT endpoints within its limits."""
    pair = chart.WINDOW_METHODS
    t, u = (data[k][-1]['time'] for k in pair)
    if abs(t-u) > .09 * max(t, u):
        return {}
    tail = [r for k in pair for r in data[k][-4:]]
    if (len(tail) < 8 or min(r['time'] for r in tail) < 1.
            or max(t,u) - min(r['time'] for r in tail) < 3.
            or not all(7.5e-9 <= r['residual'] <= 1.15e-7 for r in tail)):
        return {}
    # Include intersample segments when testing free space for the enlargement.
    ax.figure.canvas.draw()
    inv = ax.transAxes.inverted()
    for line in ax.lines[:len(METHODS)]:
        points = inv.transform(ax.transData.transform(line.get_xydata()))
        if any(max(a[0],b[0]) > .515 and max(a[1],b[1]) > .476
               for a,b in zip(points, points[1:])):
            return {}
    # plot_four.detail uses the third and fourth curves only.
    from plot_four import detail
    return detail(ax, data)


def render(folder=OUT):
    hashes = {name: digest(folder / name) for name in ('trace.csv', 'summary.csv')}
    data, summary = measured(folder)
    stem = folder / 'neumann_time'
    with chart.plt.rc_context():
        fig, marked = graph(data, summary)
        try:
            inset = optional_detail(fig.axes[0], data)
            chart.trial_style.save(fig, stem, True, chart)
        finally:
            chart.plt.close(fig)
    path = stem.with_suffix('.qa.json')
    qa = json.loads(path.read_text(encoding='utf8'))
    qa.update(source_data='trace.csv', source_sha256=hashes['trace.csv'],
              summary_sha256=hashes['summary.csv'], dimension=12**7, tolerance=TOL,
              gpu={k: s['gpu'] for k, s in summary.items()},
              measured_rows={k: len(rows) for k, rows in data.items()}, omitted_rows=0,
              common_initial_condition=[0., 1.], marked_directions=marked, inset_steps=inset,
              time='Linear cumulative solve seconds, including required checks and excluding extra diagnostics.',
              residual='Original-space norm(A(b-Ax))/norm(Ab), logarithmic scale.',
              last_checks={k: rows[-1] for k, rows in data.items()})
    path.write_text(json.dumps(qa, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    print('Figure ready:', stem.name)


if __name__ == '__main__':
    render()
