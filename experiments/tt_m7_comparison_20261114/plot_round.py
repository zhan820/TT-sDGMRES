"""Plot measured L4 Neumann residuals from round_a100.py's L4 export."""
import csv
import json
import math
from pathlib import Path

from plot_a100 import chart, digest, marker_indices, LogLocator, MaxNLocator, NullFormatter, TOL

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'output' / 'experiments' / HERE.name / 'round_L4'
STYLE = {
    ('paired', 'DGMRES(40)'):
        ('DGMRES(40)', chart.trial_style.COLORS[1], '-', '.', 'dgmres'),
    ('paired', 'TT-sDGMRES predictive KRP'):
        ('TT-sDGMRES (predictive KRP)', chart.trial_style.COLORS[2], '-.', '^', 'tt_sdgmres'),
    ('previous', 'TT-sDGMRES KRP'):
        ('TT-sDGMRES (original KRP, earlier L4 run)', '.42', '--', 's', 'projected_tt_sdgmres'),
}


def load(folder, name):
    with (folder / name).open(encoding='utf-8-sig', newline='') as f:
        grouped = {k: [] for k in STYLE}
        for r in csv.DictReader(f):
            key = r['session'], r['method']
            if key in grouped:
                grouped[key].append(r)
    return grouped


def render(folder=OUT):
    summary, traces = (load(folder, name) for name in ('summary.csv', 'trace.csv'))
    plt, trial_style = chart.plt, chart.trial_style
    trial_style.apply(plt)
    plt.rcParams['path.simplify'] = False
    fig, ax = plt.subplots(figsize=(6.3, 4.05))
    fig.subplots_adjust(left=.137, bottom=.153, right=.968, top=.833)
    ax.set(yscale='log', xlabel='Cumulative solve time (s)',
           ylabel='True relative transformed residual')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=16))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5), numticks=16))
    ax.yaxis.set_minor_formatter(NullFormatter())
    marked, counts = {}, {}
    for key, (label, color, dash, marker, offset) in STYLE.items():
        s, = summary[key]
        rows = traces[key]
        times = [float(r['seconds']) for r in rows]
        values = [float(r['residual']) for r in rows]
        assert s['gpu'] == 'NVIDIA L4' and len(rows) >= 2
        assert int(rows[0]['directions']) == 0 and values[0] == 1. and times[0] >= 0
        assert all(a < b for a, b in zip(times, times[1:])) and times[-1] <= float(s['online'])+.001
        assert all(math.isfinite(v) and v > 0 for v in values)
        assert int(rows[-1]['directions']) == int(s['directions'])
        assert math.isclose(values[-1], float(s['residual']), rel_tol=1.e-8)
        if s['status'] == 'converged':
            assert max(values[-1], float(s['dense_check'])) <= TOL
        else:
            label += ' (not converged)'
        # Keep the measured initialization time and also show the shared zero-guess origin.
        dirs = [dict(directions=int(r['directions'])) for r in rows]
        indices = marker_indices(dirs, offset)
        marked[label] = [dirs[i-1]['directions'] for i in indices]
        counts[label] = len(rows)
        ax.plot([0., *times], [1., *values], label=label, color=color, lw=1., ls=dash,
                marker=marker, ms=5.3 if marker == '.' else 3.7, mew=.8,
                mfc=color if marker == '.' else 'white', markevery=indices,
                zorder=2 if key[0] == 'previous' else 3)
    ax.plot(0., 1., 'o', ms=3.5, mew=0, color='black', clip_on=False, zorder=5)
    ax.axhline(TOL, color='.4', ls=':', lw=.85, zorder=1.6, label=r'Tolerance $10^{-8}$')
    ax.margins(y=.045)
    ax.set_xlim(0, 1.045*max(float(rows[-1]['seconds']) for rows in traces.values()))
    trial_style.axes(ax)
    trial_style.legend(ax, loc='lower center', bbox_to_anchor=(.5, 1.02), fontsize=7.7, ncol=2,
                  handlelength=2.7, columnspacing=1.4, frameon=False, borderaxespad=.15)
    stem = folder / 'neumann_time'
    try:
        trial_style.save(fig, stem, True, chart)
    finally:
        plt.close(fig)
    path = stem.with_suffix('.qa.json')
    qa = json.loads(path.read_text(encoding='utf8'))
    qa.update(source_data='trace.csv', source_sha256=digest(folder / 'trace.csv'),
              summary_sha256=digest(folder / 'summary.csv'), dimension=12**7, tolerance=TOL,
              gpu='NVIDIA L4', measured_rows=counts, marked_directions=marked,
              common_initial_condition=[0., 1.], omitted_rows=0)
    path.write_text(json.dumps(qa, indent=2, ensure_ascii=False)+'\n', encoding='utf8')


if __name__ == '__main__':
    render()
