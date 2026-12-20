"""L4 checks for paired DGMRES(40) runs, TT-sDGMRES and optional full sDGMRES."""
import csv
import json
import math
from pathlib import Path

from plot_a100 import chart, digest, marker_indices, LogLocator, MaxNLocator, NullFormatter, TOL

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'output' / 'experiments' / HERE.name / 'fast_DGMRES_L4'
SUPPLEMENT = 'sDGMRES q4'
STYLE = {
    'DGMRES(40)': ('DGMRES(40), original', '.30', '--', 's', 'dgmres_full'),
    'DGMRES(40) optimized': ('DGMRES(40), optimized', chart.trial_style.COLORS[0], '-', '.', 'dgmres'),
    SUPPLEMENT: (r'sDGMRES ($q=4$)', chart.trial_style.COLORS[1], (0, (5, 1.5)), 'D',
                 'projected_tt_sdgmres'),
    'TT-sDGMRES predictive KRP': (r'TT-sDGMRES ($q=4$, predictive KRP)', chart.trial_style.COLORS[2],
                                '-.', '^', 'tt_sdgmres'),
}


def measured(folder):
    traces = {key: [] for key in STYLE}
    summary = {}
    for name in ('summary.csv', 'trace.csv'):
        with (folder / name).open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                key = row['method']
                session = 'supplement' if key == SUPPLEMENT else 'paired'
                if row['session'] != session or key not in STYLE:
                    raise ValueError(f'Unexpected session or solver in {name}: {key}')
                if name == 'summary.csv':
                    if key in summary or row['gpu'] != 'NVIDIA L4':
                        raise ValueError(f'Duplicate solver or wrong GPU: {key}')
                    summary[key] = row
                else:
                    traces[key].append(dict(directions=int(row['directions']),
                                            seconds=float(row['seconds']),
                                            residual=float(row['residual'])))
    # Accept the three-method export alone, but never a partial supplement.
    if SUPPLEMENT not in summary and not traces[SUPPLEMENT]:
        del traces[SUPPLEMENT]
    for key, rows in traces.items():
        if key not in summary or len(rows) < 2:
            raise ValueError(f'Incomplete measurements for {key}')
        s, first, end = summary[key], rows[0], rows[-1]
        if first['directions'] != 0 or first['residual'] != 1.:
            raise ValueError(f'Missing initial measurement for {key}')
        if not all(0 <= row['seconds'] < math.inf and 0 < row['residual'] < math.inf
                   for row in rows):
            raise ValueError(f'Invalid coordinates for {key}')
        if any(a['seconds'] >= b['seconds'] or a['directions'] >= b['directions']
               for a, b in zip(rows, rows[1:])):
            raise ValueError(f'Check sample order for {key}')
        if (end['directions'] != int(s['directions'])
                or not math.isclose(end['residual'], float(s['residual']), rel_tol=1.e-8)
                or not end['seconds'] <= float(s['online']) + .001
                or (s['status'] == 'converged' and
                    not (end['residual'] <= TOL and float(s['dense_check']) <= TOL))):
            raise ValueError(f'Terminal measurement disagrees with summary for {key}')
    return traces, summary


def render(folder=OUT):
    traces, summary = measured(folder)
    stem = folder / 'neumann_time'
    plt, trial_style = chart.plt, chart.trial_style
    marked = {}
    with plt.rc_context():
        trial_style.apply(plt)
        plt.rcParams['path.simplify'] = False
        fig, ax = plt.subplots(figsize=(6.3, 4.05))
        try:
            fig.subplots_adjust(left=.137, bottom=.153, right=.968, top=.833)
            ax.set(yscale='log', xlabel='Cumulative solve time (s)',
                   ylabel='True relative transformed residual')
            ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=16))
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5), numticks=16))
            ax.yaxis.set_minor_formatter(NullFormatter())
            for key, rows in traces.items():
                label, color, dash, marker, offset = STYLE[key]
                if summary[key]['status'] != 'converged':
                    label += ' (not converged)'
                # Append no synthetic endpoint. Keep the timed initial check after the origin.
                times = [0., *[r['seconds'] for r in rows]]
                values = [1., *[r['residual'] for r in rows]]
                indices = marker_indices(rows, offset)
                marked[key] = [rows[i - 1]['directions'] for i in indices]
                ax.plot(times, values, label=label, color=color, lw=1., ls=dash,
                        marker=marker, ms=5.3 if marker == '.' else 3.7, mew=.8,
                        mfc=color if marker == '.' else 'white', markevery=indices,
                        zorder=2 if key == 'DGMRES(40)' else 3)
            ax.plot(0., 1., 'o', ms=3.5, mew=0, color='black', clip_on=False, zorder=5)
            ax.axhline(TOL, color='.4', ls=':', lw=.85, zorder=1.6, label=r'Tolerance $10^{-8}$')
            ax.margins(y=.045)
            ax.set_xlim(0, 1.045 * max(rows[-1]['seconds'] for rows in traces.values()))
            trial_style.axes(ax)
            columns = 3 if SUPPLEMENT in traces else 2
            trial_style.legend(ax, loc='lower center', bbox_to_anchor=(.5, 1.02), fontsize=7.7,
                          ncol=columns, handlelength=2.7, columnspacing=1.4, frameon=False,
                          borderaxespad=.15)
            trial_style.save(fig, stem, True, chart)
        finally:
            plt.close(fig)
    path = stem.with_suffix('.qa.json')
    qa = json.loads(path.read_text(encoding='utf8'))
    qa.update(source_data='trace.csv', source_sha256=digest(folder / 'trace.csv'),
              summary_sha256=digest(folder / 'summary.csv'), dimension=12**7, tolerance=TOL,
              gpu='NVIDIA L4', measured_rows={k: len(v) for k, v in traces.items()},
              sessions={k: v['session'] for k, v in summary.items()},
              marked_directions=marked, common_initial_condition=[0., 1.], omitted_rows=0,
              last_checks={k: v[-1] for k, v in traces.items()},
              online_seconds={k: float(v['online']) for k, v in summary.items()},
              time='Net solve seconds at each check, excluding extra residual diagnostics.',
              residual='Original-space norm(A(b-Ax))/norm(Ab), logarithmic scale.')
    path.write_text(json.dumps(qa, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    print('Figure ready:', stem)


if __name__ == '__main__':
    render()
