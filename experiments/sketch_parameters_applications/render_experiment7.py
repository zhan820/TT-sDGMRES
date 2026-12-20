"""Render both experiment 7 figures from the completed L4 records.

python -B render_experiment7.py --results results_L4 --experiment 7 --audit

Use the seed-0 trace runs to compare true residuals, and the three independent
timing repeats at seed 0 to compare cost and accuracy at termination. Runs with
other seeds are preserved in the original data tables. No tables are rewritten.
"""
import argparse
import sys
from pathlib import Path
from statistics import median

if __package__:
    from . import plot_results as plots
else:
    import plot_results as plots


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trial_plot_style as ts

CASES = ('C1K1', 'C1K8', 'C4K1', 'C4K8')
LIMIT_CASE = 'C4K1'
TOL = 1.e-8


def _groups(rows):
    """Require the actual trial design before drawing fixed labels and limits."""
    trace, timing = {}, {}
    for case in CASES:
        for method in plots.METHODS:
            runs = [r for r in rows if plots.display_case(r) == case
                    and r['method'] == method and r['seed'] == 0]
            hist = [r for r in runs if plots.display_phase(r) == 'trace']
            timed = [r for r in runs if plots.display_phase(r) == 'timing']
            if len(hist) != 1 or sorted(r['repeat'] for r in timed) != [0, 1, 2]:
                raise ValueError(f'Expected one trace and three timing repeats for {case} {method}')
            status = 'cycle_limit' if case == LIMIT_CASE else 'converged'
            if any(r['status'] != status or plots.config(r, 'max_cycles') != 12
                   or plots.config(r, 'tol') != TOL or r['N'] != 2560
                   or (case == LIMIT_CASE and r['cycles'] != 12) for r in runs):
                raise ValueError(f'Check statuses and plot labels for {case} {method}')
            trace[case, method] = hist[0]
            timing[case, method] = timed
    return trace, timing


def _panels(plt, *, curves):
    # Two fixed-size panels per row. All lengths below are physical points.
    width = 7.1 * 72
    side = 2.698 * 72
    gutter = 62.0
    left = 51.0
    top, middle, bottom = (12., 65., 77.) if curves else (39., 51., 65.)
    height = top + 2*side + middle + bottom
    fig, axes = plt.subplots(2, 2, figsize=(width/72., height/72.))
    fig.subplots_adjust(left=left/width, right=(left + 2*side + gutter)/width,
                        top=1-top/height, bottom=bottom/height,
                        wspace=gutter/side, hspace=middle/side)
    return fig, axes.flat


def _style(method, *, color, curves):
    ls, mk = {'dgmres': ('--', 'x'), 'tt_dgmres': ('-', '.'),
              'tt_sdgmres': ('-.', '^')}[method]
    return dict(color=color, marker=mk,
                markeredgewidth=.82 if method == 'dgmres' else .65,
                markerfacecolor='white' if method == 'tt_sdgmres' else color,
                linestyle=ls if curves else 'none', linewidth=.7,
                markersize=3.15 if curves else (7.5 if method=='tt_dgmres' else 5.4),
                label=plots.LABELS[method])


def _footnote(fig, text):
    fig.text(.5, 10./(fig.get_figheight()*72.), text, va='bottom', ha='center',
             fontsize=8.25, fontfamily='SimSun')


def _convergence(plt, trace):
    from matplotlib.ticker import NullFormatter
    fig, axes = _panels(plt, curves=True)
    from matplotlib.lines import Line2D
    _footnote(fig, r'随机种子取 0。DGMRES 与 TT-DGMRES 几乎重合。水平点线表示容差 $10^{-8}$。对 C4K1，三种方法在 12 个周期内均未收敛。')
    ticksets = [(0, 25, 50, 75, 100), (0, 20, 40, 60, 80),
                (0, 80, 160, 240, 320), (0, 80, 160, 240, 320)]
    for i, (ax, case) in enumerate(zip(axes, CASES)):
        curves = []
        for method in plots.METHODS:
            row = trace[case, method]
            hist = plots.trace_history(row)
            x = [p['total_arnoldi_steps'] for p in hist]
            y = [p['true_relative_residual'] for p in hist]
            if (not x or x != sorted(set(x)) or x[0] != 0 or x[-1] != row['iterations']
                    or not all(plots.finite(v) and 2.e-9 < v < 2.5 for v in y)):
                raise ValueError(f'Check data or y limits for {case} {method}')
            curves.append((x, y))
        if (curves[0][0] != curves[1][0] or
                any(abs(v-w) / v > 1.e-6 for v, w in zip(curves[0][1], curves[1][1]))):
            raise ValueError('Review the statement about overlapping baselines')
        color = ts.COLORS[i]
        ts.caption(ax, i, case, offset=40)
        ax.axhline(TOL, ls=':', color='.45', lw=.75, zorder=1.9)
        for j, (method, (x, y)) in enumerate(zip(plots.METHODS, curves)):
            # Offset marker indices only. Every plotted sample keeps its own coordinates.
            stride = max(6, len(x) // 13)
            style = _style(method, color=color, curves=True)
            ax.plot(x, y, color=style['color'], linestyle=style.pop('linestyle'),
                    lw=style['linewidth'], zorder=2+j*.1)
            ax.plot(x, y, **style, linestyle='none', markevery=(stride*j//3, stride),
                    zorder=3+j*.1)
        ax.set_yscale('log')
        ax.set_ylim(2.e-9, 2.5)
        ax.set_yticks([10.**(-k) for k in range(9)])
        ax.yaxis.set_minor_formatter(NullFormatter())
        n = max(x[-1] for x, _ in curves)
        ax.set_xlim(-.035*n, 1.045*n)
        ax.set_xticks(ticksets[i])
        ax.set_xlabel('Arnoldi step')
        ax.set_ylabel('True relative transformed residual')
        ts.axes(ax)
        handles = [Line2D([], [], **_style(m, color=color, curves=True)) for m in plots.METHODS]
        ts.legend(ax, handles=handles, loc='upper right', framealpha=1)
    return fig


def _cost(plt, timing):
    from matplotlib.ticker import NullLocator
    fig, axes = _panels(plt, curves=False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    keys = [Line2D([], [], **_style(m, color='black', curves=False)) for m in plots.METHODS]
    keys.append(Patch(facecolor='.91', edgecolor='.80', label='12-cycle limit'))
    fig.legend(handles=keys, loc='upper center', bbox_to_anchor=(.5, .995),
               ncol=4, columnspacing=2, handlelength=1.5, handletextpad=.55,
               frameon=True, facecolor='white', edgecolor='.8', fontsize=7.5)
    _footnote(fig, '随机种子取 0。各点为三次测量的中位数，最小值与最大值均落在标记内。灰底标出未收敛的算例。')
    # Axis titles distinguish the logical storage of the basis from allocation
    # of all tensors tracked by PyTorch during the solve.
    specs = [
        ('solve_call_seconds', 'Time to termination (s)', 1., 'log',
         (.26, 58.), (.5, 1, 2, 5, 10, 20, 40)),
        ('peak_basis_bytes', 'Peak basis storage (MiB)', 2**20, 'linear',
         (0., .705), (0, .2, .4, .6)),
        ('peak_gpu_allocated_bytes', 'Peak GPU allocation (MiB)', 2**20, 'linear',
         (-10., 291.), (0, 50, 100, 150, 200, 250)),
        ('relative_solution_error', r'Relative solution error ($\times 10^{-8}$)', 1.e-8, 'log',
         (1.5, 37.), (2, 5, 10, 20, 30)),
    ]
    for i, (ax, (key, title, unit, scale, limits, ticks)) in enumerate(zip(axes, specs)):
        ts.caption(ax, i, ('终止耗时', 'Krylov 基存储量峰值', 'PyTorch 已分配显存峰值', '相对解误差')[i], offset=27)
        ax.set_ylabel(title)
        k = CASES.index(LIMIT_CASE)
        ax.axvspan(k-.46, k+.46, color='.91', zorder=0, lw=0)
        for j, method in enumerate(plots.METHODS):
            samples = [[plots.scalar(r, key) / unit for r in timing[case, method]]
                       for case in CASES]
            if not all(plots.finite(v) and max(0., limits[0]) < v < limits[1]
                       for s in samples for v in s):
                raise ValueError(f'Check displayed range of {key}')
            if any(max(s)/min(s) > 1.04 for s in samples):
                raise ValueError('Recheck the range annotation with the new repeats')
            mids = [median(vals) for vals in samples]
            yerr = [[m-min(vals) for m, vals in zip(mids, samples)],
                    [max(vals)-m for m, vals in zip(mids, samples)]]
            for q in range(len(CASES)):
                ax.errorbar(q+(j-1)*.235, mids[q], yerr=[[yerr[0][q]],[yerr[1][q]]],
                            capsize=1.5, elinewidth=.75,
                            **_style(method, color=ts.COLORS[q], curves=False))
        ax.set_yscale(scale)
        ax.set_ylim(*limits)
        ts.axes(ax, grid='y')
        ax.set_yticks(ticks, [f'{v:g}' for v in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks(range(len(CASES)), CASES)
        ax.set_xlim(-.51, len(CASES)-.49)
        ax.tick_params(axis='x', pad=4)
    return fig


def render(folder, audit=False):
    """Read formal records and write figure files only, returning the two stems."""
    folder = Path(folder).resolve()
    rows = [r for r in plots.load_rows(folder) if r['_experiment_number'] == 7]
    trace, timing = _groups(rows)
    plt = plots.setup()
    outputs = []
    with plt.rc_context():
        ts.apply(plt)
        for stem, fn, runs in (('experiment7_convergence', _convergence, trace),
                              ('experiment7_cost_storage', _cost, timing)):
            fig = fn(plt, runs)
            try:
                ts.save(fig, folder/stem, audit, plots)
                outputs.append(stem)
            finally:
                plt.close(fig)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--experiment', choices=('7',), default='7')
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    print('Rendered', render(args.results, args.audit))


if __name__ == '__main__':
    main()
