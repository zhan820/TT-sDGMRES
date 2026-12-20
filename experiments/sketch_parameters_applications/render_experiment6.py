"""Render the two measured L4 parameter scans without changing the solver data.

python -B render_experiment6.py --results results_L4 --audit

The two window panels separate solve time from the number of Arnoldi steps.  For
fixed sketch size, compare the spread in solve time and the terminal
transformed residual over the same three seeds at each rank.  Retain all
36 window-scan observations and all 12 rank-scan observations separately.
The shared plot style handles alignment, PDF/SVG, 600 dpi PNG and
the rendered audits.  The original Colab code stays unchanged.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trial_plot_style as ts

if __package__:
    from . import plot_results as plots
else:
    import plot_results as plots


SEEDS = (0, 1, 2)
LENGTHS = (15, 30, 45)
WINDOWS = (1, 2, 4, 8)
RANKS = (4, 8, 16, 32)


def _groups(rows):
    expected = {('restart_window', m, w, 16) for m in LENGTHS for w in WINDOWS}
    expected.update(('block_rank', 30, 2, r) for r in RANKS)
    groups = {}
    for row in rows:
        if row['_experiment_number'] != 6:
            continue
        if (row['case_id'] != 'N6d4' or row.get('phase') == 'smoke'
                or plots.config(row, 'sketch_rows') != 256 or plots.config(row, 'tol') != 1e-8
                or not plots.success(row)):
            raise ValueError('These panels describe the completed N6d4 scan at s=256 and tol=1e-8.')
        key = (row['scan'], *(plots.config(row, field) for field in ('m', 'window', 'sketch_rank')))
        groups.setdefault(key, []).append(row)
    if set(groups) != expected:
        raise ValueError('Unexpected parameter combinations in experiment 6.')
    for region in groups.values():
        region.sort(key=lambda r: r['seed'])
        if tuple(r['seed'] for r in region) != SEEDS:
            raise ValueError('Each configuration must have one measurement for each of seeds 0, 1, 2.')
    return groups


def _values(group, key):
    result = [plots.scalar(row, key) for row in group]
    if any(val is None or val <= 0 for val in result):
        raise ValueError(f'Missing or invalid {key} in experiment 6.')
    return result


def _pair(plt):
    # Dimensions and plotting area of two original TT-DGMRES panels.
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.65))
    fig.subplots_adjust(left=.10, right=.98, top=.986, bottom=.247, wspace=.24/.76)
    return fig, axes


def _window_grid(groups, plt):
    """At each (m, window), draw the three-seed median and its observed range."""
    fig, axes = _pair(plt)
    columns = [('solve_call_seconds', 'Solve time (s)', '求解时间', (2.9, 14.5), range(4, 15, 2)),
               ('iterations', 'Arnoldi steps', 'Arnoldi 步数', (55, 121), range(60, 121, 10))]
    for panel, (ax, (key, label, caption, limits, ticks)) in enumerate(zip(axes, columns)):
        # The open red markers leave the nearby blue observations visible.
        for i, m in enumerate(LENGTHS):
            values = [_values(groups['restart_window', m, w, 16], key) for w in WINDOWS]
            mids = [median(v) for v in values]
            if any(not limits[0] < x < limits[1] for group in values for x in group):
                raise ValueError(f'Adjust {label} limits to include all recorded seeds.')
            errors = [[mid-min(v) for mid, v in zip(mids, values)],
                      [max(v)-mid for mid, v in zip(mids, values)]]
            color = ts.COLORS[i]
            ax.errorbar(WINDOWS, mids, yerr=errors, fmt='none', ecolor=color, alpha=.62,
                        capsize=(2.6, 3.5, 2.2)[i], elinewidth=.65, capthick=.65, zorder=2)
            ax.plot(WINDOWS, mids, color=color, marker=('.', 'o', '.')[i],
                    markerfacecolor='none' if i == 1 else color, markeredgewidth=.65,
                    markersize=(3.6, 4., 3.6)[i], linewidth=.75, label=rf'$m={m}$', zorder=3)
        ax.set_xlim(.42, 8.58)
        ax.set_xticks(WINDOWS)
        ax.set_ylim(*limits)
        ax.set_yticks(ticks)
        ax.set_xlabel(r'Orthogonalization window $\ell$')
        ax.set_ylabel(label)
        ts.axes(ax)
        ts.legend(ax, loc='upper left' if panel == 0 else 'center right',
                  bbox_to_anchor=(1., .46) if panel else (0., 1.))
        ts.caption(ax, panel, caption)
    return fig


def _rank_scan(groups, plt):
    """Show every seed, separated only within its (rank, count) category."""
    fig, axes = _pair(plt)
    columns = [('solve_call_seconds', 'Solve time (s)', '求解时间', 1.,
                (4.48, 5.085), [4.5, 4.6, 4.7, 4.8, 4.9, 5.0]),
               ('true_relative_residual', r'Relative transformed residual ($\times 10^{-9}$)',
                '终止时的相对变换残差', 1e9, (6.35, 11.38), [6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5])]
    for panel, (ax, (key, label, caption, scale, limits, ticks)) in enumerate(zip(axes, columns)):
        values = [[scale*x for x in _values(groups['block_rank', 30, 2, rank], key)]
                  for rank in RANKS]
        if any(not limits[0] < x < limits[1] for group in values for x in group):
            raise ValueError(f'Adjust {label} limits to include all recorded seeds.')
        for seed, dx, marker in zip(SEEDS, (-.18, 0, .18), ('o', 's', '^')):
            ax.plot([i+dx for i in range(len(RANKS))], [v[seed] for v in values],
                    ls='none', marker=marker, markersize=3.7, color=ts.COLORS[seed],
                    label=f'Seed {seed}', markeredgewidth=.55, zorder=4)
        for i, series in enumerate(values):
            ax.plot([i-.29, i+.29], [median(series)]*2, color='black', lw=.85,
                    label='Median' if i == 0 else None, zorder=3)
        if key == 'true_relative_residual':
            ax.axhline(1e-8*scale, color='.35', ls='--', lw=.7,
                       label=r'Tol. $10^{-8}$', zorder=2)
        ax.set_xlim(-.48, len(RANKS)-.52)
        ax.set_ylim(*limits)
        ax.set_yticks(ticks, [f'{val:.1f}' for val in ticks])
        ax.set_xticks(range(len(RANKS)), [f'({r}, {256//r})' for r in RANKS])
        ax.set_xlabel(r'Block rank and count $(R, P)$, $s=256$')
        ax.set_ylabel(label)
        ts.axes(ax)
        ts.legend(ax, loc='upper center', ncol=3 if panel else 2, columnspacing=1.0, fontsize=7.2,
                  handlelength=1.5, handletextpad=.4)
        ts.caption(ax, panel, caption)
    return fig


def render(folder, rows, plt, audit):
    """Write only the two existing figure stems and their QA files."""
    groups = _groups(rows)
    outputs = []
    with plt.rc_context():
        ts.apply(plt)
        for name, draw in [('experiment6_restart_window', _window_grid),
                           ('experiment6_block_rank', _rank_scan)]:
            fig = draw(groups, plt)
            try:
                ts.save(fig, Path(folder) / name, audit, plots)
            finally:
                plt.close(fig)
            outputs.append(name)
    return outputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    print(render(args.results, plots.load_rows(args.results), plots.setup(), args.audit))
