"""Render the six measured L4 figures locally, preserving the raw records.

python -B render_ablation_gap.py --results results_L4 --audit

Experiment 3 contrasts elapsed times at a fixed seed with a separate component
profile. Experiment 5 tracks the full residual-gap bound and gives the two
accuracy measures after one cycle. Only identical traces share a curve.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from statistics import median

import plot_results as src

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trial_plot_style as ts


METHODS = src.METHODS[0], src.METHODS[2]
EPS = (1e-10, 1e-8, 1e-6, 1e-4)
SHORT = ('TT-DGMRES', 'TT-sDGMRES (full)', r'TT-sDGMRES ($\ell=2$)')


def title(row):
    n = f"{row['N']:,}".replace(',', '{,}')
    return rf"{row['case_id']}    ($N={n},\ a={row['index']}$)"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def save(fig, name):
    ts.save(fig, folder / name, args.audit, src)
    plt.close(fig)
    outputs.append(name)


def row_label(ax, dx, y, value, *, bold=False):
    ax.annotate(value, xy=(1, y), xycoords=('axes fraction', 'data'),
                xytext=(dx, 0), textcoords='offset points', annotation_clip=False,
                ha='center', va='center', fontweight='bold' if bold else 'normal',
                fontsize=8.5)


def ablation_axes(cases, readings, *, profile):
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.1))
    fig.subplots_adjust(left=.209, right=.744 if profile else .666, bottom=.111,
                        top=.869 if profile else .893, hspace=.87)
    for i, (ax, case) in enumerate(zip(axes, cases)):
        group = [r for r in readings if r['case_id'] == case and r['seed'] == 0]
        ts.axes(ax, grid='x')
        ts.caption(ax, i, title(group[0]), offset=40)
        vmax = max(r['solve_call_seconds'] for r in group)
        ax.set_xlim(0, vmax*1.08)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.set_ylim(2.55, -.55)
        ax.set_yticks(range(3), SHORT)
        ax.tick_params(axis='y', length=0, pad=5)
        ax.set_xlabel('Time per solve (s)' if not profile else 'Profiled time (s)')
        columns = ([(38, 'TT-round (s)'), (99, 'Projections')] if profile else
                   [(63, 'Median [min, max] (s)'), (142, 'Speedup')])
        for dx, label in columns:
            ax.annotate(label, xy=(1, 1), xycoords='axes fraction', xytext=(dx, 8), textcoords='offset points',
                        ha='center', va='bottom', fontsize=8.5)
        if profile:
            ax.annotate('■', xy=(1, 1), xycoords='axes fraction', xytext=(6,8),
                        textcoords='offset points', ha='center', va='bottom', fontsize=8.5,
                        color=ts.COLORS[0])
    return fig, axes


def ablation(rows):
    timings = [r for r in rows if r['phase'] == 'timing']
    profiles = [r for r in rows if r['phase'] == 'profile']
    cases = src.case_order(timings)
    check(len(cases) == 3 and len(timings) == 39 and len(profiles) == 9
          and all(src.success(r) for r in timings + profiles), 'Unexpected ablation data')
    from matplotlib.patches import Patch
    fig, axes = ablation_axes(cases, timings, profile=False)
    fig.text(.5, .976, 'Seed 0, three runs per method.    Speedup relative to TT-DGMRES.',
             va='top', ha='center')
    for i, (case, ax) in enumerate(zip(cases, axes)):
        group = [r for r in timings if r['case_id'] == case and r['seed'] == 0]
        for j, method in enumerate(src.METHODS):
            vals = [r['solve_call_seconds'] for r in group if r['method'] == method]
            check(len(vals) == 3, 'Missing timing repeat')
            lo, mid, hi = min(vals), median(vals), max(vals)
            if not j:
                baseline = mid
            ax.hlines(j, 0, mid, color=ts.COLORS[i], linestyle='-' if j == 2 else '--', linewidth=.75)
            ax.errorbar(mid, j, xerr=[[mid-lo], [hi-mid]], color=ts.COLORS[i],
                        fmt=('x', '+', '.')[j], ecolor=ts.COLORS[i],
                        ms=5., mew=.9, capsize=3.4, elinewidth=.75, zorder=4)
            digits = 2 if hi >= 10 else 3
            row_label(ax, 63, j, f'{mid:.{digits}f}  [{lo:.{digits}f}, {hi:.{digits}f}]')
            row_label(ax, 142, j, f'{baseline/mid:.2f}×', bold=j == 2)
    save(fig, 'ablation_time')

    # Keep the time for each operation in seconds. Pool only the non-focal
    # work, and check that every second in the original profile contributes.
    fig, axes = ablation_axes(cases, profiles, profile=True)
    names = ['TT-round after projection', 'Inner products and updates',
             'TT-round after matvec', 'Remaining work']
    from matplotlib.colors import to_rgb
    def tint(color, saturation):
        return tuple(1 - (1-c) * saturation for c in to_rgb(color))
    fills = [ts.COLORS[0], tint(ts.COLORS[1], .6), tint(ts.COLORS[2], .55), '.925']
    fig.legend(handles=[Patch(facecolor=c, edgecolor='.45', lw=.45, label=t)
                        for c, t in zip(fills, names)], ncol=2, frameon=True, facecolor='white', edgecolor='.8', fontsize=7.5,
               loc='upper center', bbox_to_anchor=(.5, .994), handlelength=1.55,
               handletextpad=.7, columnspacing=2.2)
    for case, ax in zip(cases, axes):
        for j, method in enumerate(src.METHODS):
            row, = [r for r in profiles if r['case_id'] == case and r['method'] == method]
            parts = row['metrics']['profile_seconds']
            check(row['seed'] == 0 and set(parts) == set(src.PROFILE_KEYS)
                  and all(v >= 0 for v in parts.values()), 'Invalid component breakdown')
            keys = ('round_after_projection', 'projection_dot_update', 'round_after_matvec')
            values = [parts[key] for key in keys]
            values.append(sum(v for k, v in parts.items() if k not in keys))
            left = 0.
            for v, color in zip(values, fills):
                ax.barh(j, v, left=left, height=.53, color=color, edgecolor='.4', lw=.4)
                left += v
            check(math.isclose(left, sum(parts.values())) and left < ax.get_xlim()[1],
                  'Profile total does not match the plotted segments')
            row_label(ax, 38, j, f'{values[0]:.3f}' if values[0] < 1 else f'{values[0]:.2f}')
            row_label(ax, 99, j, f"{src.scalar(row, 'projection_count'):,}")
    save(fig, 'ablation_profile')


def gap_panels(rows):
    from matplotlib.ticker import NullLocator
    cases = src.case_order(rows)
    check(len(rows) == 24 and len(cases) == 3 and all(
        r['status'] == 'cycle_limit' and r['config']['max_cycles'] == 1 for r in rows
    ), 'This rendering requires the complete one-cycle diagnostic series')
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 9.55))
    fig.subplots_adjust(left=.107, right=.97, bottom=.087, top=.931, wspace=.294, hspace=.369)
    for i, case in enumerate(cases):
        for j, method in enumerate(METHODS):
            ax = axes[i, j]
            ts.caption(ax, i*2+j, f'{case}   {SHORT[2*j]}', offset=41)
            group = sorted([r for r in rows if r['case_id'] == case and r['method'] == method],
                           key=src.eps)
            check(tuple(src.eps(r) for r in group) == EPS, 'Unexpected tolerances')
            history = []
            for row in group:
                series = src.gap_history(row, folder)
                check(all(math.isclose(pt['denominator'], src.scalar(row, 'transformed_rhs_norm'))
                          for pt in series), 'Inconsistent normalization')
                history.append([(p['total_steps'], p['gap_norm']/p['denominator'],
                                 p['bound_norm']/p['denominator']) for p in series])
            check(history[0] == history[1] == history[2] and all(len(t) == 16 for t in history),
                  'Replot individually if the three tight tolerances differ')
            for order, color, suffix in [(0, ts.COLORS[0], 'ε ≤ 10⁻⁶'),
                                         (3, ts.COLORS[1], 'ε = 10⁻⁴')]:
                x, gap, bound = zip(*history[order])
                check(all(1e-15 < v < 1e-3 for v in gap+bound), 'Gap outside plotting limits')
                for k, y in enumerate((gap, bound)):
                    ax.plot(x, y, marker=('.', 'x')[k], ls=('-', '--')[k],
                            color=color, lw=.7, ms=3.3, markeredgewidth=.8,
                            markevery=(k if order == 0 else 1-k, 2), zorder=2+k,
                            label=('Gap, ', 'Total bound, ')[k]+suffix)
            ax.set_yscale('log')
            ax.set_ylim(5e-16, 2e-3)
            ax.set_yticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3])
            ax.set_xlim(1.1, 19.9)
            ax.set_xticks([2, 6, 10, 14, 18])
            ax.set_xlabel('Arnoldi step')
            ax.set_ylabel('Gap and upper bound')
            ts.axes(ax)
            ts.legend(ax, loc='upper left', fontsize=7., labelspacing=.55, framealpha=1)
    fig.text(.5, .975, r'Normalization by $\|\mathcal{A}^{a} b\|_F$.    The curves coincide for $\varepsilon=10^{-10},10^{-8},10^{-6}$.',
             va='center', ha='center')
    save(fig, 'gap_bounds')

    # Give the two accuracy metrics the same panel geometry on all three pages.
    # Keep a visible scale on the Neumann problem without magnifying sub-1% differences.
    axes_scales = {
        'J6d3a2': ((-5, .8, 2.8, .5), (-5, 5.5, 8.0, .5)),
        'J6d3a3': ((-5, 2.8, 5.8, .5), (-4, 7.5, 10., .5)),
        'N8d3a1': ((-3, 3.3, 3.7, .1), (-1, 3.4, 3.7, .1)),
    }
    from matplotlib.ticker import MultipleLocator
    for case_num, case in enumerate(cases):
        data = [r for r in rows if r['case_id'] == case]
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.55))
        fig.subplots_adjust(left=.116, right=.964, bottom=.253, top=.844, wspace=.331)
        fig.suptitle(title(data[0])+'     |     One restart cycle', y=.975, fontsize=8.5)
        for i, (label, key) in enumerate([
                ('Relative transformed residual', 'true_relative_residual'),
                ('Relative solution error', 'relative_solution_error')]):
            ax = axs[i]
            ts.caption(ax, i, ('相对变换残差', '相对解误差')[i], offset=45)
            power, ymin, ymax, step = axes_scales[case][i]
            ax.set_ylabel(label.replace('transformed residual', 'transformed\nresidual')+rf' ($\times 10^{{{power}}}$)')
            ax.set_ylim(ymin, ymax)
            ax.yaxis.set_major_locator(MultipleLocator(step))
            ax.ticklabel_format(axis='y', style='plain', useOffset=False)
            for j, method in enumerate(METHODS):
                group = sorted([r for r in data if r['method'] == method], key=src.eps)
                y = [src.scalar(r, key)/10**power for r in group]
                check(all(ymin < v < ymax for v in y), 'Accuracy metric outside the axis limits')
                ax.plot(EPS, y, ls=('--', '-')[j], marker=('x', '.')[j],
                        ms=3.8, color=ts.COLORS[case_num], mew=.85, lw=.7, label=SHORT[2*j])
                if case == 'N8d3a1':
                    ax.annotate(f'{y[1]:.4f}', xy=(EPS[1], y[1]), xytext=(26, (22 if i else 11) if j else -11),
                                textcoords='offset points', va='center', ha='center', fontsize=7.4)
            ax.set_xscale('log')
            ax.set_xlim(10**-10.5, 10**-3.5)
            ax.set_xticks(EPS)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlabel(r'TT truncation tolerance $\varepsilon$')
            ts.axes(ax)
            ts.legend(ax, loc='upper left' if not i or case == 'N8d3a1' else 'lower center', framealpha=1)
        save(fig, 'gap_tolerance_'+src.safe_name(case))


def document_series(rows):
    # Retain the single runs of the other seeds separately from the repeated
    # timings. List the three measured terms at each resolvable final point.
    singles, terms = [], []
    for r in rows:
        if r['phase'] == 'timing' and r['seed'] != 0:
            singles.append({k:r[k] for k in ('case_id', 'method', 'seed', 'solve_call_seconds')})
        if r['experiment'] != 'gap':
            continue
        h = src.gap_history(r, folder)
        p = h[-1]
        if not p['gap_above_numeric_floor']:
            continue
        contributions = {k:p[k] for k in ['initial_error_norm', 'column_weighted_bound',
            'transformed_reconstruction_norm', 'bound_norm', 'gap_norm', 'denominator']}
        check(math.isclose(p['bound_norm'], p['initial_error_norm'] + p['column_weighted_bound'] +
                           p['transformed_reconstruction_norm']), 'Inconsistent gap bound')
        terms.append(dict(case_id=r['case_id'], method=r['method'], eps_basis=src.eps(r),
                          max_tt_rank=src.scalar(r, 'max_tt_rank'), **contributions))
    check(len(singles) == 12 and len(terms) == 6, 'Unexpected data count')
    return singles, terms


if __name__ == '__main__':
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    folder = args.results.resolve()
    rows = src.load_rows(folder)
    meta = json.loads((folder/'figure_manifest.json').read_text(encoding='utf-8'))
    check(not meta['smoke_check'] and meta['gap_bound'] == 'bound_norm'
          and meta['counts']['records'] == len(rows) == 72, 'Not the formal L4 dataset')
    outputs = []
    plt = src.setup_plotting()
    ts.apply(plt)
    singles, terms = document_series(rows)
    ablation([r for r in rows if r['experiment'] == 'ablation'])
    gap_panels([r for r in rows if r['experiment'] == 'gap'])
    check(meta['figures'] == outputs, 'Unexpected figure list')
    meta['data_selection'].update(time_panel='27 timings at seed 0. Twelve single timings at seeds 1 and 2 tabulated separately.',
        profile_panel='Nine instrumented profiles, one per case and method. Absolute times in seconds.')
    meta['local_renderer'] = dict(script=Path(__file__).name,
        sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        style_sha256=hashlib.sha256(Path(ts.__file__).read_bytes()).hexdigest(),
        single_seed_timings=singles, final_gap_terms_above_floor=terms,
        treatment=['Timing medians and ranges at seed 0. Speedup is baseline median divided by method median.',
                   'Green segments and TT-round column both indicate rounding after projection.',
                   'Three equal tight tolerance trajectories share one curve. All 384 observations represented.',
                   'Total gap bound and measured gap are normalized by the Frobenius norm of the transformed RHS.',
                   'Each tolerance pair shows a single cycle. Constant ranks and single valid ratios are tabulated instead.'])
    meta['rendered_visual_review'] = 'pending'
    src.dump_json(folder/'figure_manifest.json', meta)
    print('Rendered', outputs)
