"""Plot the three L4 Neumann traces and the optional projected solve.

From the repository root, run
    python -B experiments/drazin_correctness/plot_neumann_time.py --audit
    python -B experiments/drazin_correctness/plot_neumann_time.py --windows --audit
    python -B experiments/drazin_correctness/plot_neumann_time.py --seven --audit

The input CSV is the source data.  The solver's synchronized clock excludes
extra diagnostic reconstructions and retains the required convergence checks.
The common initial condition is plotted at zero. The window comparison uses
a shared linear time axis, while the full comparison uses linear-log time.
All measured points, including the initialization checks, keep their times.
The order-seven plot draws all measurements, marking at most five per
method, including the last check even when it lies above tolerance.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, FixedLocator, MaxNLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import trial_plot_style as trial_style

PROJECTED = 'projected_tt_sdgmres'
METHODS = {
    'dgmres': ('DGMRES', '--', 'x', 3.5),
    'tt_dgmres': ('TT-DGMRES', '-', '.', 5.0),
    'tt_sdgmres': ('TT-sDGMRES', '-.', '^', 3.8),
    PROJECTED: ('Projected TT-sDGMRES', ':', 's', 3.35),
}
TOL = 1.e-8
LINEAR_UNTIL = 0.01  # seconds
WINDOW_METHODS = ('tt_sdgmres', PROJECTED)
WINDOW_STYLES = {1: ('-', 'o', 2.8), 2: ('--', '^', 3.7)}


def auditors():
    root = Path(__file__).resolve().parents[1]
    folder = Path(os.environ.get('NATURE_FIGURE_SCRIPTS', root))
    return folder if (folder / 'audit_panel_alignment.py').is_file() else None


def read_traces(path, windows=False, seven=False):
    """Reject partial traces, reordered times, and extra methods or seeds."""
    keys = [(m, w) for m in WINDOW_METHODS for w in WINDOW_STYLES] if windows else METHODS
    data = {key: [] for key in keys}
    with path.open('r', encoding='utf-8-sig', newline='') as src:
        for line, row in enumerate(csv.DictReader(src), 2):
            method = row['method']
            key = (method, int(row['window'])) if windows else method
            if key not in data or int(row['seed']) != 0:
                raise ValueError(f'Unexpected method or seed on line {line}')
            point = dict(time=float(row['seconds']), residual=float(row['true_relative_residual']),
                         step=int(row['total_arnoldi_steps']), cycle=int(row['cycle']),
                         kind=row['record_kind'])
            if (not math.isfinite(point['residual']) or point['residual'] <= 0
                    or not math.isfinite(point['time']) or point['time'] < 0
                    or (point['time'] == 0 and not (seven and not data[key]))):
                raise ValueError(f'Invalid time or residual on line {line}')
            if not data[key]:
                if (point['kind'], point['step'], point['cycle']) != ('initial', 0, 0):
                    raise ValueError(f'Missing initial condition for {key}')
                if point['residual'] != 1.:
                    raise ValueError(f'Unexpected relative residual at x0=0 for {key}')
            else:
                prev = data[key][-1]
                projected = method == PROJECTED
                # Lifting a reduced iterate and initializing its correction
                # both cost time without advancing the Arnoldi step counter.
                allowed = ('diagnostic', 'solver_check')
                if projected:
                    allowed += ('projected_check', 'correction_initial')
                if (point['time'] <= prev['time'] or point['step'] < prev['step']
                        or (not projected and point['step'] == prev['step'])
                        or point['cycle'] < 0
                        or (point['cycle'] < prev['cycle'] and point['kind'] != 'correction_initial')
                        or point['kind'] not in allowed):
                    raise ValueError(f'Check the measurement order on line {line}')
            data[key].append(point)
    if not windows and not seven and not data[PROJECTED]:
        del data[PROJECTED]
    for key, rows in data.items():
        last_kinds = ('solver_check', 'projected_check') if seven else ('solver_check',)
        if len(rows) < 2 or rows[-1]['kind'] not in last_kinds:
            raise ValueError(f'Missing final solver check for {key}')
    return data


def sparse_markers(ax, curve, rows, key):
    """Select real samples at roughly equal distances on the printed curve."""
    xy = ax.transData.transform(curve.get_xydata())
    lengths = [0.]
    for left, right in zip(xy, xy[1:]):
        lengths.append(lengths[-1] + math.dist(left, right))
    candidates = [i for i, row in enumerate(rows, 1) if row['step'] > 0]
    if len(candidates) <= 5:
        return candidates
    # Stagger symbols where two trajectories share an early segment.
    offset = {'dgmres': -.055, PROJECTED: -.055, 'tt_sdgmres': -.025, 'tt_dgmres': 0.}[key]
    marks = {min(candidates, key=lambda i: abs(lengths[i] - lengths[-1]*(f+offset)))
             for f in (.20, .40, .60, .80)}
    return sorted(marks | {candidates[-1]})


def graph(data, seven=False):
    trial_style.apply(plt)
    plt.rcParams['path.simplify'] = False
    projected = PROJECTED in data
    size = (5.85, 3.60) if projected else (5.20, 3.40)
    fig, ax = plt.subplots(figsize=(6.3, 4.05) if seven else size)
    fig.subplots_adjust(left=.145, bottom=.162, right=.965, top=.83 if seven else .958)
    last = max(rows[-1]['time'] for rows in data.values())
    first_decade = -2
    if seven:
        # Use the shortest recorded run to select the linear region. A
        # fixed 10 ms knee wastes plot width for long seven-mode runs.
        shortest = min(rows[-1]['time'] for rows in data.values())
        first_decade = math.floor(math.log10(shortest / 3))
    knee = 10.**first_decade if seven else LINEAR_UNTIL
    ax.set_xscale('symlog', linthresh=knee, linscale=.7, base=10)
    ax.set_yscale('log')
    ax.set_xlabel('Cumulative solve time (s)')
    ax.set_ylabel('True relative transformed residual')
    right = last * (1.23 if seven else 1.45)
    limit = right if seven else last
    decades = [10.**j for j in range(first_decade, math.floor(math.log10(limit)) + 1)]
    # Supply intermediate labels when the checks span only a few decades.
    multiples = (1, 2, 5) if seven and len(decades) <= 3 else (1,)
    ticks = [d*m for d in decades for m in multiples if d*m <= limit]
    ax.set_xticks([0., *ticks], ['0', *(f'{v:g}' for v in ticks)])
    ax.xaxis.set_minor_locator(FixedLocator([knee/2] +
                              [v*m for v in decades for m in (2,5) if m not in multiples]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=16))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5), numticks=16))
    ax.yaxis.set_minor_formatter(NullFormatter())
    for color, key in zip(trial_style.COLORS, METHODS):
        if key not in data:
            continue
        label, dash, mark, size = METHODS[key]
        rows = data[key]
        x = [r['time'] for r in rows]
        y = [r['residual'] for r in rows]
        # x0 = 0 fixes the normalized residual at one before the first timed check.
        # Keep the zero-step checks unmarked so only the common start is highlighted.
        first_marker = .055 if key == 'dgmres' else .19
        curve, = ax.plot([0., *x], [1., *y], label=label, color=color, lw=.88, ls=dash, marker=mark,
                         markersize=size, markeredgewidth=.75, markevery=(first_marker, .060),
                         markerfacecolor='white' if mark in ('^', 's') else color)
        if (tuple(curve.get_xydata()[0]) != (0., 1.)
                or list(curve.get_xdata()[1:]) != x or list(curve.get_ydata()[1:]) != y):
            raise RuntimeError(f'Plotted coordinates differ from the CSV for {key}')
    ax.plot(0, 1, marker='o', ms=3.6, color='black', mew=0, clip_on=False, zorder=5)
    ax.axhline(TOL, color='.4', ls=':', lw=.85, zorder=1.6,
               label=r'Tolerance $10^{-8}$')
    ax.margins(y=.045)
    ax.set_xlim(0, right)
    trial_style.axes(ax)
    if seven:
        for key, curve in zip(METHODS, ax.lines[:len(METHODS)]):
            curve.set_markevery(sparse_markers(ax, curve, data[key], key))
        if last >= 1200.:
            # Preserve the overrun through reconstruction and certification.
            ax.axvspan(1200., right, color='.962', zorder=0, lw=0)
            ax.axvline(1200., color='.42', ls='--', lw=.65, zorder=1.5,
                       label='Soft limit (1200 s)')
        # An external key cannot hide an early stop or a slow plateau.
        trial_style.legend(ax, loc='lower center', bbox_to_anchor=(.5, 1.02),
                      fontsize=7.8, ncol=3, handlelength=2.6, columnspacing=1.4,
                      frameon=False, borderaxespad=.15)
    elif projected:
        # The setup cost varies. Place the first square on a genuine Arnoldi
        # update and stagger the others by display distance, retaining the
        # unmarked initialization and every measured point on the line.
        line = next(l for l in ax.lines if l.get_label() == METHODS[PROJECTED][0])
        positions = ax.transData.transform(line.get_xydata())
        spacing = .060 * math.hypot(ax.bbox.width, ax.bbox.height)
        marks = []
        for i,row in enumerate(data[PROJECTED],1):
            if row['step'] > 0 and (not marks or math.dist(positions[i], positions[marks[-1]]) >= spacing):
                marks.append(i)
        line.set_markevery(marks or [len(positions)-1])
        # Keep the longer four-method key above the tolerance line, clear of
        # the upper-right part of the TT-DGMRES trace.
        trial_style.legend(ax, loc='lower left', bbox_to_anchor=(0., .065), fontsize=7.5,
                      handlelength=2.7, borderaxespad=.75, framealpha=1)
    else:
        trial_style.legend(ax, loc='upper right', fontsize=8, handlelength=2.7,
                      borderaxespad=.75, framealpha=1)
    return fig


def window_graph(data):
    """Compare projection windows within each solver, preserving every measurement."""
    trial_style.apply(plt)
    plt.rcParams['path.simplify'] = False
    fig, panels = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.25, 3.55))
    fig.subplots_adjust(left=.105, bottom=.218, right=.97, top=.956, wspace=.105)
    last = max(rows[-1]['time'] for rows in data.values())
    panels[0].set_xlim(0, 1.055 * last)
    panels[0].xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    panels[0].set_yscale('log')
    residuals = [r['residual'] for rows in data.values() for r in rows]
    bottom, top = min(TOL, min(residuals)), max(1., max(residuals))
    padding = (top / bottom) ** .058
    panels[0].set_ylim(bottom / padding, top * padding)
    panels[0].yaxis.set_major_locator(LogLocator(base=10, numticks=16))
    panels[0].yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5), numticks=16))
    panels[0].yaxis.set_minor_formatter(NullFormatter())
    panels[0].set_ylabel('True relative transformed residual')
    for i, (ax, method) in enumerate(zip(panels, WINDOW_METHODS)):
        color = trial_style.COLORS[list(METHODS).index(method)]
        for w, (style, marker, size) in WINDOW_STYLES.items():
            rows = data[method, w]
            x = [r['time'] for r in rows]
            y = [r['residual'] for r in rows]
            line, = ax.plot([0., *x], [1., *y], label=rf'$\ell = {w}$',
                            color=color, ls=style, lw=.95, marker=marker, ms=size,
                            mfc=color if w == 1 else 'white', mew=.75)
            # Place the final marker exactly at certification. Work back from
            # there, skipping markers too close to the vertical axis to print.
            pts = ax.transData.transform(line.get_xydata())
            gap = .083 * math.hypot(ax.bbox.width, ax.bbox.height)
            marks = [len(rows)]
            for j in range(len(rows)-1, 0, -1):
                if pts[j, 0]-ax.bbox.x0 > size*fig.dpi/72 and math.dist(pts[j], pts[marks[-1]]) >= gap:
                    marks.append(j)
            line.set_markevery(marks[::-1])
            if (list(line.get_xdata()) != [0., *x] or list(line.get_ydata()) != [1., *y]):
                raise RuntimeError(f'Window {w} trace for {method} differs from source')
        ax.plot(0, 1, marker='o', ms=3.6, color='black', mew=0, clip_on=False, zorder=5)
        ax.axhline(TOL, color='.4', ls=':', lw=.85, zorder=1.6, label=r'Tolerance $10^{-8}$')
        ax.set_xlabel('Cumulative solve time (s)')
        trial_style.axes(ax)
        trial_style.legend(ax, loc='upper right', fontsize=8, handlelength=2.6,
                      borderaxespad=.8, framealpha=1)
        trial_style.caption(ax, i, METHODS[method][0], offset=41)
    return fig


def render(folder, audit=True, windows=False, seven=False):
    path = folder / ('window_trace.csv' if windows else 'trace.csv')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    data = read_traces(path, windows, seven)
    stem = folder / ('neumann_window' if windows else 'neumann_time')
    with plt.rc_context():
        fig = window_graph(data) if windows else graph(data, seven)
        if not windows:
            knee = fig.axes[0].xaxis.get_transform().linthresh
        if seven:
            marker_steps = {key: [data[key][i-1]['step'] for i in line.get_markevery()]
                            for key, line in zip(METHODS, fig.axes[0].lines)}
        try:
            trial_style.save(fig, stem, audit, sys.modules[__name__])
        finally:
            plt.close(fig)
    qa = stem.with_suffix('.qa.json')
    notes = json.loads(qa.read_text(encoding='utf-8'))
    order = 7 if seven else 5
    notes.update(source_data=path.name, source_sha256=digest, n=12, order=order, N=12**order,
                 tolerance=TOL, seed=0, x='seconds', y='true_relative_residual',
                 axes=('linear time' if windows else 'linear-log time') + ', logarithmic residual',
                 common_initial_condition=dict(seconds=0, residual=1, measured=False),
                 time_unit='s', aggregation='none, one trace per method' + (' and window' if windows else ''),
                 omitted_rows=0, style_reuse='style only', trace_summary={
                     (f'{key[0]}_window_{key[1]}' if windows else key):
                     dict(points=len(rows), last_check=rows[-1]) for key, rows in data.items()})
    if not windows:
        notes['linear_until_seconds'] = knee
    if seven:
        notes['marked_arnoldi_steps'] = marker_steps
        notes['sampling'] = {
            key: {kind: sum(p['kind'] == kind for p in rows)
                  for kind in sorted({p['kind'] for p in rows})}
            for key, rows in data.items()
        }
        notes['above_tolerance_at_last_check'] = [
            key for key, rows in data.items() if rows[-1]['residual'] > TOL]
    qa.write_text(json.dumps(notes, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(notes['trace_summary'], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path)
    parser.add_argument('--audit', action=argparse.BooleanOptionalAction, default=True)
    target = parser.add_mutually_exclusive_group()
    target.add_argument('--windows', action='store_true', help='Compare windows 1 and 2 in the sketched solvers.')
    target.add_argument('--seven', action='store_true', help='Compare all four methods for the 12^7 problem.')
    args = parser.parse_args()
    folder = args.results or HERE / ('results_neumann_12pow7' if args.seven else 'results_neumann_L4')
    render(folder, args.audit, args.windows, args.seven)
