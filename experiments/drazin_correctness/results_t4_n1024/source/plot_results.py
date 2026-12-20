"""Redraw the correctness figure from saved observations; no solver is run.

Figure contract: compare the largest recorded transformed residual and solution
error at each Drazin index.  All completed observations are used; no means,
confidence intervals, clipping, smoothing or artificial point offsets are used.
The two rows distinguish the solver stopping test from the separate solution
accuracy assessment. Each method has its own column so that coincident values
remain independently visible. Axes are shared within each metric row.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter


METHODS = ('dgmres', 'tt_dgmres', 'tt_sdgmres')
LABELS = ('DGMRES', 'TT-DGMRES', 'TT-sDGMRES')


def draw(output):
    output = Path(output)
    source = output / 'results.csv'
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    with source.open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(row['status'] != 'completed' for row in rows):
        raise ValueError('This overview requires a completed result for every supplied run.')
    summaries = json.loads((output/'summary.json').read_text(encoding='utf-8'))
    manifest = json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    thresholds = {float(c['tol']) for c in manifest['solver_configs'].values()}
    if len(thresholds) != 1:
        raise ValueError('One common residual tolerance is required for this overview.')
    residual_tol = thresholds.pop()
    solution_tol = float(manifest['solution_success_threshold'])
    indices = sorted({int(row['index']) for row in rows})
    columns = ('true_relative_residual', 'relative_solution_error')
    maxima = {}
    for method in METHODS:
        for index in indices:
            values = [r for r in rows if r['method'] == method and int(r['index']) == index]
            if not values:
                raise ValueError('Missing method/index group.')
            record = {'method': method, 'index': index, 'runs': len(values)}
            summary = next(s for s in summaries if s['method'] == method and s['index'] == index)
            for column in columns:
                data = [float(row[column]) for row in values]
                if not all(math.isfinite(v) and v > 0 for v in data):
                    raise ValueError('Logarithmic panels require finite, positive measurements.')
                record[column] = max(data)
                if not math.isclose(record[column], float(summary['max_'+column]), rel_tol=1e-12):
                    raise ValueError('CSV and summary maxima disagree.')
            maxima[(method, index)] = record

    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 10,
        'axes.labelsize': 10, 'axes.titlesize': 10.5,
        'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5,
        'axes.linewidth': 0.7, 'lines.linewidth': 1.0,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'savefig.bbox': None,
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.1), sharex=True, sharey='row')
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.19, top=0.88,
                        wspace=0.20, hspace=0.35)
    styles = {
        'dgmres': dict(marker='o', markersize=3.2, markerfacecolor='black',
                       markeredgewidth=0.65, linestyle='-', linewidth=0.85, zorder=4),
        'tt_dgmres': dict(marker='s', markersize=7.3, markerfacecolor='white',
                          markeredgewidth=1.0, linestyle='--', linewidth=1.0, zorder=3),
        'tt_sdgmres': dict(marker='^', markersize=6.4, markerfacecolor='white',
                           markeredgewidth=1.0, linestyle=':', linewidth=1.25, zorder=5),
    }
    limits = []
    for column, threshold in zip(columns, (residual_tol, solution_tol)):
        values = [record[column] for record in maxima.values()]
        limits.append((min(min(values), threshold)*0.68,
                       max(max(values), threshold)*1.7))
    for row, column in enumerate(columns):
        for col, method in enumerate(METHODS):
            ax = axes[row, col]
            ax.semilogy(indices, [maxima[(method, index)][column] for index in indices],
                        color='black', **styles[method])
            ax.set_xlim(min(indices)-0.18, max(indices)+0.18)
            ax.set_xticks(indices)
            ax.set_ylim(*limits[row])
            if row == 1:
                ax.set_xlabel(r'Drazin index $a$', labelpad=5)
            ax.tick_params(which='both', top=True, right=True)
            ax.yaxis.set_major_locator(LogLocator(base=10))
            ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 3, 4, 5, 6, 7, 8, 9)))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(axis='y', which='major', color='0.86', linestyle=':', linewidth=0.5)
            panel_label = '('+chr(ord('a')+3*row+col)+')'
            ax.set_title(panel_label, loc='left', pad=6, fontsize=9.5)
            if row == 0:
                ax.set_title(LABELS[col], loc='center', pad=6, fontsize=10)
            threshold = (residual_tol, solution_tol)[row]
            ax.axhline(threshold, color='0.45', linestyle=(0, (5, 2.5)), linewidth=0.8, zorder=1)
    axes[0, 0].set_ylabel('Relative transformed\nresidual', labelpad=8)
    axes[1, 0].set_ylabel('Relative solution\nerror', labelpad=8)
    fig.text(0.5, 0.095,
             r'Each point: maximum over $N$, right-hand-side amplitudes and available seeds.',
             ha='center', va='center', fontsize=8.3)
    fig.text(0.5, 0.050,
             r'Gray dashed lines: residual tolerance $10^{-8}$ and solution-accuracy threshold $10^{-6}$.',
             ha='center', va='center', fontsize=8.3)
    fig.canvas.draw()
    # Preserve final, physical plot-area geometry even without the optional auditor.
    boxes = [ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted()) for ax in axes.flat]
    for box in boxes[1:]:
        for attribute in ('width', 'height'):
            assert abs(getattr(boxes[0], attribute)-getattr(box, attribute))*72 < 1.5
    qa_scripts = Path(__file__).resolve().parents[3]
    alignment = {'local_equal_panel_geometry': 'passed'}
    if (qa_scripts/'audit_panel_alignment.py').exists():
        sys.path.insert(0, str(qa_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        alignment = require_matplotlib_panel_alignment(
            fig, axes=list(axes.flat), panel_ids=list('abcdef'), strict=True,
            json_out=output/'correctness_overview.alignment.json')
    for suffix in ('png', 'pdf'):
        fig.savefig(output/f'correctness_overview.{suffix}', dpi=400)
    plt.close(fig)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash
    qa = {'source_rows': len(rows), 'excluded_rows': 0, 'source_sha256': original_hash,
          'aggregation': 'maximum within method/index over all N, zero amplitudes and available seeds',
          'spread': 'not applicable: observed maxima, not estimates of means',
          'point_offsets': 'none; each method has a separate column with common row scales',
          'residual_threshold': residual_tol, 'solution_threshold': solution_tol,
          'physical_size_inches': [7.2, 5.1],
          'data': list(maxima.values()), 'alignment_status': alignment.get('verdict', alignment)}
    (output/'correctness_overview.plot_metadata.json').write_text(
        json.dumps(qa, indent=2), encoding='utf-8')
    print(json.dumps({'rows': len(rows), 'outputs': ['correctness_overview.png', 'correctness_overview.pdf'],
                      'source_unchanged': True}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'results_t4')
    draw(parser.parse_args().output)
