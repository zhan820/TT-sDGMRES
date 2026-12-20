"""Plot recorded convergence histories, without running or reconstructing solvers.

A true-residual curve requires a separate trace at every available least-squares
step. Model mode uses the original small-problem residuals and marks the sparse
true-residual checks explicitly. Timed mode uses only paired observations from
the original solve, never the separately collected, untimed per-step trace.
Run python plot_results.py --metric timed to draw the time-domain comparison.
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
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MultipleLocator

METHODS = ('dgmres', 'tt_dgmres', 'tt_sdgmres')
LABELS = ('DGMRES', 'TT-DGMRES', 'TT-sDGMRES')
STYLES = {
    'dgmres': dict(marker='o', markersize=3.4, markerfacecolor='black',
                   markeredgewidth=0.6, linestyle='-', linewidth=0.85, zorder=3),
    'tt_dgmres': dict(marker='s', markersize=4.8, markerfacecolor='white',
                      markeredgewidth=0.8, linestyle=(0, (5, 3)), linewidth=1.0, zorder=4),
    'tt_sdgmres': dict(marker='^', markersize=4.6, markerfacecolor='white',
                       markeredgewidth=0.8, linestyle=(0, (1.5, 2)), linewidth=1.1, zorder=5),
}


def _points(records, field):
    steps = [int(r['total_arnoldi_steps']) for r in records]
    values = [float(r[field]) for r in records]
    if not steps or any(b <= a for a, b in zip(steps, steps[1:])):
        raise ValueError('Residual history must have strictly increasing Arnoldi steps.')
    if any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('Logarithmic curves require positive finite observations.')
    return steps, values


def prepare_data(output, metric='model', amplitude=1.0, seed=0, trace_file=None):
    """Validate plot inputs without drawing or changing any file."""
    output = Path(output)
    source = output/'results.csv'
    with source.open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(r['status'] != 'completed' for r in rows):
        raise ValueError('Completed result records are required.')
    if metric not in ('model', 'true', 'timed'):
        raise ValueError("metric must be 'model', 'true' or 'timed'.")
    if metric == 'timed' and trace_file is not None:
        raise ValueError('Timed checks must come from the same solve as the timestamps.')
    manifest = json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    thresholds = {float(c['tol']) for c in manifest['solver_configs'].values()}
    if len(thresholds) != 1:
        raise ValueError('A common residual tolerance is required.')
    problem_size = max(int(r['N']) for r in rows)
    selected = [r for r in rows if int(r['N']) == problem_size
                and float(r['zero_amplitude']) == float(amplitude)
                and int(r['seed']) == (int(seed) if r['method'] == 'tt_sdgmres' else 0)]
    indices = sorted({int(r['index']) for r in selected})
    if not indices or len(indices) > 4:
        raise ValueError('The 2-by-2 figure requires one to four available indices.')
    traces, trace_hash, trace_provenance = {}, None, None
    if metric == 'true':
        if trace_file is None:
            raise ValueError('True mode requires a complete separately recorded trace file.')
        trace_file = Path(trace_file)
        trace_hash = hashlib.sha256(trace_file.read_bytes()).hexdigest()
        raw = json.loads(trace_file.read_text(encoding='utf-8'))
        if not raw.get('complete', False):
            raise ValueError('The diagnostic trace batch is not complete.')
        trace_provenance = {
            'environment': raw.get('environment', {}),
            'purpose': raw.get('metadata', {}).get('purpose'),
            'formal_reference_gpu': raw.get('metadata', {}).get('formal_reference_gpu'),
            'trace_definition': raw.get('metadata', {}).get('trace_definition'),
            'diagnostic_policy': raw.get('metadata', {}).get('diagnostic_policy'),
        }
        for item in raw['records']:
            if item['run_key'] in traces:
                raise ValueError('Duplicate run key in trace file.')
            traces[item['run_key']] = item
    curves = []
    for index in indices:
        for method in METHODS:
            matches = [r for r in selected if int(r['index']) == index and r['method'] == method]
            if len(matches) != 1:
                raise ValueError(f'Expected one record for {method}, a={index}.')
            record = matches[0]
            history_file = output/'histories'/(record['run_key']+'.json')
            h = json.loads(history_file.read_text(encoding='utf-8'))
            model = [{'total_arnoldi_steps': 0, 'model_relative_residual': 1.0}] + h['model_history']
            expected_steps, model_values = _points(model, 'model_relative_residual')
            checks, checked_values = _points(h['history'], 'true_relative_residual')
            if metric == 'true':
                if record['run_key'] not in traces:
                    raise ValueError('Missing true-residual trace: '+record['run_key'])
                item = traces[record['run_key']]
                if not item.get('verification', {}).get('passed', False):
                    raise ValueError('The diagnostic trace did not pass terminal/history verification.')
                for field, expected in [('method', method), ('index', index),
                                        ('zero_amplitude', float(amplitude)), ('seed', int(record['seed']))]:
                    if item[field] != expected:
                        raise ValueError('Trace metadata mismatch: '+field)
                steps, values = _points(item['trace'], 'true_relative_residual')
                if steps != expected_steps:
                    raise ValueError('True trace must cover every small-problem step plus step zero.')
                if not math.isclose(values[-1], float(record['true_relative_residual']),
                                    rel_tol=1e-5, abs_tol=1e-12):
                    raise ValueError('Final true trace and saved terminal result disagree.')
            elif metric == 'timed':
                seconds = [float(row['seconds']) for row in h['history']]
                if (any(not math.isfinite(t) or t < 0 for t in seconds)
                        or any(t1 >= t2 for t1, t2 in zip(seconds, seconds[1:]))
                        or seconds[-1] > float(record['wall_seconds']) + 1e-6
                        or checks[0] != 0 or len(checks) < 2):
                    raise ValueError('Invalid checkpoint times for ' + record['run_key'])
                if not math.isclose(checked_values[-1], float(record['true_relative_residual']),
                                    rel_tol=1e-5, abs_tol=1e-12):
                    raise ValueError('Last timed check and saved terminal result disagree.')
                steps, values = checks, checked_values
            else:
                steps, values = expected_steps, model_values
            if steps[-1] != int(record['iterations']):
                raise ValueError('Last recorded step disagrees with the saved Arnoldi step count.')
            curves.append({'run_key': record['run_key'], 'method': method, 'index': index,
                           'seed': int(record['seed']), 'steps': steps, 'values': values,
                           'check_steps': checks, 'check_values': checked_values,
                           'history_sha256': hashlib.sha256(history_file.read_bytes()).hexdigest()})
            if metric == 'timed':
                curves[-1]['seconds'] = seconds
    return {'output': output, 'source': source,
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'source_rows': len(rows), 'N': problem_size, 'indices': indices,
            'selected_rows': len(curves), 'amplitude': float(amplitude), 'seed': int(seed),
            'residual_threshold': thresholds.pop(), 'metric': metric, 'curves': curves,
            'trace_sha256': trace_hash, 'trace_provenance': trace_provenance}


def draw(output, metric='model', amplitude=1.0, seed=0, trace_file=None, output_dir=None):
    data = prepare_data(output, metric, amplitude, seed, trace_file)
    output = Path(output_dir) if output_dir is not None else data['output']
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 10,
        'axes.labelsize': 10, 'axes.titlesize': 10.5,
        'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'axes.linewidth': 0.65, 'lines.linewidth': 1.0,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.major.width': 0.65, 'ytick.major.width': 0.65,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'savefig.bbox': None,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.12, right=0.975, bottom=0.175, top=0.865,
                        wspace=0.16, hspace=0.28)
    timed = metric == 'timed'
    if timed:
        xupper = max(1, math.ceil(max(c['seconds'][-1] for c in data['curves'])))
    else:
        max_step = max(c['steps'][-1] for c in data['curves'])
        xupper = max(5, math.ceil(max_step/5)*5)
    all_values = [v for c in data['curves'] for v in c['values']]
    ylower = min(1e-9, 10**math.floor(math.log10(min(all_values))))
    yupper = max(2.25 if timed else 1.4, max(all_values)*1.2)
    if timed:
        ylower = min(1.05e-10, ylower)
    handles = []
    for number, (ax, index) in enumerate(zip(axes.flat, data['indices'])):
        for position, method in enumerate(METHODS):
            c = next(c for c in data['curves'] if c['index'] == index and c['method'] == method)
            # Marker placement changes only which recorded points are marked.
            marks = (None if timed else list(range(1+position, len(c['steps']), 5)) or [len(c['steps'])-1])
            line, = ax.semilogy(c['seconds' if timed else 'steps'], c['values'], color='black',
                               markevery=marks, **STYLES[method])
            if number == 0:
                handles.append(line)
            if timed and min(c['values']) <= data['residual_threshold']:
                t = next(t for t, val in zip(c['seconds'], c['values']) if val <= data['residual_threshold'])
                align = 'left' if t < 0.09*xupper else 'right' if t > 0.91*xupper else 'center'
                ax.text(t, 8.5e-10, f'{t:.3f}', ha=align, va='center', fontsize=8.0)
            if metric == 'model':
                ax.plot(c['check_steps'][1:], c['check_values'][1:],
                        linestyle='none', marker='x', color='black', markersize=5.0,
                        markeredgewidth=0.9, zorder=7)
        ax.axhline(data['residual_threshold'], color='0.5', linewidth=0.7,
                   linestyle=(0, (7, 3)), zorder=1)
        margin = xupper * 0.03 if timed else 0.6
        ax.set_xlim(-margin, xupper + margin)
        ax.set_ylim(ylower, yupper)
        major = xupper / 5 if timed else (10 if xupper >= 30 else 5)
        ax.xaxis.set_major_locator(MultipleLocator(major))
        ax.xaxis.set_minor_locator(MultipleLocator(major/2 if timed or xupper >= 30 else 1))
        ticks = [10.**e for e in range(int(math.log10(ylower)), 1) if e % 2 == 0]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.tick_params(which='both', top=True, right=True)
        ax.grid(axis='y', which='major', color='0.88', linestyle=':', linewidth=0.45)
        ax.set_title('('+chr(ord('a')+number)+')', loc='left', pad=7, fontsize=10)
        ax.set_title(r'$a='+str(index)+'$', loc='center', pad=7, fontsize=11)
        if number >= 2:
            ax.set_xlabel('Elapsed solve time (s)' if timed else 'Cumulative Arnoldi steps', labelpad=5)
        if number % 2 == 0 and not timed:
            ax.set_ylabel('True relative transformed residual' if metric == 'true'
                          else 'Relative model residual', labelpad=6)
    for ax in list(axes.flat)[len(data['indices']):]:
        ax.set_visible(False)
    fig.legend(handles, LABELS, loc='upper center', bbox_to_anchor=(0.54, 0.985),
               ncol=3, frameon=False, handlelength=3.5, handletextpad=0.65,
               columnspacing=2.0, fontsize=10)
    if timed:
        fig.text(0.032, 0.52, 'True relative transformed residual', rotation=90, rotation_mode='anchor',
                 ha='center', va='center', fontsize=11)
    fig.text(0.545, 0.083,
             f"N = {data['N']}     Generalized-nullspace amplitude = {amplitude:g}     Sketch seed = {seed}",
             ha='center', va='center', fontsize=8.6)
    footer = (r'True residuals at every available iterate; horizontal line: tolerance $10^{-8}$.'
              if metric == 'true' else
              r'Curves: model residuals; crosses: true-residual checks; tolerance: $10^{-8}$.')
    if timed:
        threshold_label = (r'$10^{-8}$' if data['residual_threshold'] == 1e-8
                           else f"{data['residual_threshold']:g}")
        footer = 'Lines join measured checks. Labels give the first verified time (s) at tolerance ' + threshold_label + '.'
    fig.text(0.545, 0.039, footer, ha='center', va='center', fontsize=8.5)
    fig.canvas.draw()
    used_axes = list(axes.flat)[:len(data['indices'])]
    boxes = [ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted()) for ax in used_axes]
    for box in boxes[1:]:
        for attribute in ('width', 'height'):
            assert abs(getattr(boxes[0], attribute)-getattr(box, attribute))*72 < 1.5
    qa_scripts = Path(__file__).resolve().parents[1]
    alignment = {'local_equal_panel_geometry': 'passed'}
    if (qa_scripts/'audit_panel_alignment.py').exists():
        sys.path.insert(0, str(qa_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        alignment = require_matplotlib_panel_alignment(
            fig, axes=used_axes, panel_ids=list('abcd')[:len(used_axes)], strict=True,
            json_out=output/'correctness_overview.alignment.json')
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(output/f'correctness_overview.{suffix}', dpi=400)
    plt.close(fig)
    assert hashlib.sha256(data['source'].read_bytes()).hexdigest() == data['source_sha256']
    qa = {k: v for k, v in data.items() if k not in ('output', 'source')}
    qa.update({
        'figure_question': 'How do three methods converge on identical Drazin-solution problems?',
        'archetype': 'quantitative_grid', 'physical_size_inches': [7.2, 5.5],
        'selection_rule': 'largest supplied N, specified generalized-nullspace amplitude and sketch seed; all available indices',
        'unplotted_rows': data['source_rows']-data['selected_rows'],
        'unplotted_rows_destination': 'All original observations remain in the terminal-results tables.',
        'aggregation': 'none; each curve is one observed run',
        'spread': 'not applicable to fixed-seed trajectories; other seeds are in the terminal table',
        'interpolation': 'none; line segments join recorded points only',
        'point_offsets': 'none; method markers use different recorded steps',
        'true_denominator': 'norm(A^a b)',
        'model_denominator': 'original model_denominator; sketched method uses norm(S A^a b) in each cycle',
        'font_contract': 'User-requested monochrome SIAM-style serif typography replaces the Nature default sans-serif.',
        'alignment_status': alignment.get('verdict', alignment),
    })
    if timed:
        qa.update(horizontal_axis='history.seconds', time_unit='s',
                  time_origin='start of solve including initialization and residual checks',
                  point_offsets='none, all timestamped checks are shown',
                  observation_count=sum(len(c['seconds']) for c in data['curves']),
                  figure_question='When did each solver verify the specified residual tolerance?')
    (output/'correctness_overview.plot_metadata.json').write_text(json.dumps(qa, indent=2), encoding='utf-8')
    print(json.dumps({'selected_runs': data['selected_rows'], 'metric': metric,
                      'outputs': ['correctness_overview.png', 'correctness_overview.pdf', 'correctness_overview.svg'],
                      'source_unchanged': True}))
    return qa


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'results_t4_n1024')
    parser.add_argument('--metric', choices=('model', 'true', 'timed'), default='model')
    parser.add_argument('--amplitude', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--trace-file', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    draw(args.output, args.metric, args.amplitude, args.seed, args.trace_file, args.output_dir)

