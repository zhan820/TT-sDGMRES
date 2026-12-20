"""Plot measured storage-scaling results; never creates or substitutes data.

Figure contract: how do actual storage and elapsed work change with N, and is
the achieved solution accuracy retained?  The quantitative 2-by-2 grid shows
elapsed solve time, basis storage, allocated GPU peak, and solution error.
All curves are black, with distinct markers and line styles.  TT-sDGMRES uses
the median and full range over the recorded sketch seeds, not a timing CI.

Usage: python plot_results.py --results results_A100 [--display] [--audit]
The display option embeds figures and a result table in a live notebook.
Colab rendering remains possible without the optional local figure auditors;
their absence is recorded as pending QA, never reported as an audit pass.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

METHODS = ('dgmres', 'tt_dgmres', 'tt_sdgmres')
LABELS = {'dgmres': 'DGMRES', 'tt_dgmres': 'TT-DGMRES', 'tt_sdgmres': 'TT-sDGMRES'}
STYLES = {'dgmres': ('o', '-'), 'tt_dgmres': ('s', '--'), 'tt_sdgmres': ('^', '-.')}
MIB = 2**20
METRICS = ('solve_call_seconds', 'peak_basis_bytes', 'peak_gpu_allocated_bytes',
           'relative_solution_error', 'true_relative_residual', 'iterations',
           'operator_storage_bytes', 'solution_storage_bytes', 'max_tt_rank')
NONRUN = {'skipped_memory_budget', 'cuda_out_of_memory', 'out_of_memory',
          'skipped', 'failed', 'timeout_before_result'}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


def numeric(row, key):
    value = row.get(key)
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def completed(row):
    return (row.get('status') not in NONRUN and numeric(row, 'solve_call_seconds')
            and numeric(row, 'true_relative_residual'))


def successful(row):
    return bool(row.get('residual_success', row.get('converged', row.get('status') == 'converged')))


def read_rows(folder):
    path = folder/'results.jsonl'
    if not path.exists():
        raise FileNotFoundError('Measured results.jsonl is required; no placeholder data are generated.')
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:
        raise ValueError('No recorded runs are available.')
    seen = set()
    for row in rows:
        required = ('N', 'n', 'order', 'method', 'seed', 'status')
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError('A result row is missing fields: '+', '.join(missing))
        if row['method'] not in METHODS or int(row['N']) != int(row['n'])**int(row['order']):
            raise ValueError('Invalid method or tensor dimension in result row.')
        key = (row['N'], row['method'], row['seed'])
        if key in seen:
            raise ValueError('Repeated result key: '+str(key))
        seen.add(key)
        if completed(row):
            for metric in ('solve_call_seconds', 'peak_basis_bytes', 'relative_solution_error',
                           'true_relative_residual'):
                if not numeric(row, metric) or row[metric] < 0:
                    raise ValueError('Invalid measured '+metric+' in '+str(key))
            if row.get('performance_timing_eligible') is False:
                raise ValueError('Diagnostic timings cannot be plotted as formal performance results.')
    rows.sort(key=lambda r: (r['N'], METHODS.index(r['method']), r['seed']))
    return rows


def summaries(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row['N'], row['method']), []).append(row)
    answer = []
    for (size, method), group in sorted(grouped.items()):
        valid = [r for r in group if completed(r)]
        out = {'N': size, 'order': group[0]['order'], 'method': method,
               'recorded_cases': len(group), 'completed_cases': len(valid),
               'successful_cases': sum(successful(r) for r in valid),
               'seeds': ','.join(str(r['seed']) for r in group),
               'statuses': ','.join(sorted({r['status'] for r in group}))}
        for metric in METRICS:
            values = [r[metric] for r in valid if numeric(r, metric)]
            for statistic, function in (('median', statistics.median), ('min', min), ('max', max)):
                out[metric+'_'+statistic] = function(values) if values else None
        answer.append(out)
    return answer


def csv_file(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list))
                             else value for key, value in row.items()})


def fmt(value, kind='scientific'):
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return '—'
    if kind == 'integer':
        return str(int(value))
    if kind == 'fixed':
        return f'{value:.3f}'
    return f'{value:.3e}'


def export_tables(folder, rows, aggregates):
    csv_file(folder/'storage_scaling_all_runs.csv', rows)
    csv_file(folder/'storage_scaling_summary.csv', aggregates)
    csv_file(folder/'storage_scaling_tt_seed_summary.csv',
             [r for r in aggregates if r['method'] == 'tt_sdgmres'])
    lines = ['# 实验二：存储优势与规模扩展', '',
             '耗时为完整求解调用的同步墙钟时间。未达到目标残差时，它是预算终止耗时，而非达到精度的耗时。',
             '基存储只统计 Krylov 基；GPU 峰值是 PyTorch 已分配张量的峰值，包含输入与工作空间。MiB = 2²⁰ 字节。', '',
             '| N | d | 方法 | 种子 | 状态 | Arnoldi 步数 | 真实相对变换残差 | 相对解误差 | 耗时/s | 基存储/MiB | GPU 峰值/MiB |',
             '|---:|---:|:---|---:|:---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append('| '+ ' | '.join([f"{row['N']:,}", str(row['order']), LABELS[row['method']],
            str(row['seed']), row['status'], fmt(row.get('iterations'), 'integer'),
            fmt(row.get('true_relative_residual')), fmt(row.get('relative_solution_error')),
            fmt(row.get('solve_call_seconds'), 'fixed'),
            fmt(row['peak_basis_bytes']/MIB if numeric(row, 'peak_basis_bytes') else None, 'fixed'),
            fmt(row['peak_gpu_allocated_bytes']/MIB if numeric(row, 'peak_gpu_allocated_bytes') else None, 'fixed')])+' |')
    lines += ['', '## TT-sDGMRES 的种子差异', '',
              '数值为中位数 [最小值，最大值]。区间表示草图种子间差异，不是重复计时的置信区间。所有记录保留。', '',
              '| N | 成功/完成/已记录 | 种子 | 耗时/s | 基存储/MiB | GPU 峰值/MiB | 相对解误差 |',
              '|---:|:---:|:---|:---|:---|:---|:---|']
    for row in aggregates:
        if row['method'] != 'tt_sdgmres':
            continue
        fields = []
        for metric in ('solve_call_seconds', 'peak_basis_bytes', 'peak_gpu_allocated_bytes', 'relative_solution_error'):
            scale = MIB if metric.endswith('bytes') else 1
            vals = [row[metric+'_'+s] for s in ('median', 'min', 'max')]
            vals = [v/scale if v is not None else None for v in vals]
            kind = 'scientific' if metric == 'relative_solution_error' else 'fixed'
            fields.append(f'{fmt(vals[0], kind)} [{fmt(vals[1], kind)}, {fmt(vals[2], kind)}]')
        lines.append('| '+ ' | '.join([f"{row['N']:,}",
            f"{row['successful_cases']}/{row['completed_cases']}/{row['recorded_cases']}", row['seeds'], *fields])+' |')
    lines += ['', '## 曲线说明', '',
              '主图使用全部已完成的正式计时记录，TT-sDGMRES 展示中位数和种子范围。叉号表示未达到目标真实残差。',
              '跳过或内存不足的配置保留在表中，图上不补点、不外推。',
              '若导出残差图，各点仅为求解器实际核查点；连接线只用于辨认顺序，不代表逐步残差补录。', '']
    (folder/'storage_scaling_results.md').write_text('\n'.join(lines), encoding='utf-8')


def auditor_directory():
    configured = os.environ.get('NATURE_FIGURE_SCRIPTS')
    candidates = ([Path(configured)] if configured else []) + [
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parents[1]]
    return next((p for p in candidates if (p/'audit_panel_alignment.py').exists()), None)


def measured_layout(fig, stem):
    """Always retain native Matplotlib geometry, even in a portable runtime."""
    fig.canvas.draw()
    width, height = fig.get_size_inches()*72
    rectangles = []
    for i, ax in enumerate(fig.axes):
        bbox = ax.get_position()
        rectangles.append({'panel': chr(97+i), 'left_pt': bbox.x0*width,
                           'bottom_pt': bbox.y0*height, 'width_pt': bbox.width*width,
                           'height_pt': bbox.height*height})
    write_json(str(stem)+'.axes_geometry.json', {'figure_width_pt': width,
        'figure_height_pt': height, 'axes': rectangles,
        'purpose': 'Measured plot rectangles, not a substitute for the alignment audit.'})
    directory = auditor_directory()
    if directory is None:
        write_json(str(stem)+'.alignment.json', {'status': 'pending',
            'reason': 'Optional alignment auditor is unavailable in this runtime.'})
        return {'alignment': 'pending'}
    spec = importlib.util.spec_from_file_location('storage_scaling_alignment', directory/'audit_panel_alignment.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.require_matplotlib_panel_alignment(fig, json_out=str(stem)+'.alignment.json',
        overlay_svg=str(stem)+'.alignment.svg', tolerance_pt=1.5, gutter_tolerance_pt=1.5,
        require_panel_labels=True, strict=True)
    return {'alignment': 'passed'}


def export_figure(fig, stem, audit=False):
    info = measured_layout(fig, stem)
    # Vector output keeps fonts editable; the PNG is a 600 dpi notebook preview.
    for extension in ('pdf', 'svg'):
        fig.savefig(str(stem)+'.'+extension)
    fig.savefig(str(stem)+'.png', dpi=600)
    info['rendered_visual_review'] = 'pending'
    directory = auditor_directory()
    if audit and directory:
        jobs = (
            ('source', 'validate_figure.py', [str(Path(__file__).resolve()), '--json']),
            ('text', 'audit_pdf_text.py', [str(stem)+'.pdf', '--min-pt', '5', '--json']),
            ('collision', 'audit_figure_collisions.py', [str(stem)+'.pdf', '--json-out',
                str(stem)+'.collision-audit.json', '--overlay-pdf', str(stem)+'.collision-audit.pdf']))
        for key, name, args in jobs:
            script = directory/name
            if not script.exists():
                info[key] = 'pending: auditor unavailable'
                continue
            result = subprocess.run([sys.executable, str(script), *args], text=True,
                                    encoding='utf-8', errors='replace', capture_output=True)
            (Path(str(stem)+'.'+key+'-audit.log')).write_text(result.stdout+'\n'+result.stderr, encoding='utf-8')
            info[key] = {'exit_code': result.returncode}
            if result.returncode == 1:
                if key == 'source':
                    # This validator's font gate only accepts sans-serif faces.
                    # The requested mathematics-journal style uses serif text.
                    parsed = json.loads(result.stdout)
                    failures = [f for f in parsed.get('findings', []) if f.get('level') == 'FAIL']
                    if failures and all(f.get('check_id') == 'FONT-FAMILY' for f in failures):
                        info[key]['documented_exception'] = (
                            'User-requested SIAM-style serif typography; all other source checks passed. '
                            'The final PDF still requires glyph-size and collision audits.')
                        continue
                write_json(str(stem)+'.qa.json', info)
                raise RuntimeError(f'{key} figure audit failed; inspect {stem.name}.{key}-audit.log')
    else:
        info['text'] = info['collision'] = 'pending: run with --audit where auditors are installed'
    write_json(str(stem)+'.qa.json', info)


def plotting_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif',
        'font.serif': ['Times New Roman', 'STIX Two Text', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 9.5, 'axes.labelsize': 10,
        'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 9,
        'axes.linewidth': 0.75, 'lines.linewidth': 1.25, 'xtick.direction': 'in',
        'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'axes.grid': False, 'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
    return plt


def label_panel(ax, letter):
    ax.annotate(letter, xy=(0, 1), xycoords='axes fraction', xytext=(-33, 9),
                textcoords='offset points', ha='left', va='bottom', fontweight='bold', fontsize=10)


def scaling_figure(folder, rows, aggregates, plt, audit):
    from matplotlib.lines import Line2D
    import numpy as np
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.15, top=0.865, wspace=0.34, hspace=0.42)
    sizes = sorted({r['N'] for r in rows})
    specifications = (
        ('solve_call_seconds', 'Elapsed solve time (s)', 1),
        ('peak_basis_bytes', 'Peak basis storage (MiB)', MIB),
        ('peak_gpu_allocated_bytes', 'Peak GPU allocation (MiB)', MIB),
        ('relative_solution_error', 'Relative solution error', 1))
    for p, (ax, (metric, ylabel, divisor)) in enumerate(zip(axes.flat, specifications)):
        label_panel(ax, chr(97+p))
        any_values = False
        for method in METHODS:
            group = [r for r in aggregates if r['method'] == method]
            marker, linestyle = STYLES[method]
            centers = {r['N']: r for r in group}
            y = [centers[N][metric+'_median']/divisor
                 if N in centers and centers[N][metric+'_median'] is not None else float('nan')
                 for N in sizes]
            finite = [v for v in y if math.isfinite(v)]
            if not finite:
                continue
            if min(finite) <= 0:
                raise ValueError('Log panel requires positive observed '+metric+'; no floor is silently substituted.')
            any_values = True
            ax.plot(sizes, y, color='black', ls=linestyle, marker=marker, markersize=4.3,
                    markerfacecolor='white', markeredgewidth=0.9, label=LABELS[method])
            if method == 'tt_sdgmres':
                for N in sizes:
                    r = centers.get(N)
                    if r is None or r[metric+'_median'] is None:
                        continue
                    mid, low, high = [r[metric+'_'+suffix]/divisor for suffix in ('median', 'min', 'max')]
                    ax.errorbar([N], [mid], yerr=[[max(0, mid-low)], [max(0, high-mid)]],
                                fmt='none', ecolor='black', elinewidth=0.8, capsize=2.5, capthick=0.8)
            unsuccessful = [r for r in rows if r['method'] == method and completed(r)
                            and not successful(r) and numeric(r, metric)]
            if unsuccessful:
                ax.scatter([r['N'] for r in unsuccessful], [r[metric]/divisor for r in unsuccessful],
                           marker='x', color='black', s=25, linewidths=0.9, zorder=5)
        ax.set_xscale('log')
        if any_values:
            ax.set_yscale('log')
        else:
            ax.text(0.5, 0.5, 'No measurement recorded', transform=ax.transAxes, ha='center', fontsize=9)
        ax.set_xlabel('Problem dimension $N$')
        ax.set_ylabel(ylabel)
        ax.set_xlim(min(sizes)/1.5, max(sizes)*1.5)
        # All prescribed sizes remain visible even if a configuration was skipped.
        ax.set_xticks(sizes)
        dims = {r['N']: (r['n'], r['order']) for r in rows}
        ax.set_xticklabels([f'${dims[N][0]}^{{{dims[N][1]}}}$' for N in sizes])
        ax.minorticks_off()
        ax.tick_params(width=0.75, length=3.2, pad=4)
        ax.margins(y=0.12)
    handles = [Line2D([], [], color='black', ls=STYLES[m][1], marker=STYLES[m][0],
                      markerfacecolor='white', markersize=4.5, label=LABELS[m]) for m in METHODS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.52, 0.98), ncol=3,
               frameon=False, handlelength=3, columnspacing=2)
    fig.text(0.5, 0.065, 'TT-sDGMRES: median and min–max over sketch seeds; ×: target residual not reached.',
             ha='center', fontsize=8)
    skipped = sum(not completed(r) for r in rows)
    fig.text(0.5, 0.035, f'{skipped} unexecuted/failed records are retained in the result table; no values are extrapolated.',
             ha='center', fontsize=8)
    stem = folder/'storage_scaling_overview'
    export_figure(fig, stem, audit)
    plt.close(fig)
    return stem


def read_histories(folder):
    histories = {}
    for path in sorted((folder/'histories').glob('*.json')):
        value = json.loads(path.read_text(encoding='utf-8'))
        case = value.get('case', {})
        if all(key in case for key in ('N', 'method', 'seed')):
            histories[(case['N'], case['method'], case['seed'])] = value
    return histories


def convergence_figure(folder, rows, plt, audit):
    from matplotlib.lines import Line2D
    histories = read_histories(folder)
    orders = [d for d in (3, 4, 5, 6) if any(r['order'] == d for r in rows)]
    if not histories or len(orders) < 4:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.15, top=0.86, wspace=0.34, hspace=0.45)
    for p, (ax, order) in enumerate(zip(axes.flat, orders)):
        label_panel(ax, chr(97+p))
        N = next(r['N'] for r in rows if r['order'] == order)
        tol = None
        for method in METHODS:
            value = histories.get((N, method, 0))
            if value is None:
                continue
            history = value.get('history', [])
            if not history:
                continue
            xs = [point['total_arnoldi_steps'] for point in history]
            ys = [point['true_relative_residual'] for point in history]
            if any(x2 < x1 for x1, x2 in zip(xs, xs[1:])) or any(not math.isfinite(v) or v <= 0 for v in ys):
                raise ValueError('Invalid residual-check history; refusing to alter points.')
            marker, linestyle = STYLES[method]
            ax.plot(xs, ys, color='black', ls=linestyle, marker=marker, markerfacecolor='white',
                    markersize=3.6, linewidth=1.1)
            tol = value.get('config', {}).get('tol', tol)
        if tol:
            ax.axhline(tol, color='0.5', ls=':', lw=0.8)
        ax.set_yscale('log')
        ax.set_xlabel('Cumulative Arnoldi steps')
        ax.set_ylabel('Relative transformed residual')
        ax.set_title(f'$d={order}$, $N={N:,}$', fontsize=10, pad=8)
        ax.tick_params(width=0.75, length=3.2)
        ax.minorticks_off()
    handles = [Line2D([], [], color='black', ls=STYLES[m][1], marker=STYLES[m][0],
                      markerfacecolor='white', markersize=4, label=LABELS[m]) for m in METHODS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.52, 0.98), ncol=3,
               frameon=False, handlelength=3, columnspacing=2)
    fig.text(0.5, 0.055, 'Actual residual-check points only; connecting lines guide the eye. TT-sDGMRES: seed 0.',
             ha='center', fontsize=8)
    stem = folder/'storage_scaling_residual_checks'
    export_figure(fig, stem, audit)
    plt.close(fig)
    return stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--display', action='store_true', help='Display generated figures and summary in a notebook.')
    parser.add_argument('--audit', action='store_true', help='Run available local source and rendered-PDF auditors.')
    args = parser.parse_args()
    folder = args.results.resolve()
    rows = read_rows(folder)
    aggregates = summaries(rows)
    export_tables(folder, rows, aggregates)
    if not any(completed(r) for r in rows):
        raise RuntimeError('Tables exported, but no completed measurement is available for a scientific plot.')
    plt = plotting_setup()
    plots = [scaling_figure(folder, rows, aggregates, plt, args.audit)]
    residual_plot = convergence_figure(folder, rows, plt, args.audit)
    if residual_plot is not None:
        plots.append(residual_plot)
    report = {'input_sha256': hashlib.sha256((folder/'results.jsonl').read_bytes()).hexdigest(),
        'input_rows': len(rows), 'completed_rows': sum(completed(r) for r in rows),
        'residual_successes': sum(completed(r) and successful(r) for r in rows),
        'unexecuted_or_failed_rows': sum(not completed(r) for r in rows),
        'figures': [p.name for p in plots], 'backend': 'python/matplotlib',
        'style': 'black-and-white serif, distinct line styles and markers',
        'statistic': 'median and full min-max range over recorded TT-sDGMRES sketch seeds',
        'timing_interpretation': 'complete synchronized solve-call time; failed convergence remains budget-termination time',
        'visual_review': 'pending',
        'storage_interpretation': 'basis bytes and PyTorch allocated GPU peak are distinct measurements'}
    write_json(folder/'storage_scaling_plot_manifest.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    for row in aggregates:
        print(json.dumps({key: row[key] for key in ('N', 'method', 'completed_cases', 'successful_cases',
            'solve_call_seconds_median', 'peak_basis_bytes_median', 'peak_gpu_allocated_bytes_median',
            'true_relative_residual_median', 'relative_solution_error_median')}, ensure_ascii=False))
    if args.display:
        from IPython.display import Image, Markdown, display
        for stem in plots:
            display(Image(filename=str(stem)+'.png', width=1000))
        display(Markdown((folder/'storage_scaling_results.md').read_text(encoding='utf-8')))


if __name__ == '__main__':
    main()
