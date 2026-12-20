"""Measured ablation and residual-gap figures, in monochrome mathematical style.

Figure contract: experiment 3 separates elapsed time from instrumented work;
experiment 5 compares the measured residual gap with explicitly named bounds.
This script never generates observations or substitutes a missing measurement.
Python/Matplotlib is the rendering backend.  PDF/SVG keep editable text and
PNG previews use 600 dpi.  Tables retain failed and incomplete records.

Usage: python plot_results.py --results results_L4 [--audit]
       python plot_results.py --results results_L4 --gap-bound local_bound_norm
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
import re
import statistics
import subprocess
import sys

METHODS = ('tt_dgmres', 'tt_sdgmres_full', 'tt_sdgmres')
LABELS = {'tt_dgmres': 'TT-DGMRES',
          'tt_sdgmres_full': 'TT-sDGMRES (full)',
          'tt_sdgmres': 'TT-sDGMRES (window 2)'}
SHORT = {'tt_dgmres': 'Full / no sketch',
         'tt_sdgmres_full': 'Full / sketch',
         'tt_sdgmres': 'Window 2 / sketch'}
MARKERS = {'tt_dgmres': 'o', 'tt_sdgmres_full': 's', 'tt_sdgmres': '^'}
LINESTYLES = {'tt_dgmres': '-', 'tt_sdgmres_full': '--', 'tt_sdgmres': '-.'}
PROFILE_KEYS = ('matvec', 'round_after_matvec', 'projection_dot_update',
                'round_after_projection', 'sketch_setup_apply', 'small_problem',
                'reconstruction', 'certification', 'other')
PROFILE_LABELS = ('Matvec', 'Round after matvec', 'Projection',
                  'Round after projection', 'Sketch', 'Small problem',
                  'Reconstruction', 'Residual check', 'Other')
PROFILE_HATCHES = ('', '//', '..', '\\\\', 'xx', '--', '++', 'oo', '**')
PROFILE_GREYS = ('0.15', '0.35', '0.55', '0.75', '0.90', '1.0', '0.65', '0.95', '0.45')
BOUND_LABELS = {'bound_norm': 'Column-error bound',
                'local_bound_norm': 'Local-defect bound',
                'dolgov_bound_norm': 'Smallest-singular-value bound',
                'row_pinv_bound_norm': 'Pseudoinverse-row bound'}
RUN_NOTE = ''


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def scalar(row, key, default=None):
    value = row.get(key, row.get('metrics', {}).get(key, default))
    return value if finite(value) else default


def success(row):
    return bool(row.get('converged', row.get('residual_success', row.get('status') == 'converged')))


def eps(row):
    return row.get('config', {}).get('eps_basis', row.get('eps_basis'))


def safe_name(value):
    return re.sub(r'[^A-Za-z0-9_-]+', '_', str(value)).strip('_') or 'case'


def epsilon_label(value):
    exponent = math.floor(math.log10(value))
    mantissa = value/10**exponent
    if math.isclose(mantissa, 1.0, rel_tol=1e-10):
        return rf'$\varepsilon=10^{{{exponent}}}$'
    return rf'$\varepsilon={mantissa:.2g}\times10^{{{exponent}}}$'


def method_order(value):
    return METHODS.index(value) if value in METHODS else len(METHODS)


def case_order(rows):
    return list(dict.fromkeys(str(row.get('case_id', 'case')) for row in rows))


def case_title(row):
    text = str(row.get('case_label', row.get('case_id', 'Case'))).replace('_', ' ')
    if 'N' in row and 'index' in row:
        text += f"  ($N={int(row['N']):,}$, $a={int(row['index'])}$)"
    return text


def load_rows(folder):
    paths = sorted((folder/'records').glob('*.json'))
    if paths:
        rows = []
        for path in paths:
            value = json.loads(path.read_text(encoding='utf-8'))
            if isinstance(value, dict):
                value = dict(value)
                value['_source_record'] = path.name
                rows.append(value)
    elif (folder/'results.jsonl').exists():
        rows = [json.loads(line) for line in (folder/'results.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()]
    else:
        rows = []
    seen = set()
    for row in rows:
        missing = [key for key in ('experiment', 'phase', 'case_id', 'method', 'status') if key not in row]
        if missing:
            raise ValueError('Recorded row is missing '+', '.join(missing))
        if row['method'] not in METHODS:
            raise ValueError('Unknown method '+str(row['method']))
        key = (row['experiment'], row['phase'], row['case_id'], row['method'],
               row.get('seed', 0), row.get('repeat', 0), eps(row))
        if key in seen:
            raise ValueError('Duplicate measured configuration: '+str(key))
        seen.add(key)
        if row['phase'] == 'timing' and row.get('metrics', {}).get('profile_enabled'):
            raise ValueError('Instrumented profiling cannot be marked as uninstrumented timing.')
        for key in ('solve_call_seconds', 'true_relative_residual', 'relative_solution_error'):
            value = scalar(row, key)
            if value is not None and value < 0:
                raise ValueError('Negative measurement '+key)
    rows.sort(key=lambda row: (str(row['experiment']), str(row['case_id']),
                              method_order(row['method']), str(row['phase']),
                              row.get('seed', 0), row.get('repeat', 0), eps(row) or 0))
    return rows


def gap_history(row, folder):
    values = row.get('gap_history', row.get('diagnostic_history'))
    if values is None:
        values = row.get('metrics', {}).get('gap_history')
    if values is None and row.get('gap_history_file'):
        path = (folder/row['gap_history_file']).resolve()
        if folder.resolve() not in path.parents:
            raise ValueError('Gap-history path leaves the results directory.')
        values = json.loads(path.read_text(encoding='utf-8'))
    if values is None:
        values = [item for item in row.get('history', []) if 'gap_norm' in item]
    if not isinstance(values, list):
        raise TypeError('gap_history must be a JSON list.')
    return values


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def fmt(value, integer=False):
    if not finite(value):
        return '—'
    return str(int(value)) if integer else f'{value:.4g}'


def flatten(row):
    result = {k: v for k, v in row.items() if k not in ('metrics', 'history', 'gap_history', 'diagnostic_history')}
    for key, value in row.get('metrics', {}).items():
        if key not in result:
            result[key] = value
    return result


def export_tables(folder, rows, bound_key):
    write_csv(folder/'all_runs.csv', [flatten(row) for row in rows])
    timings, profiles, gaps = [], [], []
    for row in rows:
        if row['phase'] == 'timing':
            timings.append(flatten(row))
        if row['phase'] == 'profile' or (row['phase'] == 'smoke' and row.get('metrics', {}).get('profile_enabled')):
            profile = row.get('metrics', {}).get('profile_seconds', row.get('profile_seconds', {}))
            profiles.append(dict(flatten(row), **{'seconds_'+k: v for k, v in profile.items()}))
        if row['experiment'] == 'gap':
            for point in gap_history(row, folder):
                entry = dict(case_id=row['case_id'], method=row['method'], seed=row.get('seed', 0),
                             repeat=row.get('repeat', 0), eps_basis=eps(row), status=row['status'])
                entry.update(point)
                gaps.append(entry)
    write_csv(folder/'ablation_timing.csv', timings)
    write_csv(folder/'ablation_profile.csv', profiles)
    write_csv(folder/'gap_history.csv', gaps)
    summaries = []
    for case in case_order(timings):
        for method in METHODS:
            group = [r for r in timings if r['case_id'] == case and r['method'] == method]
            if not group:
                continue
            fixed_seed = [r for r in group if r.get('seed', 0) == 0 and scalar(r, 'solve_call_seconds') is not None]
            values = [scalar(r, 'solve_call_seconds') for r in fixed_seed]
            summaries.append({'case_id': case, 'method': method, 'seed0_repeats': len(values),
                              'seed0_successes': sum(success(r) for r in fixed_seed),
                              'seed0_seconds_median': statistics.median(values) if values else None,
                              'seed0_seconds_min': min(values) if values else None,
                              'seed0_seconds_max': max(values) if values else None,
                              'other_seeds': [r.get('seed') for r in group if r.get('seed', 0) != 0],
                              'recorded': len(group), 'successful': sum(success(r) for r in group)})
    write_csv(folder/'ablation_summary.csv', summaries)
    lines = ['# 实验三与实验五：测量结果', '',
             f'已读取 {len(rows)} 条记录，其中普通计时 {len(timings)} 条、分项计时 {len(profiles)} 条；残差间隙检查点 {len(gaps)} 个。',
             '表格保留失败、预算终止及尚未达到目标精度的记录。缺少数据时不补点，也不把缺测量当作零。', '',
             '## 实验三：加速机制', '',
             '主时间区间为种子 0 的计时重复中位数及最小—最大范围。种子 1、2 的单次结果另行显示；它们不混入计时重复区间。',
             '分项计时在单独运行中同步 GPU，因此只用于耗时组成分析，不代替普通求解时间。未收敛记录的时间是终止耗时。', '',
             '| 算例 | 方法 | 种子 | 重复 | 阶段 | 状态 | 时间/s | 投影次数 | TT-round 次数 | 真实相对变换残差 |',
             '|:---|:---|---:|---:|:---|:---|---:|---:|---:|---:|']
    for row in rows:
        if row['experiment'] != 'ablation':
            continue
        lines.append('| '+' | '.join([str(row['case_id']), LABELS[row['method']], str(row.get('seed', 0)),
                     str(row.get('repeat', 0)), row['phase'], row['status'], fmt(scalar(row, 'solve_call_seconds')),
                     fmt(scalar(row, 'projection_count'), True), fmt(scalar(row, 'round_calls'), True),
                     fmt(scalar(row, 'true_relative_residual'))])+' |')
    lines += ['', '## 实验五：截断与残差间隙', '',
              f'轨迹图的实线为实际残差间隙，虚线为 `{bound_key}`（{BOUND_LABELS[bound_key]}）。两者均除以原始变换右端项范数。',
              '间隙指两个残差向量之差的范数，不是两个残差范数相减。其余上界及恒等式核验量全部保存在 gap_history.csv。',
              '本实验包含额外诊断运算，诊断耗时不用于速度比较。零值不能显示在对数轴上；原值保留于表格。', '',
              '当 gap_above_numeric_floor=false 时，不展示上界/间隙比，避免将浮点底噪附近的比值解释为界的紧致性。', '',
              '| 算例 | 方法 | 截断容差 | 状态 | 真实相对变换残差 | 相对解误差 | 最大 TT 秩 | 最后间隙 | 最后上界 | 上界/间隙 |',
              '|:---|:---|---:|:---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        if row['experiment'] != 'gap':
            continue
        hist = gap_history(row, folder)
        final = hist[-1] if hist else {}
        gap, bound = final.get('gap_norm'), final.get(bound_key)
        effectivity = (bound/gap if finite(gap) and gap > 0 and finite(bound)
                      and final.get('gap_above_numeric_floor') is not False else None)
        lines.append('| '+' | '.join([str(row['case_id']), LABELS[row['method']], fmt(eps(row)), row['status'],
            fmt(scalar(row, 'true_relative_residual', final.get('true_relative_residual'))),
            fmt(scalar(row, 'relative_solution_error')), fmt(scalar(row, 'max_tt_rank'), True),
            fmt(gap), fmt(bound), fmt(effectivity)])+' |')
    if not rows:
        lines += ['', '**尚无测量记录，未生成数据图。**']
    (folder/'results.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {'records': len(rows), 'timing_records': len(timings), 'profile_records': len(profiles),
            'gap_points': len(gaps), 'gap_records': sum(r['experiment'] == 'gap' for r in rows)}


def setup_plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIX Two Text', 'DejaVu Serif'],
                         'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9.5,
                         'axes.titlesize': 9.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                         'legend.fontsize': 8.5, 'legend.frameon': False, 'axes.linewidth': 0.75,
                         'lines.linewidth': 1.2, 'xtick.direction': 'in', 'ytick.direction': 'in',
                         'xtick.top': True, 'ytick.right': True, 'axes.grid': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
                         'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
    return plt


def label_panel(ax, letter):
    ax.annotate(letter, xy=(0, 1), xycoords='axes fraction', xytext=(-31, 8),
                textcoords='offset points', ha='left', va='bottom', fontweight='bold', fontsize=10)


def empty_panel(ax, text='No measurement recorded'):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha='center', va='center', fontsize=9)


def auditor_directory():
    candidates = [Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]]
    if os.environ.get('NATURE_FIGURE_SCRIPTS'):
        candidates.insert(0, Path(os.environ['NATURE_FIGURE_SCRIPTS']))
    return next((p for p in candidates if (p/'audit_panel_alignment.py').exists()), None)


def export_figure(fig, stem, audit):
    if RUN_NOTE:
        fig.text(0.01, 0.006, RUN_NOTE, ha='left', va='bottom', fontsize=7)
    fig.canvas.draw()
    width, height = fig.get_size_inches()*72
    geometry = [{'panel': chr(97+i), 'left_pt': ax.get_position().x0*width,
                 'bottom_pt': ax.get_position().y0*height, 'width_pt': ax.get_position().width*width,
                 'height_pt': ax.get_position().height*height} for i, ax in enumerate(fig.axes)]
    dump_json(str(stem)+'.axes_geometry.json', {'width_pt': width, 'height_pt': height, 'axes': geometry})
    directory = auditor_directory()
    qa = {'rendered_visual_review': 'pending', 'source_data': 'all_runs.csv and gap_history.csv',
          'typography': 'User-requested monochrome SIAM-style serif; no official journal compliance claim.'}
    if directory:
        spec = importlib.util.spec_from_file_location('ablation_alignment', directory/'audit_panel_alignment.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.require_matplotlib_panel_alignment(fig, json_out=str(stem)+'.alignment.json',
                                                  tolerance_pt=1.5, gutter_tolerance_pt=1.5,
                                                  require_panel_labels=True, strict=True)
        qa['alignment'] = 'passed'
    else:
        qa['alignment'] = 'pending: auditor unavailable'
        dump_json(str(stem)+'.alignment.json', {'status': 'pending', 'reason': 'Auditor unavailable.'})
    fig.savefig(str(stem)+'.pdf')
    fig.savefig(str(stem)+'.svg')
    fig.savefig(str(stem)+'.png', dpi=600)
    if audit and directory:
        for key, script, arguments in (
            ('source', 'validate_figure.py', [str(Path(__file__).resolve()), '--json']),
            ('text', 'audit_pdf_text.py', [str(stem)+'.pdf', '--min-pt', '5', '--json']),
            ('collision', 'audit_figure_collisions.py', [str(stem)+'.pdf', '--json-out',
                                                       str(stem)+'.collision-audit.json'])):
            result = subprocess.run([sys.executable, str(directory/script), *arguments],
                                    capture_output=True, text=True, encoding='utf-8', errors='replace')
            Path(str(stem)+'.'+key+'-audit.log').write_text(result.stdout+'\n'+result.stderr, encoding='utf-8')
            qa[key] = {'exit_code': result.returncode}
            if result.returncode == 1:
                if key == 'source':
                    parsed = json.loads(result.stdout)
                    failures = [r for r in parsed.get('findings', []) if r.get('level') == 'FAIL']
                    if failures and all(r.get('check_id') == 'FONT-FAMILY' for r in failures):
                        qa[key]['exception'] = 'SIAM serif typography is explicitly requested.'
                        continue
                dump_json(str(stem)+'.qa.json', qa)
                raise RuntimeError(f'{key} audit failed for {stem.name}')
    else:
        qa['source'] = qa['text'] = qa['collision'] = 'pending: run with --audit and local auditors'
    dump_json(str(stem)+'.qa.json', qa)


def ablation_figures(folder, rows, plt, audit, notes):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import numpy as np
    ablation = [r for r in rows if r['experiment'] == 'ablation' and r['phase'] != 'smoke']
    cases = case_order(ablation)
    outputs = []
    if not cases:
        return outputs
    for offset in range(0, len(cases), 3):
        selected = cases[offset:offset+3]
        fig, axes = plt.subplots(len(selected), 1, figsize=(7.2, 1.9*len(selected)+1.0), squeeze=False)
        fig.subplots_adjust(left=0.22, right=0.97, bottom=0.12, top=0.91, hspace=0.60)
        for i, (ax, case) in enumerate(zip(axes.flat, selected)):
            label_panel(ax, chr(97+i))
            group = [r for r in ablation if r['case_id'] == case and r['phase'] == 'timing']
            ax.set_title(case_title(next(r for r in ablation if r['case_id'] == case)), loc='left', pad=8)
            positive = []
            for j, method in enumerate(METHODS):
                observed = [r for r in group if r['method'] == method and scalar(r, 'solve_call_seconds') is not None]
                central = [r for r in observed if r.get('seed', 0) == 0]
                vals = [scalar(r, 'solve_call_seconds') for r in central]
                if vals:
                    median = statistics.median(vals)
                    if min(vals) <= 0:
                        raise ValueError('Elapsed times must be strictly positive for a log axis.')
                    positive.extend(vals)
                    ax.errorbar(median, j, xerr=[[median-min(vals)], [max(vals)-median]],
                                fmt=MARKERS[method], color='black', markerfacecolor='white',
                                markersize=6, capsize=3, elinewidth=1, markeredgewidth=1, zorder=4)
                    for n, row in enumerate(central):
                        ax.plot(scalar(row, 'solve_call_seconds'), j+0.045*(n-(len(central)-1)/2),
                                marker='.', color='0.5', ms=3, ls='none', zorder=2)
                for row in observed:
                    if row.get('seed', 0) != 0:
                        value = scalar(row, 'solve_call_seconds')
                        if value > 0:
                            positive.append(value)
                            ax.plot(value, j+0.13, marker='x', color='0.35', ms=4, ls='none')
                    if not success(row):
                        ax.plot(scalar(row, 'solve_call_seconds'), j-0.13, marker='x', color='black', ms=7, ls='none')
            ax.set_yticks(range(len(METHODS)), [SHORT[m] for m in METHODS])
            ax.invert_yaxis()
            ax.set_ylim(len(METHODS)-0.6, -0.6)
            ax.set_xlabel('Elapsed solve time (s)')
            if positive:
                ax.set_xscale('log')
                ax.set_xlim(min(positive)*0.65, max(positive)*1.55)
            else:
                empty_panel(ax)
            ax.tick_params(axis='y', length=0, pad=7)
        fig.legend(handles=[Line2D([], [], marker='o', color='black', markerfacecolor='white', ls='none',
                                   label='Seed 0: median and full timing range'),
                            Line2D([], [], marker='x', color='0.35', ls='none', label='Additional seeds'),
                            Line2D([], [], marker='x', color='black', ls='none', label='Tolerance not reached')],
                   loc='upper center', bbox_to_anchor=(0.59, 0.995), ncol=1, handlelength=1.2)
        stem = folder/('ablation_time'+('' if len(cases) <= 3 else f'_{offset//3+1}'))
        export_figure(fig, stem, audit)
        plt.close(fig)
        outputs.append(stem.name)

        fig, axes = plt.subplots(len(selected), 1, figsize=(7.2, 1.8*len(selected)+1.9), squeeze=False)
        fig.subplots_adjust(left=0.22, right=0.97, bottom=0.22, top=0.94, hspace=0.65)
        for i, (ax, case) in enumerate(zip(axes.flat, selected)):
            label_panel(ax, chr(97+i))
            ax.set_title(case_title(next(r for r in ablation if r['case_id'] == case)), loc='left', pad=8)
            measured = False
            for j, method in enumerate(METHODS):
                group = [r for r in ablation if r['case_id'] == case and r['phase'] == 'profile' and r['method'] == method]
                fractions = []
                for row in group:
                    parts = row.get('metrics', {}).get('profile_seconds', row.get('profile_seconds', {}))
                    unknown = set(parts)-set(PROFILE_KEYS)
                    if unknown:
                        raise ValueError('Unmapped profile components: '+str(sorted(unknown)))
                    values = [parts.get(k) for k in PROFILE_KEYS]
                    if all(finite(v) and v >= 0 for v in values) and sum(values) > 0:
                        fractions.append(np.asarray(values)/sum(values)*100)
                    else:
                        notes.append({'omitted_from_profile_panel': row.get('_source_record'),
                                      'reason': 'Incomplete or invalid component measurements; row retained in CSV.'})
                if not fractions:
                    continue
                measured = True
                values = np.mean(fractions, axis=0)
                left = 0.0
                for k, value in enumerate(values):
                    ax.barh(j, value, left=left, height=0.58, color=PROFILE_GREYS[k],
                            edgecolor='black', linewidth=0.35, hatch=PROFILE_HATCHES[k])
                    left += value
            ax.set_xlim(0, 100)
            ax.set_ylim(len(METHODS)-0.6, -0.6)
            ax.set_yticks(range(len(METHODS)), [SHORT[m] for m in METHODS])
            ax.set_xlabel('Share of instrumented solve time (%)')
            ax.tick_params(axis='y', length=0, pad=7)
            if not measured:
                empty_panel(ax, 'No profiling measurement recorded')
        fig.legend(handles=[Patch(facecolor=g, edgecolor='black', linewidth=0.4, hatch=h, label=label)
                            for g, h, label in zip(PROFILE_GREYS, PROFILE_HATCHES, PROFILE_LABELS)],
                   loc='lower center', bbox_to_anchor=(0.56, 0.025), ncol=3,
                   columnspacing=1.2, handlelength=2.0, fontsize=8)
        stem = folder/('ablation_profile'+('' if len(cases) <= 3 else f'_{offset//3+1}'))
        export_figure(fig, stem, audit)
        plt.close(fig)
        outputs.append(stem.name)
    return outputs


def gap_figures(folder, rows, plt, audit, notes, bound_key):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, LogLocator, NullFormatter
    import numpy as np
    selected = [r for r in rows if r['experiment'] == 'gap' and r['phase'] in ('diagnostic', 'smoke')]
    cases = case_order(selected)
    if not cases:
        return []
    methods = [m for m in METHODS if any(r['method'] == m for r in selected)]
    tolerances = sorted({eps(r) for r in selected if finite(eps(r))}, reverse=True)
    tolerance_styles = {value: (('o', 's', '^', 'D', 'v', 'p')[i % 6], str(0.15*i/max(len(tolerances)-1, 1)))
                        for i, value in enumerate(tolerances)}
    outputs = []
    for offset in range(0, len(cases), 3):
        panel_cases = cases[offset:offset+3]
        fig, axes = plt.subplots(len(panel_cases), len(methods), figsize=(7.2, 2.3*len(panel_cases)+1.0), squeeze=False)
        fig.subplots_adjust(left=0.10, right=0.98, bottom=0.09, top=0.88, hspace=0.48, wspace=0.35)
        for i, case in enumerate(panel_cases):
            for j, method in enumerate(methods):
                ax = axes[i, j]
                label_panel(ax, chr(97+i*len(methods)+j))
                group = [r for r in selected if r['case_id'] == case and r['method'] == method]
                source = next(r for r in selected if r['case_id'] == case)
                title = f"{str(case).replace('_', ' ')}; $a={source.get('index', '?')}$\n{LABELS[method]}"
                ax.set_title(title, pad=9)
                measured = False
                for row in group:
                    history = gap_history(row, folder)
                    marker, grey = tolerance_styles.get(eps(row), ('o', 'black'))
                    for metric, linestyle, fill in (('gap_norm', '-', 'white'), (bound_key, '--', grey)):
                        xx, yy, omitted = [], [], 0
                        for point in history:
                            numerator, denominator = point.get(metric), point.get('denominator')
                            x = point.get('total_steps', point.get('k'))
                            if finite(numerator) and numerator > 0 and finite(denominator) and denominator > 0 and finite(x):
                                xx.append(x)
                                yy.append(numerator/denominator)
                            else:
                                # NaN breaks the line at a genuinely absent or zero measurement.
                                xx.append(x if finite(x) else float('nan'))
                                yy.append(float('nan'))
                                omitted += 1
                        if any(math.isfinite(v) for v in yy):
                            measured = True
                            ax.plot(xx, yy, color=grey, ls=linestyle, marker=marker, ms=3.0,
                                    markevery=max(1, len(xx)//5), mfc=fill, mew=0.65, lw=1.0)
                        if omitted:
                            notes.append({'omitted_log_points': omitted, 'metric': metric,
                                          'source': row.get('_source_record'),
                                          'reason': 'Missing/nonpositive numerator or denominator; values preserved in CSV.'})
                if measured:
                    ax.set_yscale('log')
                else:
                    empty_panel(ax)
                ax.set_xlabel('Arnoldi step')
                ax.set_ylabel('Normalized gap / bound')
                ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
                ax.tick_params(length=3, width=0.75)
        handles = [Line2D([], [], color='black', ls='-', label='Measured gap'),
                   Line2D([], [], color='black', ls='--', label=BOUND_LABELS[bound_key])]
        handles += [Line2D([], [], color=tolerance_styles[e][1], marker=tolerance_styles[e][0],
                           ls='none', mfc='white', ms=4, label=epsilon_label(e)) for e in tolerances]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.55, 0.995),
                   ncol=2 if len(handles) > 4 else len(handles), columnspacing=1.8, handlelength=2.5)
        stem = folder/('gap_bounds'+('' if len(cases) <= 3 else f'_{offset//3+1}'))
        export_figure(fig, stem, audit)
        plt.close(fig)
        outputs.append(stem.name)

    for case in cases:
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
        fig.subplots_adjust(left=0.11, right=0.98, bottom=0.11, top=0.83, hspace=0.47, wspace=0.35)
        specifications = (('true_relative_residual', 'True relative transformed residual'),
                          ('relative_solution_error', 'Relative solution error'),
                          ('max_tt_rank', 'Maximum TT rank'),
                          ('effectivity', 'Final bound / measured gap'))
        case_eps = [eps(row) for row in selected if row['case_id'] == case and finite(eps(row)) and eps(row) > 0]
        for p, (ax, (metric, ylabel)) in enumerate(zip(axes.flat, specifications)):
            label_panel(ax, chr(97+p))
            panel_has_values = False
            for method in methods:
                group = [r for r in selected if r['case_id'] == case and r['method'] == method]
                xx, yy, lows, highs = [], [], [], []
                for epsilon in sorted({eps(r) for r in group if finite(eps(r))}):
                    same = [r for r in group if eps(r) == epsilon]
                    values = []
                    for row in same:
                        history = gap_history(row, folder)
                        final = history[-1] if history else {}
                        if metric == 'effectivity':
                            gap, bound = final.get('gap_norm'), final.get(bound_key)
                            value = (bound/gap if finite(gap) and gap > 0 and finite(bound)
                                     and final.get('gap_above_numeric_floor') is not False else None)
                            if final.get('gap_above_numeric_floor') is False:
                                notes.append({'omitted_effectivity': row.get('_source_record'),
                                              'reason': 'Measured gap is at the diagnostic floating-point floor.'})
                        else:
                            value = scalar(row, metric, final.get(metric))
                        if finite(value) and value > 0:
                            values.append(value)
                            if not success(row) and metric != 'effectivity':
                                ax.plot(epsilon, value, marker='x', color='black', ms=4, ls='none')
                    xx.append(epsilon)
                    yy.append(statistics.median(values) if values else float('nan'))
                    lows.append(min(values) if values else float('nan'))
                    highs.append(max(values) if values else float('nan'))
                if any(math.isfinite(value) for value in yy):
                    panel_has_values = True
                    ax.plot(xx, yy, color='black', ls=LINESTYLES[method], marker=MARKERS[method],
                            mfc='white', ms=4, mew=0.9, label=LABELS[method])
                    for x, mid, low, high in zip(xx, yy, lows, highs):
                        if math.isfinite(mid) and low != high:
                            ax.errorbar(x, mid, yerr=[[mid-low], [high-mid]], fmt='none', ecolor='black', capsize=2)
            ax.set_xscale('log')
            ax.xaxis.set_major_locator(LogLocator(base=10))
            ax.xaxis.set_minor_formatter(NullFormatter())
            if case_eps:
                ax.set_xlim(min(case_eps)/2, max(case_eps)*2)
            if metric != 'max_tt_rank' and panel_has_values:
                ax.set_yscale('log')
            if metric == 'max_tt_rank':
                ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            if not panel_has_values:
                empty_panel(ax, 'At floating-point floor' if metric == 'effectivity' else 'No measurement recorded')
            ax.set_xlabel('TT truncation tolerance')
            ax.set_ylabel(ylabel)
            ax.tick_params(length=3, width=0.75)
        source = next(r for r in selected if r['case_id'] == case)
        fig.suptitle(case_title(source), y=0.985, fontsize=11)
        fig.legend(handles=[Line2D([], [], color='black', ls=LINESTYLES[m], marker=MARKERS[m],
                                   mfc='white', ms=4, label=LABELS[m]) for m in methods],
                   loc='upper center', bbox_to_anchor=(0.55, 0.945), ncol=1)
        stem = folder/('gap_tolerance_'+safe_name(case))
        export_figure(fig, stem, audit)
        plt.close(fig)
        outputs.append(stem.name)
    return outputs


def main():
    global RUN_NOTE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--gap-bound', choices=tuple(BOUND_LABELS), default='bound_norm')
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--display', action='store_true')
    args = parser.parse_args()
    folder = args.results.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    rows = load_rows(folder)
    manifest_path = folder/'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
    smoke = (manifest.get('formal') is False or manifest.get('phase') == 'smoke'
             or manifest.get('run_kind') == 'smoke'
             or any(row.get('run_kind') == 'smoke' or row.get('phase') == 'smoke' for row in rows))
    RUN_NOTE = 'CPU correctness check: not performance evidence' if smoke else ''
    counts = export_tables(folder, rows, args.gap_bound)
    if smoke:
        report_path = folder/'results.md'
        report_path.write_text('> CPU 小规模正确性检查；下列时间不能作为正式性能结果。\n\n'+
                               report_path.read_text(encoding='utf-8'), encoding='utf-8')
    notes = []
    figures = []
    if rows:
        plt = setup_plotting()
        figures += ablation_figures(folder, rows, plt, args.audit, notes)
        figures += gap_figures(folder, rows, plt, args.audit, notes, args.gap_bound)
    report = {'counts': counts, 'figures': figures, 'gap_bound': args.gap_bound, 'smoke_check': smoke,
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'data_selection': {'time_panel': 'phase=timing; seed0 repeat range; other seeds separate',
                                 'profile_panel': 'phase=profile only; mean of measured component fractions',
                                 'gap_panels': 'experiment=gap and phase=diagnostic; all records retained'},
              'notes': notes, 'rendered_visual_review': 'pending'}
    dump_json(folder/'figure_manifest.json', report)
    print(json.dumps({'recorded_cases': len(rows), 'figures': figures, 'report': str(folder/'results.md')}, ensure_ascii=False))
    if args.display:
        from IPython.display import Image, Markdown, display
        for name in figures:
            display(Image(filename=str(folder/(name+'.png'))))
        display(Markdown((folder/'results.md').read_text(encoding='utf-8')))


if __name__ == '__main__':
    main()
