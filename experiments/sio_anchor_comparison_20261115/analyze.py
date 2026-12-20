"""Analyze paired SIO runs without altering raw data or imputing convergence.

Figure contract: test whether latent anchored reconstruction controls measured
null contamination, and assess its cost at matched *true* accuracy. Each case's
three panels provide outcome accuracy, observable residual convergence and the
null-component mechanism. Quantitative grid; all observed repeats are plotted.
Python/matplotlib only, editable PDF plus PNG, >= 5 pt rendered text, source CSV,
final-rendered alignment and PDF collision/text audits. No smoothing, averaging
of trajectories, extrapolation, simulated data or inferred target-crossing times.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, SymmetricalLogLocator
import numpy as np

DEFAULT_QA = Path(__file__).resolve().parents[1]
ARMS = ('plain_sio', 'anchored_sio')
LABEL = {'plain_sio': 'Original SIO', 'anchored_sio': 'Anchored SIO'}
COLOR = {'plain_sio': '#414141', 'anchored_sio': '#0072B2'}
CASE_LABEL = {'neumann': 'Neumann-Poisson', 'nonsymmetric_mixed': 'Nonsymmetric mixed-sign spectrum'}
MARKER = {'converged_transformed_residual': 'o', 'time_limit': 'x',
          'iteration_limit': '^', 'failed': 's', 'basis_breakdown': 'D',
          'basis_storage_limit': 'v'}
TARGETS = (1e-2, 1e-4, 1e-6, 1e-8)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def numeric(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def flatten(mapping, prefix=''):
    result = {}
    for name, value in mapping.items():
        key = f'{prefix}{name}'
        if isinstance(value, dict):
            result.update(flatten(value, key+'.'))
        elif isinstance(value, (list, tuple)):
            result[key] = json.dumps(value, ensure_ascii=False)
        else:
            result[key] = value
    return result


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_runs(root, cfg):
    runs, raw, summaries, missing = [], [], [], []
    for case in cfg['cases']:
        for repeat in range(1, cfg['repeats']+1):
            for arm in cfg['arms']:
                folder = root/case/f'{arm}_r{repeat}'
                summary_path, history_path = folder/'summary.json', folder/'history.jsonl'
                if not summary_path.exists():
                    missing.append(dict(case=case, repeat=repeat, arm=arm, reason='summary absent'))
                summary = read_json(summary_path) if summary_path.exists() else {
                    'arm': arm, 'repeat': repeat, 'status': 'incomplete'}
                rows = []
                if history_path.exists():
                    for line in history_path.read_text(encoding='utf-8').splitlines():
                        if line.strip():
                            row = json.loads(line)
                            rows.append(dict(case=case, run_status=summary['status'], **row))
                timestamps = [r['elapsed_online_seconds'] for r in rows]
                if any(y < x for x, y in zip(timestamps, timestamps[1:])):
                    raise ValueError(f'Nonmonotone measured times: {folder}')
                raw.extend(rows)
                flat = dict(case=case, **flatten(summary))
                flat['max_rank_all_recorded_categories'] = max((summary.get(name, 1)
                    for name in ('max_tt_rank', 'max_latent_rank', 'max_intermediate_rank')), default=1)
                flat['observed_checkpoints'] = len(rows)
                flat['last_observed_time_seconds'] = timestamps[-1] if timestamps else None
                flat['max_null_relative_error'] = max((r['null_relative_error'] for r in rows
                    if numeric(r.get('null_relative_error'))), default=None)
                flat['max_abs_signed_null_coefficient'] = max((abs(r['null_coefficient']) for r in rows
                    if numeric(r.get('null_coefficient'))), default=None)
                flat['offline_online_residual_max_abs_difference'] = max((
                    abs(r['true_transformed_residual']-r['online_true_transformed_residual'])
                    for r in rows if numeric(r.get('true_transformed_residual'))
                    and numeric(r.get('online_true_transformed_residual'))), default=None)
                summaries.append(flat)
                runs.append(dict(case=case, arm=arm, repeat=repeat, summary=summary,
                                 rows=rows, folder=folder))
    return runs, raw, summaries, missing


def first_attainment(run, metric, target):
    for row in run['rows']:
        if metric == 'joint_true_accuracy':
            values = (row.get('drazin_relative_error'), row.get('true_transformed_residual'))
            passed = all(numeric(v) and v <= target for v in values)
        else:
            value = row.get(metric)
            passed = numeric(value) and value <= target
        if passed:
            return row['elapsed_online_seconds'], row['iteration']
    return None, None


def target_tables(runs, cfg):
    times, pairs = [], []
    lookup = {(r['case'], r['repeat'], r['arm']): r for r in runs}
    for metric in ('drazin_relative_error', 'true_transformed_residual', 'joint_true_accuracy'):
        for target in TARGETS:
            for run in runs:
                seconds, iteration = first_attainment(run, metric, target)
                times.append(dict(case=run['case'], arm=run['arm'], repeat=run['repeat'],
                    metric=metric, target=target, reached=seconds is not None,
                    first_observed_seconds=seconds, first_observed_iteration=iteration,
                    run_status=run['summary']['status']))
            for case in cfg['cases']:
                for repeat in range(1, cfg['repeats']+1):
                    if not all((case, repeat, arm) in lookup for arm in ARMS):
                        continue
                    a, b = [first_attainment(lookup[case, repeat, arm], metric, target)[0] for arm in ARMS]
                    pairs.append(dict(case=case, repeat=repeat, metric=metric, target=target,
                        plain_seconds=a, anchored_seconds=b, both_reached=a is not None and b is not None,
                        speedup_plain_over_anchored=a/b if a is not None and b is not None and b > 0 else None))
    return times, pairs


def paired_checkpoints(runs, cfg):
    """Compare only checkpoints actually observed at the same iteration."""
    records = []
    lookup = {(r['case'], r['repeat'], r['arm']): r for r in runs}
    metrics = ('elapsed_online_seconds', 'drazin_relative_error', 'null_relative_error',
               'null_coefficient', 'correct_space_relative_error', 'true_transformed_residual',
               'transformed_backward_error', 'tt_rounds', 'max_tt_rank')
    for case in cfg['cases']:
        for repeat in range(1, cfg['repeats']+1):
            if not all((case, repeat, arm) in lookup for arm in ARMS):
                continue
            left, right = [{row['iteration']: row for row in lookup[case, repeat, arm]['rows']}
                           for arm in ARMS]
            for iteration in sorted(left.keys() & right.keys()):
                item = dict(case=case, repeat=repeat, iteration=iteration)
                for arm, row in zip(ARMS, (left[iteration], right[iteration])):
                    for metric in metrics:
                        item[f'{arm}.{metric}'] = row.get(metric)
                records.append(item)
    return records


def rcparams():
    plt.rcParams.update({'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 10,
        'axes.labelsize': 10, 'axes.titlesize': 10.5, 'legend.fontsize': 10,
        'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.linewidth': .7,
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'savefig.dpi': 300})


def legend(fig):
    handles = [Line2D([0], [0], color=COLOR[a], lw=2.1,
                     linestyle='-' if a == 'plain_sio' else '--', label=LABEL[a]) for a in ARMS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .89),
               ncol=2, frameon=False, handlelength=2.6, columnspacing=2.8)


def curves(ax, runs, metric, *, signed=False, residual_target=None):
    nonfinite = 0
    max_abs_value = 0.
    for run in sorted(runs, key=lambda r: (r['repeat'] == 1, r['arm'], r['repeat'])):
        rows, arm = run['rows'], run['arm']
        if not rows:
            continue
        t = np.array([r['elapsed_online_seconds'] for r in rows], dtype=float)
        values = np.array([r.get(metric, float('nan')) for r in rows], dtype=float)
        nonfinite += int(np.sum(~np.isfinite(values)))
        # Nonfinite values remain explicit in raw CSV; breaks mark unavailable data.
        valid = np.isfinite(values)
        if np.any(valid):
            max_abs_value = max(max_abs_value, float(np.max(np.abs(values[valid]))))
        values[~valid] = np.nan
        main = run['repeat'] == 1
        ax.plot(t, values, color=COLOR[arm], alpha=1 if main else .34,
                lw=1.9 if main else 1.0, linestyle='-' if arm == 'plain_sio' else '--')
        if np.any(valid):
            k = np.flatnonzero(valid)[-1]
            ax.plot(t[k], values[k], marker=MARKER.get(run['summary']['status'], 's'),
                    color=COLOR[arm], ms=6 if main else 4.7, markerfacecolor='none',
                    mew=1.25 if main else .85, alpha=1 if main else .5, linestyle='none')
    if signed or metric == 'null_relative_error':
        ax.set_yscale('symlog', linthresh=1e-13, linscale=.8)
        if max_abs_value > 1e-13:
            last_exponent = math.floor(math.log10(max_abs_value))
            tick_exponents = list(range(-13, last_exponent+1))
            if len(tick_exponents) > 5:
                tick_exponents = tick_exponents[::2]
            positive_ticks = [10.**exponent for exponent in tick_exponents]
            ax.set_yticks(([-v for v in reversed(positive_ticks)] if signed else [])+[0]+positive_ticks)
        if signed:
            ax.axhline(0, color='#9a9a9a', lw=.7, zorder=0)
            ax.set_ylim(-max(max_abs_value*3., 1e-13), max(max_abs_value*3., 1e-13))
        else:
            ax.set_ylim(bottom=0)
        if max_abs_value <= 1e-13:
            # Do not magnify differences entirely inside the floating-point band.
            ax.set_yscale('linear')
            ax.set_ylim(-1e-13 if signed else 0, 1e-13)
            ax.set_yticks([-1e-13, 0, 1e-13] if signed else [0, 5e-14, 1e-13])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: '0' if value == 0 else f'{value:.0e}'))
    else:
        # Symlog retains a true zero without inventing a positive measured error.
        ax.set_yscale('symlog', linthresh=1e-15, linscale=.8)
        locator = SymmetricalLogLocator(base=10, linthresh=1e-15)
        locator.set_params(numticks=7)
        ax.yaxis.set_major_locator(locator)
        if residual_target is not None:
            ax.axhline(residual_target, color='#999999', lw=.8, linestyle=':', zorder=0)
    ax.set_xlabel('Online time (s)')
    ax.grid(axis='y', color='#e5e5e5', linewidth=.6)
    ax.set_xlim(left=0)
    return nonfinite


def save_figure(fig, base, qa_scripts):
    sys.path.insert(0, str(qa_scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(base)+'.alignment.json',
        overlay_svg=str(base)+'.alignment.svg', tolerance_pt=1.5,
        gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(str(base)+'.pdf')
    fig.savefig(str(base)+'.png', dpi=300)
    plt.close(fig)
    audits = []
    commands = [
        [sys.executable, '-X', 'utf8', str(qa_scripts/'audit_pdf_text.py'), str(base)+'.pdf', '--min-pt', '5', '--json'],
        [sys.executable, '-X', 'utf8', str(qa_scripts/'audit_figure_collisions.py'), str(base)+'.pdf',
         '--json-out', str(base)+'.collision-audit.json', '--overlay-pdf', str(base)+'.collision-audit.pdf']]
    for name, command in zip(('text', 'collision'), commands):
        done = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace')
        (base.parent/f'{base.name}.{name}-audit.log').write_text(done.stdout+done.stderr, encoding='utf-8')
        audits.append(dict(audit=name, returncode=done.returncode))
    return dict(figure=base.name, audits=audits)


def make_figures(root, cfg, runs, qa_scripts):
    output = root/'analysis'
    rcparams()
    results = []
    for case in cfg['cases']:
        subset = [r for r in runs if r['case'] == case]
        if not any(r['rows'] for r in subset):
            continue
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.65))
        fig.subplots_adjust(left=.065, right=.98, top=.73, bottom=.24, wspace=.34)
        fig.suptitle(f"{CASE_LABEL.get(case, case)} | {cfg['n']}^{cfg['d']} = {cfg['N']:,} unknowns",
                     fontsize=13, y=.97)
        legend(fig)
        metrics = [('drazin_relative_error', 'a   Drazin solution accuracy', 'Relative solution error'),
                   ('true_transformed_residual', 'b   True transformed residual', 'Relative transformed residual'),
                   ('null_relative_error', 'c   Null-space contamination', 'Relative null component')]
        missing_points = 0
        for ax, (metric, title, ylabel) in zip(axes, metrics):
            missing_points += curves(ax, subset, metric,
                residual_target=cfg['tol'] if metric == 'true_transformed_residual' else None)
            ax.set_title(title, loc='left', pad=11)
            ax.set_ylabel(ylabel)
        common_right = max(ax.get_xlim()[1] for ax in axes)
        for ax in axes:
            ax.set_xlim(0, common_right)
        repeat_text = (f"All {cfg['repeats']} paired seeds: repeat 1 bold; repeats 2-{cfg['repeats']} faint."
                       if cfg['repeats'] > 1 else 'One paired seed (pipeline validation only).')
        fig.text(.065, .115, repeat_text+' No trajectory averaging or smoothing.', fontsize=9)
        fig.text(.065, .075, 'Endpoints: o residual stop; x time limit; triangle iteration limit; square failure. Last measured checkpoint shown.', fontsize=9)
        fig.text(.065, .035, 'Time includes online setup and acceptance checks; offline audits excluded. Null axis linear below 1e-13; other axes below 1e-15.', fontsize=8.6)
        result = save_figure(fig, output/f'{case}_accuracy_and_contamination', qa_scripts)
        result['nonfinite_points_retained_in_raw_but_not_drawn'] = missing_points
        results.append(result)
    cases = [c for c in cfg['cases'] if any(r['rows'] for r in runs if r['case'] == c)]
    if cases:
        fig, axes = plt.subplots(len(cases), 2, figsize=(10, 3.4*len(cases)+1.4), squeeze=False)
        fig.subplots_adjust(left=.09, right=.97, top=.80, bottom=.17, wspace=.30, hspace=.75)
        fig.suptitle('Backward error and signed null component', fontsize=13, y=.97)
        legend(fig)
        for j, case in enumerate(cases):
            subset = [r for r in runs if r['case'] == case]
            for col, metric in enumerate(('transformed_backward_error', 'null_coefficient')):
                ax = axes[j, col]
                curves(ax, subset, metric, signed=(col == 1))
                ax.set_title(f"{chr(97+2*j+col)}   {CASE_LABEL.get(case, case)}", loc='left', pad=10)
                ax.set_ylabel('Transformed backward error' if col == 0 else 'Signed null coefficient')
            right = max(ax.get_xlim()[1] for ax in axes[j])
            for ax in axes[j]:
                ax.set_xlim(0, right)
        fig.text(.09, .085, 'Same complete repeat set and endpoint symbols as the accuracy figures. Signed coefficient uses the offline left-null vector.', fontsize=8.7)
        fig.text(.09, .05, 'Signed axis linear in [-1e-13, 1e-13]. Backward error uses Frobenius norms of the transformed system A^2 x = A b.', fontsize=8.7)
        results.append(save_figure(fig, output/'backward_and_signed_null', qa_scripts))
    return results


def fmt(value):
    if value is None:
        return '无记录'
    if not numeric(value):
        return str(value)
    return f'{value:.4g}'


def report(root, cfg, runs, summaries, pairs, matched, missing):
    shared_speeds = [p['speedup_plain_over_anchored'] for p in pairs
                     if p['metric'] == 'joint_true_accuracy' and p['both_reached']]
    result_statement = ('在本批全部共同达标的预定精度阈值和配对重复中，锚定组均未比原始组更快。'
                        if shared_speeds and max(shared_speeds) < 1 else
                        '不同配对与精度阈值的结果见后文；不根据未达标运行的终止时间计算加速。')
    lines = [f"{cfg['n']}^{cfg['d']} 维 SIO 与锚定重构 SIO 对比实验", '',
        f"数据标识：{root.name}。实际维度 {cfg['n']}^{cfg['d']} = {cfg['N']:,}。",
        f"每个算例计划 {cfg['repeats']} 次配对重复；已结束 {len(runs)-len(missing)}/{len(runs)} 组。",
        '全部运行、失败、时间限制和迭代限制均保留；统计不只选取成功运行。',
        result_statement, '',
        '实验要回答的问题',
        '锚定重构能否把输出中的零空间分量控制在单次输出误差量级，以及这项改变的时间、TT秩与运算代价。',
        '本次不是 M7 周期投影实验，也不计算符号函数。', '',
        '两组算法与公平性',
        '原始组使用现有 sketch-and-select SIO：辅助草图最小二乘选择绝对值最大的 4 个系数作不完全正交化。',
        '原始组：从 Ab 生成物理空间基 V，拟合 SA²V，输出 X = round(Vc)。',
        '锚定组：从 b 生成潜变量基 U，拟合 SA³U，先 Y = round(Uc)，再 X = round(AY)。',
        '两组在精确算术下的物理试探空间相同；有限精度与截断后的基可以不同，因此本实验考察的是整体实现。',
        f"两组均为零初值、index=1、无重启、最多 {cfg['maxit']} 步、相对截断容差 {cfg['round_eps']:.1e}、",
        f"实际变换残差与实际草图变换残差共同停止阈值 {cfg['tol']:.1e}，草图行数 {cfg['rows']}。",
        f"相同配对种子：{cfg['seeds']}；相同秩上限 {cfg['rank_cap']}；单组在线软时间上限 {cfg['seconds']} 秒。",
        f"基张量存储上限 {cfg['basis_bytes']/1024**2:.0f} MiB 仅限制已保存基，不是进程峰值内存限制。",
        '每个 KRP 随机截断调用采用相同相对容差；其经验校验不构成确定性截断误差证书。',
        '锚定组多出的一次 A 作用和输出截断全部计入在线时间和操作计数。',
        '在线仅接收算子、右端项、形状与 index；不使用零空间基、Drazin 参考解或零空间监测。',
        '谱与参考解通过可核验的构造给出，完整大张量展开被禁止。非对称例为含正负谱的相似变换算子；不能外推到任意强非正规问题。', '',
        '指标定义',
        '记 X*=A^D b，q 为单位右零向量，l^T q=1，Q=q l^T，P=I-Q。',
        'Drazin 相对解误差 = ||X-X*||F / ||X*||F。',
        '零空间相对污染 = ||QX||F / ||X*||F；带符号系数 = l^T X；正确空间误差 = ||P(X-X*)||F / ||X*||F。',
        '真实变换相对残差 = ||A(b-AX)||F / ||Ab||F；它不能检测零空间污染。',
        '变换系统后向误差 = ||A(b-AX)||F / (||A²||F ||X||F + ||Ab||F)。',
        '该后向误差对应 A²X=Ab，分母为精确算子 Frobenius 范数；不同算例不能仅凭其数值大小直接比较难度。',
        '预测草图残差来自小最小二乘；实际草图残差对最终截断后的输出重算。停止规则使用后者与真实变换残差。',
        f"Arnoldi 缺陷每 {cfg['audit_every']} 步用实际存储的 TT 基抽检，所报最大值是抽检最大值，不是每一步的最大值。",
        '潜变量组核验的是潜变量空间关系，最小二乘列另外直接收缩得到，不沿用失效 Hessenberg 系数。', '',
        '计时口径',
        '在线时间包括草图设置、基生成、小最小二乘、重构、额外输出截断与实际残差验收。',
        'Drazin 参考误差、零空间、输出误差及 Arnoldi 审计属于离线诊断：从在线时间扣除，但保留在总墙钟时间。',
        '正式运行的诊断记录、日志和检查点核复制也归入离线诊断；结束后 NPZ 文件导出未计入求解时间。',
        '时间上限在检查点执行，单次收缩可能超过软上限。history 的计时是在该检查点诊断之前取值，summary 包含全部完成诊断时间。',
        '曲线端点为最后核验的迭代，发生失败时端点不虚构为失败发生时的新解。', '',
        '逐组结果（数值为最后完成检查点；时间与计数为完整运行）']
    for s in summaries:
        lines.append(f"{s['case']} / {s['arm']} / 重复{s['repeat']}: {s['status']}; "
            f"完成步={s.get('last_completed_iteration', 0)}; 在线/墙钟秒={fmt(s.get('online_seconds'))}/{fmt(s.get('total_wall_seconds'))}; "
            f"Drazin误差={fmt(s.get('last_metrics.drazin_relative_error'))}; "
            f"零空间={fmt(s.get('last_metrics.null_relative_error'))}; "
            f"真变换残差={fmt(s.get('last_metrics.true_transformed_residual'))}; "
            f"后向误差={fmt(s.get('last_metrics.transformed_backward_error'))}; "
            f"TT秩峰值(存储状态含潜变量/潜变量单列/临时对象)={s.get('max_tt_rank')}/{s.get('max_latent_rank')}/{s.get('max_intermediate_rank')}; "
            f"记录类别总峰值={s.get('max_rank_all_recorded_categories')}; round次数={s.get('tt_rounds')}; "
            f"显式A作用={s.get('A_actions')}; 融合A层数={s.get('A_fused_layers')}; "
            f"Arnoldi抽检最大缺陷={fmt(s.get('max_arnoldi_relative_defect'))}")
        if s.get('failure.error'):
            lines.append('  失败详情：'+s['failure.error'])
    lines += ['', '分组终止概况（中位数 [最小, 最大]，仅为配对种子重复的描述统计，无显著性检验）',
        '各组可能在不同迭代终止；online_seconds 是终止耗时，不能直接称为收敛时间或据此比较加速。',
        '末次污染大小也可能对应不同迭代/误差，下面另给共同检查点与共同精度比较。']
    for case in cfg['cases']:
        for arm in cfg['arms']:
            group = [s for s in summaries if s['case'] == case and s['arm'] == arm]
            lines.append(f"{case} / {arm}: 状态 {dict(Counter(s['status'] for s in group))}")
            for metric in ('online_seconds', 'last_metrics.drazin_relative_error', 'last_metrics.null_relative_error',
                           'max_null_relative_error', 'last_metrics.true_transformed_residual',
                           'last_metrics.transformed_backward_error', 'max_tt_rank', 'tt_rounds', 'reconstruction_seconds'):
                values = [s[metric] for s in group if numeric(s.get(metric))]
                if values:
                    lines.append(f"  {metric}: {fmt(statistics.median(values))} [{fmt(min(values))}, {fmt(max(values))}], n={len(values)}")
    lines += ['', '同一迭代的配对检查点', '每对展示最后一个双方均实际完成的共同检查点；全部共同点在 paired_checkpoint_metrics.csv。']
    for case in cfg['cases']:
        for repeat in range(1, cfg['repeats']+1):
            common = [r for r in matched if r['case'] == case and r['repeat'] == repeat]
            if common:
                row = common[-1]
                lines.append(f"{case} / 重复{repeat} / k={row['iteration']}: "
                    f"原始/锚定零空间={fmt(row.get('plain_sio.null_relative_error'))}/{fmt(row.get('anchored_sio.null_relative_error'))}; "
                    f"原始/锚定Drazin误差={fmt(row.get('plain_sio.drazin_relative_error'))}/{fmt(row.get('anchored_sio.drazin_relative_error'))}; "
                    f"原始/锚定在线秒={fmt(row.get('plain_sio.elapsed_online_seconds'))}/{fmt(row.get('anchored_sio.elapsed_online_seconds'))}。")
    lines += ['', '共同精度下的时间比较',
        '采用同时满足 Drazin 相对解误差与真实变换残差的首个实际核验点；不做插值或未收敛外推。',
        '加速比 = 原始组时间 / 锚定组时间；大于1才表示锚定组更快。']
    any_complete = False
    for case in cfg['cases']:
        for target in TARGETS:
            group = [p for p in pairs if p['case'] == case and p['metric'] == 'joint_true_accuracy' and p['target'] == target]
            valid = [p['speedup_plain_over_anchored'] for p in group if p['both_reached']]
            if len(valid) == cfg['repeats']:
                any_complete = True
                lines.append(f"{case} 阈值 {target:.0e}: 全部 {len(valid)} 对达标；配对加速比中位数 "
                    f"{fmt(statistics.median(valid))}，范围 [{fmt(min(valid))}, {fmt(max(valid))}]。")
            else:
                lines.append(f"{case} 阈值 {target:.0e}: 共同达标 {len(valid)}/{cfg['repeats']} 对；不报告整体加速比，逐对结果保留在 CSV。")
    if not any_complete:
        lines.append('本批数据没有全部重复共同达到的上述精度阈值，因此不支持给出统一加速倍数。')
    lines += ['', '解释范围',
        '锚定关系 Q(AY)=0 在精确算术成立；若最终输出 X=AY+E，则 QX=QE。它消除了潜变量历史误差对输出零空间分量的直接累加项。',
        '本次固定相对容差，且采用随机截断、浮点 A 作用；因此不能宣称实验已证明一个固定的绝对污染上界。',
        '零初值不保证后续 TT 截断永不产生零空间分量。两种方法都可能只有极小污染，此时缺乏清晰优势并不构成失败数据。',
        '零空间图在 1e-13 以下使用线性坐标保留零；浮点噪声附近的细小排序不作算法优势解释。',
        '真变换残差达标不等于 Drazin 解误差达标；必须同时看误差、零空间分量与时间。',
        'summary.csv 保留正确空间误差、累计调用数、存储状态/潜变量/临时对象分别记录的 TT 秩峰值、显式与融合 A 作用计数、各时间分量、Arnoldi 抽检缺陷和失败信息。',
        'M7调用数、投影时间、函数Krylov维数均为0，因为两组均未使用M7。', '',
        '输出文件', 'raw_history.csv：全部原始检查点；summary.csv：全部完整运行汇总。',
        'time_to_target.csv：各运行首次核验达标时间；paired_time_to_target.csv：同种子配对结果。',
        'paired_checkpoint_metrics.csv：同一迭代的配对指标，避免用不同终止迭代直接推断污染改善。',
        '主图：各算例准确性/真实变换残差/零空间污染；附图：后向误差与带符号零空间分量。']
    if missing:
        lines += ['', '未完成记录：'+json.dumps(missing, ensure_ascii=False)]
    (root/'analysis/中文实验报告.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--qa-scripts', type=Path, default=DEFAULT_QA)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    cfg = read_json(root/'protocol.json')
    output = root/'analysis'
    output.mkdir(exist_ok=True)
    executed_source = Path(__file__).read_bytes()
    (output/'executed_analyze.py').write_bytes(executed_source)
    runs, raw, summaries, missing = load_runs(root, cfg)
    times, pairs = target_tables(runs, cfg)
    matched = paired_checkpoints(runs, cfg)
    write_csv(output/'raw_history.csv', raw)
    write_csv(output/'summary.csv', summaries)
    write_csv(output/'time_to_target.csv', times)
    write_csv(output/'paired_time_to_target.csv', pairs)
    write_csv(output/'paired_checkpoint_metrics.csv', matched)
    report(root, cfg, runs, summaries, pairs, matched, missing)
    validation = subprocess.run([sys.executable, '-X', 'utf8', str(args.qa_scripts/'validate_figure.py'), __file__, '--json'],
        capture_output=True, text=True, encoding='utf-8', errors='replace')
    (output/'source_validation.json').write_text(validation.stdout+validation.stderr, encoding='utf-8')
    figures = make_figures(root, cfg, runs, args.qa_scripts)
    audit = dict(raw_rows=len(raw), planned_runs=len(runs), completed_runs=len(runs)-len(missing),
        missing_runs=missing, source_validator_returncode=validation.returncode,
        excluded_runs=0, interpolation='none; first actual checkpoint attainment',
        figure_contract='accuracy outcome, residual acceptance, null-contamination mechanism; all observed repeats',
        figures=figures, visual_inspection='Required before delivery; automated audit does not prove scientific correctness')
    audit['executed_analysis_sha256'] = hashlib.sha256(executed_source).hexdigest()
    audit['executed_analysis_source'] = 'executed_analyze.py'
    audit['analysis_vs_solver_snapshot'] = 'This executed analysis snapshot supersedes the earlier plotting source frozen with solver protocol; solver data are unchanged.'
    (output/'analysis_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    (output/'figure_QA_notes.txt').write_text(
        '源代码预检、最终渲染布局、PDF字形大小和文字碰撞结果见相邻JSON/log。\n'
        '预检WARN处理：PNG为界面与报告预览，矢量PDF为可编辑科学图，因此未额外输出TIFF。\n'
        '12英寸/10英寸画布用于屏幕报告，无指定期刊栏宽要求；未声明符合某期刊最终生产格式。\n'
        '全部3次配对重复直接呈现：重复1粗线、其余浅线，无均值曲线，无误差带，因此无需对聚合量另加误差棒。\n'
        '横轴为实测在线时间。折线连接核验点，不平滑、不插值阈值、不删除非收敛运行。\n'
        '零污染使用symlog，1e-13以内线性；该阈值为显示设计，不是已证明的机器误差界。\n'
        '全部最终PNG仍须逐面板视觉检查。\n', encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if any(item['returncode'] for fig in figures for item in fig['audits']):
        raise SystemExit('Rendered audit requires repair or documented review before delivery')


if __name__ == '__main__':
    main()
