"""Plot the coupled experiment from saved observations only.

The step plots use the diagnostic pass; the time plots use true-residual
checks from the separate timing pass.  All timing observations are retained
in the cost panels.  Missing batches are rejected unless --allow-partial is
explicitly supplied, in which case missing curves are labelled and metadata
does not claim that the comparison is complete.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator


HERE = Path(__file__).resolve().parent
METHODS = ('dgmres', 'tt_dgmres', 'tt_sdgmres')
LABELS = {'dgmres': 'DGMRES', 'tt_dgmres': 'TT-DGMRES', 'tt_sdgmres': 'TT-sDGMRES'}
STYLES = {
    'dgmres': dict(marker='o', markersize=3.4, markerfacecolor='black',
                   markeredgewidth=0.65, linestyle='-', linewidth=0.85, zorder=3),
    'tt_dgmres': dict(marker='s', markersize=4.4, markerfacecolor='white',
                      markeredgewidth=0.8, linestyle=(0, (5, 3)), linewidth=1.0, zorder=4),
    'tt_sdgmres': dict(marker='^', markersize=4.5, markerfacecolor='white',
                       markeredgewidth=0.8, linestyle=(0, (1.5, 2)), linewidth=1.05, zorder=5),
}
FIGURE_CONTRACT = {
    'question': 'How do the methods trade convergence, runtime and storage as dimension and convection increase?',
    'claim': 'The saved runs determine the tradeoff; no method is assumed to be faster or to converge.',
    'archetype': 'quantitative_grid',
    'panel_roles': ['smaller size, moderate convection', 'smaller size, stronger convection',
                    'larger size, moderate convection', 'larger size, stronger convection'],
    'backend': 'Python/matplotlib',
    'reuse': 'style-only inheritance from the existing experiment figures',
    'typography': 'User-requested monochrome SIAM-style serif typography overrides the default sans-serif style.',
    'glyph_floor_pt': 5.0,
    'exports': ['PDF', 'SVG', 'PNG 600 dpi'],
    'curve_selection': 'seed 0 for TT-sDGMRES; the sole deterministic runs for the other methods',
    'cost_aggregation': 'All returned timing observations; median with min/max and individual points. OOM calls remain explicit failures without invented cost values.',
    'interval_interpretation': 'Min/max is observed seed range, not a confidence interval or timing-repeat uncertainty.',
    'interpolation': 'none; straight segments join observed residuals only',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def case_key(case):
    return (int(case['N']), float(case['convection']))


def run_key(case):
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]


def _same(left, right):
    return math.isclose(float(left), float(right), rel_tol=5e-10, abs_tol=5e-14)


def _load_batch(directory, phase, allow_partial):
    directory = Path(directory)
    manifest_path = directory/'manifest.json'
    if not manifest_path.exists():
        raise ValueError(f'Missing {phase} manifest; no figure was rendered.')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('phase') != phase:
        raise ValueError(f'Expected {phase} data, got {manifest.get("phase")!r}.')
    log = directory/'results.jsonl'
    rows = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines() if line.strip()] if log.exists() else []
    failure_log = directory/'failed_cases.jsonl'
    failures = [json.loads(line) for line in failure_log.read_text(encoding='utf-8').splitlines() if line.strip()] if failure_log.exists() else []
    expected = {run_key(c): c for c in manifest['cases']}
    if len(expected) != len(manifest['cases']):
        raise ValueError('Duplicate case in manifest.')
    by_key = {}
    failed_by_key = {}
    histories = {}
    provenance = {str(manifest_path): digest(manifest_path)}
    if log.exists():
        provenance[str(log)] = digest(log)
    if failure_log.exists():
        provenance[str(failure_log)] = digest(failure_log)
    for failure in failures:
        key = failure['run_key']
        if key in failed_by_key or key not in expected:
            raise ValueError('Duplicate or unexpected failed run.')
        if failure.get('status') != 'cuda_out_of_memory' or failure.get('phase') != phase:
            raise ValueError('Unrecognized failure status or phase.')
        for field, value in expected[key].items():
            if failure.get(field) != value:
                raise ValueError('Failed run does not match its manifest case.')
        failed_by_key[key] = failure
    for row in rows:
        key = row['run_key']
        if key in by_key or key in failed_by_key or key not in expected:
            raise ValueError('Duplicate or unexpected run in result log.')
        for field, value in expected[key].items():
            if row.get(field) != value:
                raise ValueError(f'Result does not match its manifest case: {key}/{field}.')
        if row.get('phase') != phase:
            raise ValueError('Result phase does not match the manifest.')
        if phase == 'timing' and row.get('performance_timing_eligible') is not True:
            raise ValueError('Non-timing observation supplied as performance evidence.')
        if phase == 'timing':
            elapsed = row.get('solve_call_seconds')
            if elapsed is None or not math.isfinite(float(elapsed)) or float(elapsed) <= 0:
                raise ValueError('Timing data must record a positive complete solve_call_seconds value.')
            if float(elapsed) < float(row['solver_seconds']):
                raise ValueError('Complete solve-call time is shorter than internal solver time.')
        by_key[key] = row
        file = directory/'histories'/(key+'.json')
        if file.exists():
            history = json.loads(file.read_text(encoding='utf-8'))
            if history['case'] != expected[key]:
                raise ValueError('History case does not match manifest.')
            histories[key] = history
            provenance[str(file)] = digest(file)
    missing = sorted(set(expected)-set(by_key)-set(failed_by_key))
    missing_histories = sorted(set(by_key)-set(histories))
    complete = not missing and not missing_histories
    if not complete and not allow_partial:
        raise ValueError(f'{phase} batch is incomplete: {len(missing)} missing runs, '
                         f'{len(missing_histories)} missing histories. Use --allow-partial only to label an incomplete batch.')
    return {'directory': directory, 'manifest': manifest, 'rows': rows,
            'by_key': by_key, 'histories': histories, 'complete': complete,
            'failures': failures, 'failed_by_key': failed_by_key,
            'missing_runs': missing, 'missing_histories': missing_histories,
            'provenance': provenance}


def _history_coordinates(points):
    names = ('cycle', 'arnoldi_step', 'correction_dim', 'total_arnoldi_steps')
    return [tuple(int(p[k]) for k in names) for p in points]


def _validate_points(points, record, field):
    if not points:
        raise ValueError('Empty residual history.')
    xs = [float(p[field]) for p in points]
    ys = [float(p['true_relative_residual']) for p in points]
    if any(not math.isfinite(v) or v <= 0 for v in ys):
        raise ValueError('Logarithmic residual plots require positive finite recorded residuals.')
    if any(not math.isfinite(v) for v in xs) or any(b <= a for a, b in zip(xs, xs[1:])):
        raise ValueError('Recorded coordinates must be finite and strictly increasing.')
    if field == 'seconds' and any(v <= 0 for v in xs):
        raise ValueError('Logarithmic time plots require strictly positive recorded elapsed times; no timestamp is shifted.')
    if int(points[-1]['total_arnoldi_steps']) != int(record['iterations']):
        raise ValueError('Last check does not match the recorded final iteration.')
    if not _same(ys[-1], record['true_relative_residual']):
        raise ValueError('Last residual differs from the result log.')
    return xs, ys


def prepare_data(timing_dir, trace_dir, allow_partial=False):
    """Validate records and source pairing without making any figure."""
    timing = _load_batch(timing_dir, 'timing', allow_partial)
    trace = _load_batch(trace_dir, 'diagnostic_trace', allow_partial)
    tm, dm = timing['manifest'], trace['manifest']
    if tm['environment'] != dm['environment']:
        raise ValueError('Timing and diagnostic hardware/software environments differ.')
    tc = {k: v for k, v in tm['settings'].items() if k not in ('record_true_each_step', 'progress')}
    dc = {k: v for k, v in dm['settings'].items() if k not in ('record_true_each_step', 'progress')}
    if tc != dc:
        raise ValueError('Timing and diagnostic numerical settings differ.')
    for name in ('coupled_problem.py', 'solvers.py', 'tt_ops.py'):
        if tm['sources'][name] != dm['sources'][name]:
            raise ValueError('Timing and diagnostic numerical source hashes differ.')
    cases = sorted({case_key(c) for c in tm['cases']})
    if len(cases) != 4:
        raise ValueError('The planned comparison has four size/convection configurations.')
    if sorted({case_key(c) for c in dm['cases']}) != cases:
        raise ValueError('Diagnostic cases do not match timing cases.')
    curves = []
    omissions = []
    for case in cases:
        for method in METHODS:
            known_failures = [dict(f, failure_phase=p) for p,batch in (('timing',timing),('diagnostic_trace',trace))
                for f in batch['failures'] if case_key(f)==case and f['method']==method and int(f['seed'])==0]
            if known_failures:
                omissions.append({'case':case,'method':method,'reason':'CUDA out of memory',
                    'failure_phases':[f['failure_phase'] for f in known_failures], 'terminal_failure':True})
                continue
            matched = [r for r in timing['rows'] if case_key(r) == case and r['method'] == method and int(r['seed']) == 0]
            if len(matched) > 1:
                raise ValueError('Multiple seed-zero trajectories for one method/case.')
            if not matched:
                omissions.append({'case': case, 'method': method, 'reason': 'timing run absent'})
                continue
            row = matched[0]
            key = row['run_key']
            if key not in trace['by_key'] or key not in timing['histories'] or key not in trace['histories']:
                omissions.append({'case': case, 'method': method, 'reason': 'paired trace/history absent'})
                continue
            traced = trace['by_key'][key]
            for field in ('iterations', 'cycles', 'status', 'residual_success'):
                if traced[field] != row[field]:
                    raise ValueError(f'Diagnostic changed a solver result: {key}/{field}.')
            for field in ('true_relative_residual', 'relative_solution_error'):
                if not _same(traced[field], row[field]):
                    raise ValueError(f'Diagnostic final value differs from timing result: {key}/{field}.')
            th, dh = timing['histories'][key], trace['histories'][key]
            points = dh['true_residual_history']
            expected = [(0,0,0,0)] + _history_coordinates(dh['model_history'])
            if _history_coordinates(points) != expected:
                raise ValueError('Diagnostic must record exactly the initial point and every least-squares candidate.')
            if _history_coordinates(dh['model_history']) != _history_coordinates(th['model_history']):
                raise ValueError('Diagnostic changed the least-squares iteration sequence.')
            steps, residuals = _validate_points(points, traced, 'total_arnoldi_steps')
            seconds, timed_residuals = _validate_points(th['history'], row, 'seconds')
            if seconds[-1] > float(row['solver_seconds']) * (1+1e-10) + 1e-12:
                raise ValueError('A real residual check is later than the recorded solver runtime.')
            curves.append({'run_key': key, 'case': case, 'method': method, 'seed': 0,
                'steps': steps, 'residuals': residuals, 'seconds': seconds,
                'timed_residuals': timed_residuals, 'residual_success': bool(row['residual_success']),
                'status': row['status'], 'iterations': int(row['iterations'])})
    complete = timing['complete'] and trace['complete'] and not any(not o.get('terminal_failure') for o in omissions)
    if not complete and not allow_partial:
        raise ValueError('The paired comparison is incomplete; no figure was rendered.')
    environment = tm['environment']
    return {'timing': timing, 'trace': trace, 'cases': cases, 'curves': curves,
        'omissions': omissions, 'complete': complete, 'tol': float(tc['tol']),
        'gpu': environment.get('gpu', environment.get('device', 'unspecified')),
        'timing_failure_count':len(timing['failures']), 'trace_failure_count':len(trace['failures']),
        'environment': environment, 'settings': tc,
        'provenance': {**timing['provenance'], **trace['provenance']}}


def _style():
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 10, 'axes.labelsize': 10,
        'axes.titlesize': 10.5, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'axes.linewidth': 0.65, 'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.major.width': 0.65, 'ytick.major.width': 0.65,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'savefig.bbox': None})


def _legend(fig):
    handles = [Line2D([], [], color='black', **STYLES[m]) for m in METHODS]
    fig.legend(handles, [LABELS[m] for m in METHODS], loc='upper center',
        bbox_to_anchor=(0.54, 0.987), ncol=3, frameon=False,
        handlelength=3.0, handletextpad=0.6, columnspacing=1.8, fontsize=9.5)


def _format_axes(ax, number, title):
    ax.set_title('('+chr(97+number)+')', loc='left', pad=7, fontsize=10)
    ax.set_title(title, loc='center', pad=7, fontsize=10.5)
    ax.tick_params(which='both', top=True, right=True)
    ax.grid(axis='y', which='major', color='0.87', linestyle=':', linewidth=0.45)


def _alignment(fig, axes, prefix):
    fig.canvas.draw()
    scripts = Path(__file__).resolve().parents[1]
    boxes = [ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted()) for ax in axes]
    for box in boxes[1:]:
        if max(abs(box.width-boxes[0].width), abs(box.height-boxes[0].height))*72 > 1.5:
            raise ValueError('Unequal rendered comparable panel dimensions.')
    if (scripts/'audit_panel_alignment.py').exists():
        sys.path.insert(0, str(scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        return require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=list('abcd'), strict=True,
                                                   json_out=prefix.with_suffix('.alignment.json'))
    result = {'verdict': 'LOCAL GEOMETRY CHECK ONLY', 'full_alignment_audit_available': False,
              'plot_rectangles_inches': [[b.x0,b.y0,b.width,b.height] for b in boxes]}
    write_json(prefix.with_suffix('.alignment.json'), result)
    return result


def _export(fig, axes, output, name, metadata):
    prefix = output/name
    metadata['alignment'] = _alignment(fig, axes, prefix)
    fig.savefig(prefix.with_suffix('.pdf'))
    fig.savefig(prefix.with_suffix('.svg'))
    fig.savefig(prefix.with_suffix('.png'), dpi=600)
    plt.close(fig)
    write_json(prefix.with_suffix('.plot_metadata.json'), metadata)
    return prefix


def _metadata(data, name, question):
    return {'figure': name, 'figure_question': question, 'contract': FIGURE_CONTRACT,
        'complete_comparison': data['complete'], 'omissions': data['omissions'],
        'completion_meaning': 'All planned attempts and required histories are accounted for; terminal OOM is recorded, not convergence.',
        'planned_timing_runs': len(data['timing']['manifest']['cases']),
        'planned_diagnostic_runs': len(data['trace']['manifest']['cases']),
        'converged_timing_runs': sum(bool(r['residual_success']) for r in data['timing']['rows']),
        'environment': data['environment'], 'settings': data['settings'],
        'source_hashes': data['provenance'], 'timing_observations': len(data['timing']['rows']),
        'diagnostic_observations': len(data['trace']['rows']), 'curves': data['curves'],
        'timing_oom_failures':data['timing']['failures'], 'diagnostic_oom_failures':data['trace']['failures'],
        'source_data_unchanged': True}


def draw_convergence(data, output, by_time=False):
    name = 'coupled_convergence_time' if by_time else 'coupled_convergence_steps'
    fig, axes = plt.subplots(2,2,figsize=(7.2,5.8), sharey=True)
    fig.subplots_adjust(left=0.12,right=0.975,bottom=0.18,top=0.865,wspace=0.18,hspace=0.31)
    values = [v for curve in data['curves'] for v in (curve['timed_residuals'] if by_time else curve['residuals'])]
    lower = min([data['tol']/10]+values)
    lower = 10**math.floor(math.log10(lower))
    upper = max([1.4]+[v*1.2 for v in values])
    for number,(ax,case) in enumerate(zip(axes.flat,data['cases'])):
        for position,method in enumerate(METHODS):
            found=[c for c in data['curves'] if c['case']==case and c['method']==method]
            if not found:
                omission=next((o for o in data['omissions'] if o['case']==case and o['method']==method),{})
                status='OOM' if omission.get('terminal_failure') else 'unavailable'
                ax.text(0.04,0.08+position*0.07,LABELS[method]+': '+status,transform=ax.transAxes,fontsize=8.5)
                continue
            curve=found[0]
            xs = curve['seconds'] if by_time else curve['steps']
            ys = curve['timed_residuals'] if by_time else curve['residuals']
            stride = max(1, (len(xs)-1)//7)
            marks = list(range(1+position, len(xs), stride)) or [len(xs)-1]
            ax.semilogy(xs,ys,color='black',markevery=None if by_time else marks,**STYLES[method])
            if not curve['residual_success']:
                ax.plot(xs[-1],ys[-1],marker='x',color='black',markersize=6,markeredgewidth=1.0,linestyle='none',zorder=10)
        ax.axhline(data['tol'],color='0.5',linestyle=(0,(7,3)),linewidth=0.7,zorder=1)
        ax.set_ylim(lower,upper)
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        if by_time:
            ax.set_xscale('log')
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.set_xlim(left=0)
        _format_axes(ax,number,r'$N='+f'{case[0]:,}'+r',\quad\beta='+f'{case[1]:g}'+r'$')
        if number>=2:
            ax.set_xlabel('Elapsed solver time (s; log scale)' if by_time else 'Cumulative Arnoldi steps',labelpad=5)
        if number%2==0:
            ax.set_ylabel('True relative transformed residual',labelpad=6)
    _legend(fig)
    incomplete = 'INCOMPLETE BATCH; ' if not data['complete'] else ''
    fig.text(0.54,0.095,incomplete+f"{data['gpu']}; float64; sketch seed 0; a = 2.",ha='center',fontsize=8.5)
    fig.text(0.54,0.056,'Timing-pass checks; time starts after the input consistency check.' if by_time else 'Initial point and every least-squares candidate; no model residuals.',ha='center',fontsize=8.5)
    fig.text(0.54,0.018,r'Horizontal line: tolerance $10^{-8}$; final cross: tolerance not reached.',ha='center',fontsize=8.5)
    metadata=_metadata(data,name,'Does the convergence/runtime tradeoff persist across size and convection?')
    metadata.update({'coordinate':'seconds from timing history' if by_time else 'Arnoldi steps from diagnostic trace',
        'time_policy':'Only independent timing-pass solver_seconds/check timestamps are plotted; their zero excludes the initial input consistency check. Cost panels instead use complete synchronized solve_call_seconds. Diagnostic seconds are never performance evidence.',
        'plotted_runs':len(data['curves']), 'unplotted_timing_runs':len(data['timing']['rows'])-len(data['curves']),
        'other_seeds_destination':'all-seed cost panels and raw terminal-results table',
        'physical_size_inches':[7.2,5.8]})
    return _export(fig,list(axes.flat),output,name,metadata)


def draw_costs(data, output):
    name='coupled_cost_storage'
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.8))
    fig.subplots_adjust(left=0.12,right=0.975,bottom=0.205,top=0.865,wspace=0.30,hspace=0.38)
    specs=(('solve_call_seconds','Complete solve-call time (s)',1.0),
           ('peak_basis_bytes','Peak Krylov basis storage (MiB)',2.0**20),
           ('peak_gpu_allocated_bytes','Peak allocated GPU memory (MiB)',2.0**20),
           ('operator_storage','Applied operator storage (KiB)',2.0**10))
    aggregates=[]
    for number,(ax,(field,label,scale)) in enumerate(zip(axes.flat,specs)):
        for case_number,case in enumerate(data['cases']):
            for position,method in enumerate(METHODS):
                rows=sorted((r for r in data['timing']['rows'] if case_key(r)==case and r['method']==method),key=lambda r:r['seed'])
                failures=[r for r in data['timing']['failures'] if case_key(r)==case and r['method']==method]
                xpos=case_number+(position-1)*0.24
                if failures:
                    ax.plot([xpos],[0.06],transform=ax.get_xaxis_transform(),marker='X',color='black',
                            linestyle='none',markersize=5.5,zorder=9)
                key=('matrix_free_operator_storage_bytes' if method=='dgmres' else 'operator_mpo_storage_bytes') if field=='operator_storage' else field
                if not rows or any(r.get(key) is None for r in rows):
                    continue
                values=[float(r[key])/scale for r in rows]
                if any(not math.isfinite(v) or v<=0 for v in values):
                    raise ValueError('Logarithmic cost panels require positive finite observations.')
                median=statistics.median(values)
                style=dict(STYLES[method]);style.pop('linestyle');style.pop('linewidth');style.pop('zorder')
                ax.errorbar([xpos],[median],yerr=[[median-min(values)],[max(values)-median]],
                    fmt=style.pop('marker'),color='black',elinewidth=0.8,capsize=2.5,linestyle='none',zorder=5,**style)
                for i,(row,value) in enumerate(zip(rows,values)):
                    offset=(i-(len(rows)-1)/2)*0.045
                    ax.plot(xpos+offset,value,marker='.',markersize=3.0,color='0.45',linestyle='none',zorder=6)
                    if not row['residual_success']:
                        ax.plot(xpos+offset,value,marker='x',markersize=5.5,color='black',linestyle='none',zorder=9)
                aggregates.append({'metric':field,'case':case,'method':method,'observations':len(rows),
                    'seeds':[r['seed'] for r in rows], 'values':values,'median':median,
                    'minimum':min(values),'maximum':max(values),'residual_successes':sum(r['residual_success'] for r in rows)})
                aggregates[-1].update(oom_failures=len(failures),oom_seeds=[f['seed'] for f in failures])
        ax.set_yscale('log')
        ax.set_xlim(-0.5,3.5)
        ax.set_xticks(range(4),list('ABCD'))
        ax.set_ylabel(label,labelpad=6)
        _format_axes(ax,number,'')
        if number>=2:
            ax.set_xlabel('Problem configuration',labelpad=5)
    _legend(fig)
    incomplete='INCOMPLETE BATCH; ' if not data['complete'] else ''
    fig.text(0.54,0.139,incomplete+f"{data['gpu']}; returned calls: median, min/max and individual points.",ha='center',fontsize=8.5)
    fig.text(0.54,0.098,r'Cases A/B: $N=20\,480$, $\beta=2/8$; C/D: $N=163\,840$, $\beta=2/8$.',ha='center',fontsize=8.5)
    fig.text(0.54,0.057,'TT-sDGMRES: seeds 0, 1, 2; cross on data: no convergence; bottom X: OOM.',ha='center',fontsize=8.5)
    fig.text(0.54,0.018,'GPU peak includes inputs and full-vector certification; basis storage is listed separately.',ha='center',fontsize=8.5)
    metadata=_metadata(data,name,'What runtime and storage costs were actually observed?')
    metadata.update({'aggregates':aggregates,'physical_size_inches':[7.2,5.8],
        'runtime_interpretation':'solve_call_seconds is synchronized complete-call wall time including input consistency checks, initialization, restart and residual certification. Nonconverged calls are not time-to-tolerance; OOM has no fabricated runtime.',
        'operator_storage':'Matrix-free factor storage for ordinary DGMRES; MPO-core storage for TT methods. No hypothetical dense NxN baseline.',
        'all_returned_timing_observations_retained':True,
        'oom_policy':'Each OOM is retained as a terminal failure and marked at the axis bottom; it is excluded from numerical medians because no completed call time is available.'})
    return _export(fig,list(axes.flat),output,name,metadata)


def audit_outputs(prefixes, script_path=None):
    scripts=Path(__file__).resolve().parents[1]
    if not (scripts/'audit_pdf_text.py').exists():
        raise RuntimeError('Full PDF audit tools are unavailable; no QA pass is claimed.')
    sys.path.insert(0,str(scripts))
    from audit_pdf_text import audit_pdf as audit_text
    from audit_figure_collisions import audit_pdf as audit_collisions, write_overlay_pdf
    from validate_figure import validate_source, summarize
    source_path=Path(script_path or __file__)
    preflight=validate_source(source_path.read_text(encoding='utf-8'),'python')
    source_report={'summary':summarize(preflight),'findings':[asdict(f) for f in preflight]}
    reports=[]
    for prefix in prefixes:
        pdf=prefix.with_suffix('.pdf')
        text_report=audit_text(pdf.read_bytes(),minimum_pt=5.0)
        collision_report=audit_collisions(pdf)
        write_json(prefix.with_suffix('.text-audit.json'),text_report)
        write_json(prefix.with_suffix('.collision-audit.json'),collision_report)
        if collision_report.get('findings'):
            write_overlay_pdf(pdf,prefix.with_suffix('.collision-audit.pdf'),collision_report['findings'])
        report={'source_preflight':source_report,'text':text_report,'collision':collision_report,
                'visual_inspection':'pending; inspect exported PNG/PDF before delivery'}
        write_json(prefix.with_suffix('.qa.json'),report)
        reports.append(report)
        if not text_report['auditable'] or text_report['below_minimum_count']:
            raise RuntimeError(f'PDF text audit failed for {prefix.name}.')
        if any(f['severity']=='FAIL' for f in collision_report.get('findings',[])):
            raise RuntimeError(f'Collision audit failed for {prefix.name}.')
        if any(f.level=='FAIL' for f in preflight):
            raise RuntimeError('Source preflight failed.')
    return reports


def draw(timing_dir,trace_dir,output_dir=None,allow_partial=False,audit=False):
    data=prepare_data(timing_dir,trace_dir,allow_partial)
    output=Path(output_dir or timing_dir)
    output.mkdir(parents=True,exist_ok=True)
    _style()
    prefixes=[draw_convergence(data,output),draw_convergence(data,output,by_time=True),draw_costs(data,output)]
    for path,original_hash in data['provenance'].items():
        if digest(path)!=original_hash:
            raise RuntimeError('Source changed during plotting.')
    if audit:
        audit_outputs(prefixes)
    summary={'complete_comparison':data['complete'],'gpu':data['gpu'],
             'completion_meaning':'All planned attempts accounted for, including explicitly recorded OOM failures.',
             'planned_timing_runs':len(data['timing']['manifest']['cases']),
             'planned_trace_runs':len(data['trace']['manifest']['cases']),
             'timing_rows':len(data['timing']['rows']),'trace_rows':len(data['trace']['rows']),
             'converged_timing_runs':sum(bool(r['residual_success']) for r in data['timing']['rows']),
             'timing_oom_count':data['timing_failure_count'],'trace_oom_count':data['trace_failure_count'],
             'curve_points':sum(len(c['steps']) for c in data['curves']),
             'time_check_points':sum(len(c['seconds']) for c in data['curves']),
             'outputs':[p.name for p in prefixes],'source_unchanged':True,
             'qa_run':bool(audit),'visual_inspection_required':True}
    write_json(output/'coupled_figures_summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timing-dir',type=Path,default=HERE/'results_coupled_timing_cuda')
    parser.add_argument('--trace-dir',type=Path,default=HERE/'results_coupled_diagnostic_trace_cuda')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--allow-partial',action='store_true')
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--validate-only',action='store_true')
    args=parser.parse_args()
    if args.validate_only:
        data=prepare_data(args.timing_dir,args.trace_dir,args.allow_partial)
        print(json.dumps({'complete':data['complete'],'curves':len(data['curves']),
                          'timing_runs':len(data['timing']['rows']),'trace_runs':len(data['trace']['rows'])}))
    else:
        draw(args.timing_dir,args.trace_dir,args.output_dir,args.allow_partial,args.audit)
