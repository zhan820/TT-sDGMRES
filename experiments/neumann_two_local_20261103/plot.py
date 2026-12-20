"""Two-method Neumann figures from saved numerical checkpoints only.

Actual errors and solution ranks are measured checkpoints, not interpolated
curves. Separate projected-residual figures show every cheap progress sample.
The style follows the existing experiment figures; no old method is retained.
"""
from pathlib import Path
import csv
import hashlib
import json
import math

from experiments.restart_reuse_comparison_20261029 import plot as style


METHODS = ('tt_dgmres_restarted', 'paper_kr_sdgmres')
LABELS = {'tt_dgmres_restarted': 'Restarted TT-DGMRES',
          'paper_kr_sdgmres': 'KR TT-sDGMRES'}
SHORT_LABELS = {'tt_dgmres_restarted': 'TT-DGMRES', 'paper_kr_sdgmres': 'KR TT-sDGMRES'}
COLORS = {'tt_dgmres_restarted': '#000000', 'paper_kr_sdgmres': '#2D63A3'}
MARKERS = {'tt_dgmres_restarted': 's', 'paper_kr_sdgmres': 'o'}
LINESTYLES = {'tt_dgmres_restarted': '-', 'paper_kr_sdgmres': (0, (4.5, 2.5))}
TIME_WINDOW_SECONDS = (0., 1000.)
FIGURE_SPECS = (
    ('backward_error_iterations', 'backward_error', 'iteration',
     r'Transformed backward error $\eta_D$'),
    ('backward_error_time', 'backward_error', 'algorithm_seconds',
     r'Transformed backward error $\eta_D$'),
    ('basis_rank_iterations', 'basis_rank', 'iteration', r'Maximum TT rank of $v_j$'),
    ('solution_rank_iterations', 'rank', 'iteration', r'Maximum TT rank of $x_j$'),
    ('projected_residual_iterations', 'model_relative_residual', 'iteration',
     'Projected relative residual'),
    ('projected_residual_time', 'model_relative_residual', 'algorithm_seconds',
     'Projected relative residual'),
)
STATUS_LABELS = {
    'pending': 'queued', 'running': 'running', 'actual_target_met': 'target met',
    'iteration_limit': 'step limit', 'cycle_limit': 'cycle limit',
    'restart_limit': 'restart limit', 'time_limit': 'time limit',
    'worker_timeout': 'timeout', 'worker_failed': 'failed', 'error': 'failed',
    'resource_limit': 'memory limit', 'memory_infeasible': 'memory infeasible',
    'breakdown': 'breakdown', 'stagnation': 'stagnation',
    'stopped_by_user': 'stopped',
}


def _numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def load(root):
    """Return every requested run, including queued, failed and partial runs."""
    root = Path(root)
    config = _json(root / 'config.json')
    if config['methods'] != list(METHODS):
        raise ValueError('The two-method figures require the requested deterministic/KR method order.')
    state_path = root / 'status.json'
    state = _json(state_path) if state_path.exists() else {}
    active = state.get('active') or {}
    completed = {r['directory']: r for r in state.get('completed', [])}
    records = []
    for n in config['sizes']:
        for method in config['methods']:
            seeds = config['seeds'] if method == 'paper_kr_sdgmres' else config['seeds'][:1]
            for seed in seeds:
                relative = f'n{n}/{method}_seed{seed}'
                directory = root / relative
                path = directory / 'result.json'
                if path.exists():
                    item = _json(path)
                else:
                    rows = []
                    history = directory / 'history.jsonl'
                    if history.exists():
                        for line in history.read_text(encoding='utf-8').splitlines():
                            try:
                                rows.append(json.loads(line))
                            except json.JSONDecodeError:
                                # A concurrent worker may be writing its last line.
                                continue
                    saved = completed.get(relative, {}).get('summary')
                    status = ('running' if active.get('directory') == relative else
                              'stopped_by_user' if state.get('status') == 'stopped_by_user' and rows else
                              'running' if rows and state.get('status') == 'running' else 'pending')
                    item = dict(history=rows, summary=saved or dict(status=status, actual_accuracy_target_met=False))
                records.append(dict(n=n, method=method, seed=seed, source=relative, **item))
    return config, records


def measured_rows(history, metric, xkey):
    """Do not carry an old true error or recovered-solution rank to unchecked steps."""
    rows = []
    actual = metric in ('backward_error', 'rank')
    for row in history:
        if actual and not row.get('actual_error_evaluated', True):
            continue
        if not _numeric(row.get(metric)) or not _numeric(row.get(xkey)):
            continue
        if row[xkey] < 0 or row[metric] < 0:
            raise ValueError('Negative work or error/rank is not a valid measured observation.')
        rows.append(row)
    if any(b[xkey] < a[xkey] for a, b in zip(rows, rows[1:])):
        raise ValueError('Checkpoint work coordinates must be monotone; no plotting-side reordering is applied.')
    return rows


def _export(root, records):
    preferred = ['n', 'method', 'seed', 'iteration', 'arnoldi_steps', 'correction_dimension',
                 'algorithm_seconds', 'backward_error', 'transformed_relative_residual',
                 'actual_error_evaluated', 'actual_target_met', 'rank', 'basis_rank',
                 'model_relative_residual', 'cycle', 'cycle_iteration', 'completed_restarts',
                 'event', 'residual_model', 'solution_recovery', 'retained_tt_basis_count', 'source']
    rows = [dict(n=r['n'], method=r['method'], seed=r['seed'], source=r['source'], **h)
            for r in records for h in r['history']]
    fields = preferred + sorted(set().union(*(row.keys() for row in rows)) - set(preferred)) if rows else preferred
    with (root / 'source_data.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                             if isinstance(value, (dict, list, tuple)) else value
                             for key, value in row.items()})
    with (root / 'run_status.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        fields = ['n', 'method', 'seed', 'status', 'actual_accuracy_target_met', 'iterations',
                  'algorithm_seconds', 'failure', 'source']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in records:
            summary = r['summary']
            writer.writerow(dict(n=r['n'], method=r['method'], seed=r['seed'], source=r['source'],
                                 **{key: summary.get(key) for key in fields if key not in ('n', 'method', 'seed', 'source')}))
    return rows


def _status_note(records, n):
    notes = []
    for method in METHODS:
        selected = [r for r in records if r['n'] == n and r['method'] == method]
        if not selected:
            continue
        statuses = list(dict.fromkeys(r['summary'].get('status', 'pending') for r in selected))
        notes.append(SHORT_LABELS[method] + ': ' + '/'.join(STATUS_LABELS.get(s, s) for s in statuses))
    return '; '.join(notes)


def _configure_style():
    plt, Line2D, alignment = style._setup_plotting()
    # SISC requests print-safe line weights and redundant, non-color encoding.
    # Serif typography is the user's mathematical-journal preference.
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 10, 'axes.labelsize': 10,
        'axes.titlesize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'legend.fontsize': 9, 'axes.linewidth': 1.0, 'axes.grid': False,
        'axes.spines.top': True, 'axes.spines.right': True,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True,
        'xtick.major.size': 3.5, 'ytick.major.size': 3.5,
        'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
        'xtick.minor.width': 1.0, 'ytick.minor.width': 1.0,
        'lines.linewidth': 1.35, 'lines.markersize': 4.2,
        'legend.frameon': False, 'legend.handlelength': 2.5,
        'legend.columnspacing': 1.8, 'legend.handletextpad': .65,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'text.color': 'black',
        'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black',
    })
    return plt, Line2D, alignment


def _observations(record, metric, xkey, stem, exclusions):
    observations = measured_rows(record['history'], metric, xkey)
    if metric in ('backward_error', 'model_relative_residual'):
        zeros = sum(h[metric] == 0 for h in observations)
        if zeros:
            exclusions.append(dict(figure=stem, n=record['n'], method=record['method'],
                                   seed=record['seed'], count=zeros,
                                   rule='Exact zero is not representable on a log axis; retained in source_data.csv.'))
        observations = [h for h in observations if h[metric] > 0]
    return observations


def _panel(ax, config, records, n, metric, xkey, stem, exclusions):
    from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator, MaxNLocator
    actual = metric in ('backward_error', 'rank')
    logarithmic = metric in ('backward_error', 'model_relative_residual')
    selected = [r for r in records if r['n'] == n]
    observed_values = []
    for r in selected:
        obs = _observations(r, metric, xkey, stem, exclusions)
        if not obs:
            continue
        method = r['method']
        x, y = [h[xkey] for h in obs], [h[metric] for h in obs]
        visible_max = TIME_WINDOW_SECONDS[1] if xkey == 'algorithm_seconds' else max(1, config['maxit'])
        # Free edge markers only when the complete series is within the window.
        # Longer runs are clipped rather than drawing data through the margins.
        clip_series = any(value > visible_max for value in x)
        observed_values.extend(y)
        # All data vertices are retained; markevery only controls marker density.
        spacing = max(1, len(x) // 7)
        markers = list(range(0, max(1, len(x) - max(1, spacing // 2)), spacing)) + [len(x) - 1]
        failed = r['summary'].get('status') in (
            'resource_limit', 'memory_infeasible', 'worker_failed', 'worker_timeout', 'error')
        if failed and not actual:
            markers = [i for i in markers if i != len(x) - 1]
        linestyle = LINESTYLES[method]
        if method == 'paper_kr_sdgmres' and len(config['seeds']) > 1:
            linestyle = ((0, (4.5, 2.5)), (0, (2, 1.8)), (0, (5, 2, 1, 2)))[config['seeds'].index(r['seed']) % 3]
        ax.plot(x, y, color=COLORS[method], linestyle='none' if actual else linestyle,
                marker=MARKERS[method], markevery=1 if actual else markers,
                markersize=5 if actual else 4.2, markerfacecolor='white',
                markeredgewidth=1., linewidth=1.35, clip_on=clip_series, zorder=3)
        # A failure mark belongs only at an observed progress step. In particular,
        # an old true-error checkpoint must never be mislabeled as the stop point.
        if not actual and failed and x[-1] <= visible_max:
            ax.plot(x[-1], y[-1], color=COLORS[method], linestyle='none', marker='x',
                    markersize=5.4, markeredgewidth=1.2, clip_on=False, zorder=4)
    if logarithmic:
        reference = config.get('sketch_check_tolerance', config['target']) if metric == 'model_relative_residual' else config['target']
        ax.set_yscale('log')
        ax.axhline(reference, color='#888888', linewidth=1., linestyle=(0, (2.5, 3)), zorder=0)
        # Identical limits for the iteration/time versions, with the target visible.
        positive = observed_values + [reference]
        lower = 10. ** math.floor(math.log10(min(positive))) / 1.8
        upper = 10. ** math.ceil(math.log10(max(positive)) - 1e-12) * 1.6
        ax.set_ylim(lower, upper)
        low_exp, high_exp = math.floor(math.log10(lower)), math.floor(math.log10(upper))
        exponent_step = max(1, math.ceil((high_exp - low_exp) / 5))
        ax.yaxis.set_major_locator(FixedLocator([10. ** e for e in range(high_exp, low_exp - 1, -exponent_step)
                                                if lower < 10. ** e < upper]))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        # The cap is a limit, not a reason to waste the entire range on blank space.
        # Full cap and any cap hits remain explicit in the caption/data contract.
        rank_top = min(config['rank_cap'] * 1.07, max(10, max(observed_values or [1]) * 1.14))
        ax.set_ylim(0, rank_top)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        if rank_top >= config['rank_cap']:
            ax.axhline(config['rank_cap'], color='#888888', linewidth=1., linestyle=(0, (2.5, 3)), zorder=0)
    if xkey == 'algorithm_seconds':
        ax.set_xlim(*TIME_WINDOW_SECONDS)
        ax.set_xticks([0, 250, 500, 750, 1000])
        ax.set_xlabel('Time (s)', labelpad=5)
    else:
        ax.set_xlim(0, max(1, config['maxit']))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.set_xlabel(r'Arnoldi step $j$', labelpad=5)
    ax.tick_params(pad=4)
    labels = {'backward_error': r'Backward error $\eta_D$',
              'model_relative_residual': 'Projected relative residual',
              'basis_rank': r'Maximum TT rank of $v_j$',
              'rank': r'Maximum TT rank of $x_j$'}
    ax.set_ylabel(labels[metric], labelpad=6)
    if not observed_values:
        ax.text(.5, .5, 'Awaiting measurements', transform=ax.transAxes,
                ha='center', va='center', fontsize=9, color='#666666')


def _legend(fig, Line2D, config, actual, y=.97):
    names = dict(LABELS)
    names['tt_dgmres_restarted'] = f'TT-DGMRES({config["restart_length"]})'
    handles = [Line2D([], [], color=COLORS[m], linestyle='none' if actual else LINESTYLES[m],
                      linewidth=1.35, marker=MARKERS[m], markersize=4.2,
                      markeredgewidth=1., markerfacecolor='white', label=names[m]) for m in METHODS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.53, y),
               ncol=2, frameon=False, borderaxespad=0.)
    if len(config['seeds']) > 1:
        handles = [Line2D([], [], color=COLORS['paper_kr_sdgmres'],
                          linestyle=((0, (4.5, 2.5)), (0, (2, 1.8)), (0, (5, 2, 1, 2)))[i % 3],
                          label=f'Seed {seed}') for i, seed in enumerate(config['seeds'])]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.53, y - .06),
                   ncol=min(4, len(handles)), frameon=False, borderaxespad=0.)


def _save(fig, figures, stem, require_matplotlib_panel_alignment, plt):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(figures / (stem + '.alignment.json')),
              overlay_svg=str(figures / (stem + '.alignment.svg')),
              tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    for extension in ('pdf', 'svg'):
        fig.savefig(figures / (stem + '.' + extension))
    fig.savefig(figures / (stem + '.png'), dpi=600)
    # A separate modest-resolution preview fits the notebook and chat display.
    fig.savefig(figures / (stem + '.preview.png'), dpi=300)
    plt.close(fig)


def main(root):
    root = Path(root)
    figures = root / 'figures'
    figures.mkdir(exist_ok=True)
    config, records = load(root)
    project = Path(__file__).resolve().parents[2]
    if (project / 'vendor/figure_qa').is_dir():
        style.SKILL = project / 'vendor/figure_qa'
    rows_export = _export(figures, records)
    single = len(config['sizes']) == 1
    dimensions_mm = (150, 96) if single else (150, 135)
    _write(figures / 'figure_contract.json', dict(
        question='Compare measured accuracy, work and rank growth for the same Neumann Drazin problem.',
        claim='Displays the observations and failed/incomplete runs without asserting a time-to-target advantage.',
        archetype='quantitative grid', backend='Python/matplotlib', dimensions_mm=dimensions_mm,
        journal='SISC/SIAM-inspired; not an official mandatory house-style template',
        official_guidance='https://epubs.siam.org/journal/sisc/instructions-for-authors',
        methods={m: LABELS[m] for m in METHODS},
        evidence_roles=dict(backward_error='actual verified checkpoints',
                            projected_residual='model-specific cheap progress; not actual error',
                            basis_rank='rank growth and storage burden', solution_rank='recovered solution complexity'),
        uncertainty='Each configured seed separately; no statistical inference from a single realization.',
        time_axis=dict(scale='linear', display_window_seconds=TIME_WINDOW_SECONDS, all_values='source_data.csv'),
        selection='All histories exported; actual errors/ranks only at measured checkpoints. No synthetic data, smoothing or timing shifts.',
        rank_axis='Observed range plus headroom; rank cap documented in caption; line displayed only if in range.',
        rank_cap=config['rank_cap'], target=config['target']))
    plt, Line2D, alignment = _configure_style()
    exclusions, generated = [], []
    for stem, metric, xkey, _ in FIGURE_SPECS:
        grid = (1, 1) if single else (2, 2)
        fig, axes = plt.subplots(*grid, figsize=tuple(v / 25.4 for v in dimensions_mm), squeeze=False)
        fig.subplots_adjust(left=.135 if single else .115, right=.965,
                            bottom=.17 if single else .105, top=.86 if single else .83,
                            wspace=.43, hspace=.64)
        if len(config['seeds']) > 1:
            fig.subplots_adjust(top=.79)
        for index, ax in enumerate(axes.flat):
            if index >= len(config['sizes']):
                ax.set_visible(False)
                continue
            n = config['sizes'][index]
            _panel(ax, config, records, n, metric, xkey, stem, exclusions)
            if not single:
                ax.set_title(f'({chr(97 + index)})  $n={n}$', loc='left', pad=8)
        _legend(fig, Line2D, config, metric in ('backward_error', 'rank'), y=.965)
        _save(fig, figures, stem, alignment, plt)
        generated.append(stem)
    # A compact iteration/time pair is the paper-facing view of each scale.
    # Their roles are iteration efficiency and computational cost, respectively.
    for n in config['sizes']:
        for metric, name in (('model_relative_residual', 'convergence'), ('backward_error', 'accuracy')):
            stem = f'siam_{name}_n{n}'
            fig, axes = plt.subplots(1, 2, figsize=(150 / 25.4, 79 / 25.4))
            fig.subplots_adjust(left=.11, right=.97, bottom=.20, top=.74, wspace=.40)
            for index, (ax, xkey) in enumerate(zip(axes, ('iteration', 'algorithm_seconds'))):
                _panel(ax, config, records, n, metric, xkey, stem, exclusions)
                if index:
                    ax.set_ylabel('')
                ax.set_title(f'({chr(97 + index)})', loc='left', pad=8)
                if xkey == 'algorithm_seconds':
                    ax.set_xticks([0, 500, 1000])
            _legend(fig, Line2D, config, metric == 'backward_error', y=.965)
            _save(fig, figures, stem, alignment, plt)
            generated.append(stem)
    case_text = ', '.join(f'{n}^{config["d"]}' for n in config['sizes'])
    statuses = []
    for r in records:
        summary = r['summary']
        verified = [h for h in r['history'] if h.get('actual_error_evaluated', True) and _numeric(h.get('backward_error'))]
        stop = f'{LABELS[r["method"]]} (n={r["n"]}, seed={r["seed"]}): {summary.get("status")}, '
        stop += f'{summary.get("iterations", "pending")} completed Arnoldi steps; '
        seconds = summary.get('algorithm_seconds')
        if _numeric(seconds):
            stop += f'{seconds:.3f} s total measured algorithm time. '
        if verified:
            h = verified[-1]
            stop += f'Last verified solution: j={h["iteration"]}, t={h["algorithm_seconds"]:.3f} s, eta_D={h["backward_error"]:.8g}.'
        statuses.append(stop)
    caption = (
        f'Neumann problem, N={case_text}; no preconditioner; maximum TT rank {config["rank_cap"]}; '
        f'global Arnoldi budget {config["maxit"]}. '
        f'TT-DGMRES({config["restart_length"]}) denotes full TT orthogonalization with that many Arnoldi steps per restart cycle. '
        'KR TT-sDGMRES uses a fixed row-wise Gaussian Khatri-Rao sketch, ell=1 and STTA final recovery, '
        'following the TT-sGMRES implementation path adapted to the Drazin problem. '
        'Black solid/square and blue dashed/circle distinguish the methods in color and grayscale. '
        'Projected relative residuals come from their respective small problems and are not actual backward errors. '
        'The accuracy panels show only independently measured eta_D = ||A(b-Ax)|| / (||A||^2 ||x|| + ||Ab||); '
        'no line is inferred between the sparse true-error samples. The solution-rank panels likewise show measured checkpoints only. '
        'Crosses on progress/rank trajectories mark the last saved progress before a resource or execution failure; '
        'they are not placed on earlier true-error measurements. '
        'The gray horizontal error reference is 1e-8. Each run starts at its recorded zero time; the time axis is linear from 0 to 1000 s. '
        'Setup, orthogonalization, truncation, reconstruction, restart and true checks are timed; common problem construction is excluded. '
        'All observations are retained unchanged in source_data.csv; no smoothing, timing shift or artificial measurements are used. '
        'Rank axes show observed values with headroom; the configured cap is not treated as an observed rank. '
        'Each configured seed is shown separately, with no uncertainty band inferred from one run.\n\n' + '\n'.join(statuses)
    )
    (figures / 'caption.txt').write_text(caption, encoding='utf-8')
    _write(figures / 'figure_manifest.json', dict(
        config=config, records=[dict(n=r['n'], method=r['method'], seed=r['seed'], summary=r['summary']) for r in records],
        time_axis=dict(scale='linear', display_window_seconds=TIME_WINDOW_SECONDS,
                       observations_after_display_window=sum(_numeric(h.get('algorithm_seconds')) and h['algorithm_seconds'] > 1000 for h in rows_export)),
        style='SISC-inspired v2', display_exclusions=exclusions, figure_stems=generated,
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in figures.iterdir()
               if p.suffix in ('.png', '.pdf', '.svg', '.csv') and not any(s in p.name for s in ('audit', 'alignment'))}))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('run_directory')
    main(parser.parse_args().run_directory)
