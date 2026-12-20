"""Render measured Neumann residuals and TT ranks from a local batch.

This module never runs a numerical method. Call with a saved batch directory;
it may also be used while a worker is writing its JSONL history.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neumann_two_local_20261103.plot import _configure_style, _save

METHODS = ('tt_dgmres_restarted', 'paper_kr_sdgmres')
LABEL = {'tt_dgmres_restarted': 'Restarted TT-DGMRES',
         'paper_kr_sdgmres': 'KR TT-sDGMRES'}
COLOR = {'tt_dgmres_restarted': 'black', 'paper_kr_sdgmres': '#2D63A3'}
STYLE = {'tt_dgmres_restarted': '-', 'paper_kr_sdgmres': '--'}
MARKER = {'tt_dgmres_restarted': 's', 'paper_kr_sdgmres': 'o'}


def load_history(folder):
    result = folder / 'result.json'
    if result.exists():
        data = json.loads(result.read_text(encoding='utf-8-sig'))
        return data.get('history', []), data.get('summary', {})
    path = folder / 'history.jsonl'
    if not path.exists():
        return [], {'status': 'pending'}
    rows = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # last line may be in the process of being written
    return rows, {'status': 'running'}


def numeric(v):
    return isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v)


def selected(rows, metric, xkey):
    actual = metric == 'transformed_relative_residual'
    data = []
    for row in rows:
        if actual and not row.get('actual_error_evaluated', False):
            continue
        x, y = row.get(xkey), row.get(metric)
        if not numeric(x) or not numeric(y) or x < 0 or y < 0:
            continue
        if actual and y == 0:  # zero remains in CSV, not representable on log axis
            continue
        if data and x < data[-1][0]:
            raise ValueError('Saved observations are not in chronological order')
        data.append((x, y))
    return data


def plot(run):
    run = Path(run).resolve()
    config = json.loads((run / 'config.json').read_text(encoding='utf-8-sig'))
    if len(config['sizes']) != 1:
        raise ValueError('This plot needs a single Neumann dimension per batch.')
    n, seed = config['sizes'][0], config['seeds'][0]
    records = {m: load_history(run / f'n{n}' / f'{m}_seed{seed}') for m in METHODS}
    out = run / 'figures_true_residual'
    out.mkdir(exist_ok=True)
    plt, Line2D, alignment = _configure_style()
    plt.rcParams.update({'font.size': 10, 'axes.labelsize': 10, 'legend.fontsize': 9})
    specs = [('true_residual_iterations', 'transformed_relative_residual', 'iteration'),
             ('true_residual_time', 'transformed_relative_residual', 'algorithm_seconds'),
             ('basis_rank_iterations', 'basis_rank', 'iteration')]
    for stem, metric, xkey in specs:
        fig, ax = plt.subplots(figsize=(150 / 25.4, 96 / 25.4))
        fig.subplots_adjust(left=.18, right=.965, bottom=.17, top=.83)
        for method in METHODS:
            points = selected(records[method][0], metric, xkey)
            if not points:
                continue
            x, y = zip(*points)
            verified_steps = [r['iteration'] for r in records[method][0]
                              if r.get('actual_error_evaluated', False)
                              and numeric(r.get('transformed_relative_residual'))
                              and r['transformed_relative_residual'] > 0
                              and numeric(r.get(xkey)) and numeric(r.get('iteration'))]
            # Connect consecutive measured steps, but never bridge unchecked
            # steps. This also handles a restart look-ahead without a false point.
            breaks = ([0] + [i for i in range(1, len(x))
                             if verified_steps[i] - verified_steps[i - 1] > 1] + [len(x)]
                      if metric == 'transformed_relative_residual' else [0, len(x)])
            for start, end in zip(breaks, breaks[1:]):
                ax.plot(x[start:end], y[start:end], color=COLOR[method],
                        linestyle=STYLE[method] if end - start > 1 else 'none', linewidth=1.35,
                        marker=MARKER[method], markerfacecolor='white', markeredgewidth=1.,
                        markersize=4.2, markevery=max(1, (end - start) // 8),
                        label=LABEL[method], clip_on=True)
        if metric == 'transformed_relative_residual':
            ax.set_yscale('log')
            ax.set_ylim(1e-8 / 1.8, 1.7)
            ax.axhline(1e-8, color='#888888', linestyle=(0, (2.5, 3)), linewidth=1.)
            ax.set_ylabel(r'Relative residual $\|A(b-Ax_j)\|/\|Ab\|$', labelpad=5)
        else:
            ax.set_ylim(0, max(1, config['rank_cap'] * 1.08))
            ax.axhline(config['rank_cap'], color='#888888', linestyle=(0, (2.5, 3)), linewidth=1.)
            ax.set_ylabel(r'Maximum TT rank of $v_j$', labelpad=6)
        if xkey == 'iteration':
            ax.set_xlim(0, config['maxit'])
            ax.set_xlabel(r'Arnoldi step $j$', labelpad=5)
        else:
            max_time = max((x for m in METHODS for x, _ in selected(records[m][0], metric, xkey)), default=1.)
            ax.set_xlim(0, max(1., max_time * 1.04))
            ax.set_xlabel('Time (s)', labelpad=5)
        handles = [Line2D([], [], color=COLOR[m], linestyle=STYLE[m], marker=MARKER[m],
                          markerfacecolor='white', markeredgewidth=1., markersize=4.2,
                          linewidth=1.35, label=LABEL[m]) for m in METHODS]
        fig.legend(handles=handles, loc='upper center', ncol=2, bbox_to_anchor=(.53, .96), frameon=False)
        _save(fig, out, stem, alignment, plt)
    with (out / 'observations.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        columns = ['method', 'iteration', 'algorithm_seconds', 'actual_error_evaluated',
                   'transformed_relative_residual', 'backward_error', 'basis_rank', 'rank', 'event']
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for method, (rows, _) in records.items():
            for row in rows:
                writer.writerow({'method': method, **{c: row.get(c) for c in columns if c != 'method'}})
    descriptions = []
    for m, (rows, summary) in records.items():
        measurements = selected(rows, 'transformed_relative_residual', 'iteration')
        descriptions.append(f'{LABEL[m]}: status {summary.get("status", "unknown")}; '
                            f'{len(measurements)} verified residual observations; '
                            f'last verified step {measurements[-1][0] if measurements else "none"}; '
                            f'failure {summary.get("failure") or "none reported"}.')
    (out / 'caption.txt').write_text(
        f'Neumann n={n}, d={config["d"]}, no preconditioner; max Arnoldi steps {config["maxit"]}; '
        f'TT rank cap {config["rank_cap"]}. Residual curves contain only independently evaluated '
        '||A(b-Ax_j)||/||Ab|| values; consecutive measured steps are connected and isolated checks '
        'are shown as unconnected markers. Unchecked steps and missing runs '
        'are omitted rather than inferred. Rank curves show recorded basis ranks; initial value is absent '
        'when no basis existed. Both methods include the overhead of the configured per-step residual '
        'verification, and measured time starts at zero. Time may not match a run checking only final '
        'accuracy. Dashed horizontal residual reference is 1e-8; the solver stopping test is backward '
        'error plus the zero-mode criterion, not this relative residual alone. Rank line is the configured '
        'cap. No missing point is fabricated; full data including exact zero are in observations.csv.\n'
        + '\n'.join(descriptions), encoding='utf-8')
    return {'output': str(out), 'methods': descriptions}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory')
    print(json.dumps(plot(parser.parse_args().run_directory), ensure_ascii=False, indent=2))
