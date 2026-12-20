"""SISC-style diagnostics from measured checkpoints; never executes a solver.

Usage: python experiments/neumann_two_local_20261103/plot_true_residual.py
The blue experiment measures true transformed residual each iteration after
STTA recovery; the black historical run reports only sparse true checkpoints.
"""
from pathlib import Path
import csv
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neumann_two_local_20261103.plot import _configure_style, _save

OLD = ROOT / 'local_neumann/runs/local_neumann_20261103_175523_ca3c32/n108/tt_dgmres_restarted_seed3/result.json'
BLUE = ROOT / 'local_neumann/runs/true_residual_blue_n108/blue/history.jsonl'
OUT = BLUE.parent.parent / 'figures'


def read_blue():
    result = []
    for line in BLUE.read_text(encoding='utf-8').splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            # May observe an incomplete last write during an ongoing experiment.
            continue
    return result


def series(records, key, actual=False):
    selected = [r for r in records if (not actual or r.get('actual_error_evaluated', False))
                and isinstance(r.get(key), (int, float)) and math.isfinite(r[key])
                and r[key] > 0 and isinstance(r.get('iteration'), int)]
    if any(a['iteration'] > b['iteration'] for a, b in zip(selected, selected[1:])):
        raise ValueError('Iteration order must be nondecreasing.')
    return [r['iteration'] for r in selected], [r[key] for r in selected]


def plot():
    OUT.mkdir(parents=True, exist_ok=True)
    black = json.loads(OLD.read_text(encoding='utf-8-sig'))
    bh = black['history']
    blue = read_blue()
    if not blue:
        raise ValueError('No blue measurements have been saved yet.')
    plt, _, alignment = _configure_style()
    plt.rcParams.update({'font.size': 10, 'axes.labelsize': 10, 'legend.fontsize': 9})
    xb, yb = series(bh, 'model_relative_residual')
    xbv, ybv = series(bh, 'transformed_relative_residual', actual=True)
    xu, yu = series(blue, 'transformed_relative_residual', actual=True)
    xs, ys = series(blue, 'model_relative_residual')
    if not xu:
        raise ValueError('No independently verified blue transformed residuals.')
    kwargs = dict(figsize=(150/25.4, 96/25.4))
    fig, ax = plt.subplots(**kwargs)
    fig.subplots_adjust(left=.17, right=.965, bottom=.17, top=.82)
    ax.plot(xb, yb, color='black', linestyle='--', linewidth=1.35, label='TT-DGMRES: projected estimate')
    ax.plot(xbv, ybv, color='black', linestyle='none', marker='s', markersize=5,
            markerfacecolor='white', markeredgewidth=1., clip_on=False, label='TT-DGMRES: verified')
    ax.plot(xu, yu, color='#2D63A3', linestyle='-', linewidth=1.35, marker='o',
            markevery=max(1, len(xu)//7), markersize=4.2, markeredgewidth=1.,
            markerfacecolor='white', clip_on=False, label='KR TT-sDGMRES: verified')
    if black['summary']['status'] == 'resource_limit':
        ax.plot(xb[-1], yb[-1], color='black', linestyle='none', marker='x',
                markersize=6, markeredgewidth=1.2)
    ax.set_yscale('log')
    ax.set_ylim(1e-8/1.8, 1.7)
    ax.set_xlim(0, 50)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xlabel(r'Arnoldi step $j$', labelpad=5)
    ax.set_ylabel(r'Relative residual $\|A(b-Ax_j)\|/\|Ab\|$', labelpad=6)
    ax.axhline(1e-8, color='#888888', linestyle=(0,(2.5,3)), linewidth=1.)
    fig.legend(loc='upper center', ncol=2, bbox_to_anchor=(.53,.985), frameon=False, fontsize=8.7)
    _save(fig, OUT, 'true_transformed_residual_iterations', alignment, plt)
    fig, ax = plt.subplots(**kwargs)
    fig.subplots_adjust(left=.17, right=.965, bottom=.17, top=.84)
    ax.plot(xs, ys, color='black', linestyle='--', linewidth=1.35,
            label='KR: sketched residual')
    ax.plot(xu, yu, color='#2D63A3', linestyle='-', linewidth=1.35,
            marker='o', markevery=max(1,len(xu)//7), markersize=4.2,
            markeredgewidth=1., markerfacecolor='white', clip_on=False, label='KR: verified residual')
    ax.set_yscale('log')
    ax.set_ylim(1e-8/1.8, 1.7)
    ax.set_xlim(0, 50)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xlabel(r'Arnoldi step $j$', labelpad=5)
    ax.set_ylabel('Relative residual', labelpad=6)
    ax.axhline(1e-8, color='#888888', linestyle=(0,(2.5,3)), linewidth=1.)
    fig.legend(loc='upper center', ncol=2, bbox_to_anchor=(.53,.965), frameon=False)
    _save(fig, OUT, 'kr_true_vs_sketched_residual', alignment, plt)
    with (OUT/'true_residual_data.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'iteration', 'algorithm_seconds', 'verified_transformed_relative_residual',
                    'model_relative_residual', 'actual_error_evaluated'])
        for method, hist in [('TT-DGMRES', bh), ('KR TT-sDGMRES', blue)]:
            for row in hist:
                w.writerow([method, row.get('iteration'), row.get('algorithm_seconds'),
                            row.get('transformed_relative_residual') if row.get('actual_error_evaluated') else '',
                            row.get('model_relative_residual'), row.get('actual_error_evaluated')])
    (OUT/'caption.txt').write_text(
        'Neumann problem, n=108, d=5, unpreconditioned. Blue solid/circle: independently '
        'evaluated ||A(b-Ax_j)||/||Ab|| after recovering x_j by STTA at each recorded step. '
        'Black dashed: Hessenberg-product estimate of this quantity for restarted TT-DGMRES; '
        'black squares: independently evaluated true values; cross: resource-limited stop. '
        'The target 1e-8 is shown for reference and is not the backward-error stopping metric. '
        'The blue sketched residual is ||SAb-SA^2V_jy_j||/||SAb|| and thus has a different '
        'denominator and uses the pre-recovery combination. Per-step blue true evaluation adds '
        'solution recoveries and residual evaluations; do not compare its measured running time '
        'with the older black run as a fair solver speed test. No numerical values were '
        'fabricated, interpolated, or moved to a different iteration.\n', encoding='utf-8')
    return dict(blue_steps=len(xu), blue_latest=xu[-1], blue_latest_residual=yu[-1],
                black_verified_steps=xbv, black_last_step=xb[-1], output=str(OUT))


if __name__ == '__main__':
    print(json.dumps(plot(), ensure_ascii=False, indent=2))
