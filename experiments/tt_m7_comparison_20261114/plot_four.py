"""Render only the archived four-method L4 run after compare_four.py --export.

python -B experiments/tt_m7_comparison_20261114/plot_four.py
"""
import csv
import json
import math
from pathlib import Path

from compare_four import NB, OUT, digest, inspect_notebook
import plot_neumann_time as chart
from matplotlib.ticker import FixedLocator, NullFormatter
from matplotlib.lines import Line2D


def measured():
    raw = NB.read_bytes()
    records = inspect_notebook(raw)
    manifest = json.loads((OUT/'manifest.json').read_text(encoding='utf8'))
    # Later experiments may append new cells. inspect_notebook checks the
    # exact original cell source and every packet checksum before comparison.
    if manifest['records'] != records:
        raise ValueError('Notebook and manifest differ; export the measurements again.')
    data = {k: [] for k in chart.METHODS}
    with (OUT/'trace.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            key = row['method']
            if row['seed'] != ('20261114' if key in chart.WINDOW_METHODS else ''):
                raise ValueError('Wrong seed')
            data[key].append(dict(time=float(row['seconds']), residual=float(row['true_relative_residual']),
                                  kind=row['kind'], step=int(row['step'])))
    for record in records:
        if data[record['method']] != [dict(time=t['seconds'], residual=t['residual'],
                                            kind=t['kind'], step=t['step']) for t in record['trace']]:
            raise ValueError('Trace differs from the verified return packet')
    return data


def detail(ax, data):
    """Linear seconds and the same log residual in the enlarged last segment."""
    subset = {key:data[key][-4:] for key in chart.WINDOW_METHODS}
    t0 = math.floor(min(rows[0]['time'] for rows in subset.values())) - 0.8
    t1 = math.ceil(max(rows[-1]['time'] for rows in subset.values())) + 0.8
    # Stop the main grid before the inset, including its tick labels.
    ax.figure.canvas.draw()
    inv = ax.transAxes.inverted()
    for vertical, grid in [(True,ax.get_xgridlines()), (False,ax.get_ygridlines())]:
        for line in grid:
            if not line.get_visible():
                continue
            xy = inv.transform(line.get_transform().transform(line.get_path().vertices))
            pos = xy[0,0 if vertical else 1]
            if pos < (.532 if vertical else .497) or pos > 1.:
                continue
            line.set_visible(False)
            seg = ([pos,pos],[0,.497]) if vertical else ([0,.532],[pos,pos])
            ax.add_artist(Line2D(*seg, transform=ax.transAxes, color=line.get_color(),
                                 ls=line.get_linestyle(), lw=line.get_linewidth(), zorder=.35))
    zoom = ax.inset_axes([.605, .582, .342, .30])
    zoom.set_yscale('log')
    zoom.set_xlim(t0, t1)
    zoom.set_ylim(7.e-9,1.28e-7)
    zoom.set_xticks(range(math.ceil(t0/2)*2,math.ceil(t1),2))
    zoom.yaxis.set_major_locator(FixedLocator([1.e-8, 1.e-7]))
    zoom.yaxis.set_minor_locator(FixedLocator([2.e-8,5.e-8]))
    zoom.yaxis.set_minor_formatter(NullFormatter())
    zoom.axhline(chart.TOL,color='.4',ls=':',lw=.75)
    for key, rows in subset.items():
        line = ax.lines[list(chart.METHODS).index(key)]
        zoom.plot([r['time'] for r in rows], [r['residual'] for r in rows],
                  color=line.get_color(), marker=line.get_marker(), ls=line.get_linestyle(),
                  markerfacecolor='white', ms=3.1, lw=.95, mew=.75)
    chart.trial_style.axes(zoom)
    zoom.tick_params(axis='both', which='major', labelsize=7.6, length=2.4, pad=2)
    zoom.set_title('TT-sDGMRES variants, final checks (s)',fontsize=7.25,pad=6.)
    return {k:[r['step'] for r in rows] for k,rows in subset.items()}


def render():
    data = measured()
    stem = OUT/'neumann_time'
    with chart.plt.rc_context():
        fig = chart.graph(data, seven=True)
        try:
            ax = fig.axes[0]
            knee = ax.xaxis.get_transform().linthresh
            lines = dict(zip(chart.METHODS,ax.lines))
            if data['tt_dgmres'][-1]['residual'] > chart.TOL:
                for label in ax.get_legend().get_texts():
                    if label.get_text() == 'TT-DGMRES':
                        label.set_text('TT-DGMRES (not converged)')
            # Alternate symbols on the two almost coincident curves.
            for key,steps in zip(chart.WINDOW_METHODS,((10,30,50,70,104),(20,40,60,90,104))):
                marks = [j for j,r in enumerate(data[key],1) if r['step'] in steps]
                if marks and marks[-1] == len(data[key]):
                    lines[key].set_markevery(marks)
            marked = {k:[data[k][i-1]['step'] for i in line.get_markevery()] for k,line in lines.items()}
            inset = detail(ax, data)
            chart.trial_style.save(fig,stem,True,chart)
        finally:
            chart.plt.close(fig)
    path = stem.with_suffix('.qa.json')
    qa = json.loads(path.read_text(encoding='utf8'))
    qa.update(source_data='trace.csv',source_sha256=digest((OUT/'trace.csv').read_bytes()),
              graph_sha256=digest(Path(chart.__file__).read_bytes()),problem_seed=102,solver_seed=20261114,
              dimension=12**7, measured_rows={k:len(v) for k,v in data.items()}, omitted_rows=0,
              time='s, net solve time; mandatory checks included, extra diagnostics excluded',
              residual='norm(A(b-Ax))/norm(Ab) in the original space', tolerance=chart.TOL,
              common_initial_condition=[0.,1.],linear_until_seconds=knee,marked_steps=marked,
              inset_steps=inset,inset_scale='linear seconds, logarithmic residual')
    path.write_text(json.dumps(qa,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print('Figure ready:',stem.name)


if __name__ == '__main__':
    render()
