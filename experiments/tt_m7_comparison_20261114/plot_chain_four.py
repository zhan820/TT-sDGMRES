"""Plot the four solvers' measured residuals on both chains.

Use --fresh for the eight new runs on a single H100 or L4.  The default
and --shared modes retain the earlier A100 and common-direction plots.
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path

from plot_chains import (CASES, STYLE, TOL, chart, digest, LogLocator, MaxNLocator,
                         NullFormatter)

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'output' / 'experiments' / HERE.name / 'chains_four_A100'
FRESH = OUT.parent / 'chains_four'
GPU = 'NVIDIA A100-SXM4-80GB'


def measured(folder, *, fresh=False):
    data = {(case, method): [] for case in CASES for method in STYLE}
    summary = {}
    gpu = None
    for name in ('summary.csv', 'trace.csv'):
        with (folder / name).open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                key = row['case'], row['method']
                if key not in data:
                    raise ValueError(f'Unexpected run in {name}: {key}')
                if name == 'summary.csv':
                    if gpu is None:
                        gpu = row['gpu']
                        if fresh:
                            if not re.search(r'\b(?:H100|L4)\b', gpu):
                                raise ValueError(f'Expected H100 or L4, found {gpu!r}')
                        elif gpu != GPU:
                            raise ValueError(f'Expected {GPU}, found {gpu!r}')
                    if key in summary or row['gpu'] != gpu:
                        raise ValueError(f'Duplicate measurement or wrong GPU for {key}')
                    summary[key] = row
                else:
                    if row.get('gpu',gpu) != gpu:
                        raise ValueError(f'Sample hardware disagrees with summary for {key}')
                    data[key].append(dict(directions=int(row['directions']),
                                          seconds=float(row['seconds']),
                                          residual=float(row['residual']), kind=row['kind']))
    for key, points in data.items():
        if len(points) < 2 or key not in summary:
            raise ValueError(f'Incomplete measurements for {key}')
        first, end, s = points[0], points[-1], summary[key]
        if first['directions'] != 0 or first['residual'] != 1.:
            raise ValueError(f'Check the zero iterate for {key}')
        if not all(0 <= p['seconds'] < math.inf and 0 < p['residual'] < math.inf for p in points):
            raise ValueError(f'Nonphysical sample for {key}')
        if any(u['seconds'] > v['seconds'] or u['directions'] > v['directions']
               for u, v in zip(points, points[1:])):
            raise ValueError(f'Unordered samples for {key}')
        if (not 0 < end['directions'] <= int(s['directions']) <= 300
                or not 0 < end['seconds'] <= float(s['online']) + .001
                or not math.isclose(end['residual'], float(s['residual']), rel_tol=1.e-7)
                or (s['status'] == 'converged' and end['residual'] > TOL)):
            raise ValueError(f'Check the last measurement for {key}')
    return data, summary


def markers(ax, lines):
    """Pick real samples by printed arc length, reserving all measured endpoints."""
    positions = {m: ax.transData.transform(line.get_xydata()) for m, line in lines.items()}
    gap = 8. * ax.figure.dpi / 72.
    used = [xy[-1] for xy in positions.values()] + [positions['dgmres'][0]]
    result = {}
    for method, xy in positions.items():
        length = [0.]
        for a, b in zip(xy, xy[1:]):
            length.append(length[-1] + math.dist(a, b))
        chosen = [len(xy)-1]
        offset = {'dgmres': 0., 'fast_dgmres': .10, 'sdgmres': .05, 'tt_sdgmres': .15}[method]
        for target in (.08, .29, .50, .71):
            # Position 0 denotes the common origin, 1 the first recorded check.
            for j in sorted(range(2, len(xy)-1),
                            key=lambda i: abs(length[i] / length[-1] - target - offset)):
                if abs(length[j] / length[-1] - target - offset) > .12:
                    break
                if all(math.dist(xy[j], p) > gap for p in used):
                    chosen.append(j)
                    used.append(xy[j])
                    break
        result[method] = sorted(chosen)
        lines[method].set_markevery(result[method])
    return result


def early_view(ax, lines):
    """Magnify early measured checks only if their times are compressed on the main axes."""
    ends = sorted(line.get_xdata()[-1] for line in lines.values())
    if ends[-1] < 7. * ends[0]:
        return None
    # Stop before the largest gap between a group of fast runs and the rest.
    cut = max(range(3), key=lambda i: ends[i+1] / ends[i])
    bound = min(.43 * ends[-1], max(1.15 * ends[cut], 1.5 * ends[0]))
    bound=math.ceil(bound/10)*10
    transform = ax.transAxes.inverted()
    visible, segments = [], []
    for line in lines.values():
        xy = transform.transform(ax.transData.transform(line.get_xydata()))
        segments.extend(zip(xy, xy[1:]))
        for x,y in line.get_xydata():
            visible.append(y)
            if x>bound:
                break
    if len(visible) < 12:
        return None
    # Require clear space for the inlay, including its ticks and axis title.
    # A high residual plateau may leave the middle of the log axis free.
    boxes = [(.50,.575,.445,.342),(.435,.265,.505,.265),(.47,.262,.47,.232)]
    def clear(box):
        l,b,w,h=box
        for a,z in segments:
            if max(a[0],z[0]) < l-.115 or min(a[0],z[0]) > l+w+.025:
                continue
            if min(a[1],z[1]) <= b+h+.079 and max(a[1],z[1]) >= b-.088:
                return False
        return True
    box=next((b for b in boxes if clear(b)),None)
    if box is None:
        return None
    zoom = ax.inset_axes(box)
    zoom.set_yscale('log')
    zoom.set_xlim(0, bound)
    zoom.set_ylim(min(visible)*.67, max(visible)*1.4)
    for method, line in lines.items():
        # The inset clips the very same polyline at its frame, with no resampling.
        x, y = line.get_data()
        zoom.plot(x, y, color=line.get_color(), ls=STYLE[method][2], lw=.82,
                  zorder=line.get_zorder())
        if x[-1] <= bound:
            zoom.plot(x[-1], y[-1], marker=line.get_marker(), color=line.get_color(),
                      mfc=line.get_markerfacecolor(), ms=.84*line.get_markersize(),
                      mew=.65, zorder=4)
    zoom.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    zoom.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
    zoom.yaxis.set_minor_locator(chart.plt.NullLocator())
    zoom.tick_params(labelsize=7.35, length=1.8, pad=1.5, width=.5)
    for edge in zoom.spines.values():
        edge.set_linewidth(.5)
    zoom.grid(False, which='both')
    zoom.set_title('First %g s' % bound, fontsize=7.2, pad=3.)
    return [0., float(bound)]


def render_one(folder, data, summary, axis, label, name):
    stem = folder / name
    plt, trial_style = chart.plt, chart.trial_style
    panels, legend = {}, {}
    with plt.rc_context():
        trial_style.apply(plt)
        plt.rcParams['path.simplify'] = False
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.95))
        try:
            fig.subplots_adjust(left=.094, bottom=.213, right=.977, top=.82, wspace=.235)
            for index, (case, title) in enumerate(CASES.items()):
                ax = axes[index]
                ax.set(yscale='log', xlabel=label)
                if index == 0:
                    ax.set_ylabel('True relative transformed residual')
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=axis == 'directions',
                                                       steps=[1, 2, 2.5, 5, 10]))
                ax.yaxis.set_major_locator(LogLocator(base=10, numticks=13))
                ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5), numticks=13))
                ax.yaxis.set_minor_formatter(NullFormatter())
                lines = {}
                for method, (entry, color, dash, marker) in STYLE.items():
                    rows = data[case, method]
                    x = [0., *[r[axis] for r in rows]]
                    y = [1., *[r['residual'] for r in rows]]
                    # Dashed MGS remains visible on top of the solid optimized path.
                    line, = ax.plot(x, y, color=color, ls=dash,
                                    lw=1.12 if method == 'fast_dgmres' else 1.,
                                    marker=marker, ms=5.3 if marker == '.' else 3.65, mew=.8,
                                    mfc=color if marker == '.' else 'white', markevery=[],
                                    zorder=3 if method in ('dgmres', 'sdgmres') else 2)
                    lines[method] = line
                    legend.setdefault(entry, line)
                ax.plot(0., 1., 'o', ms=3.5, mew=0, clip_on=False, color='black', zorder=5)
                show_tol = min(float(min(line.get_ydata())) for line in lines.values()) <= 5*TOL
                if show_tol:
                    tol = ax.axhline(TOL, color='.4', ls=':', lw=.85, zorder=1.6)
                    legend.setdefault(r'Tolerance $10^{-8}$', tol)
                xmax = max(line.get_xdata()[-1] for line in lines.values())
                ax.set_xlim(0, 1.047 * xmax)
                ax.margins(y=.055)
                trial_style.axes(ax)
                indices = markers(ax, lines)
                inset = early_view(ax, lines) if axis == 'seconds' else None
                if inset:
                    ax.grid(False, which='both')
                trial_style.caption(ax, index, title, offset=42)
                info = {}
                for method, ids in indices.items():
                    rows, s = data[case, method], summary[case, method]
                    info[method] = dict(samples=len(rows), status=s['status'], last_check=rows[-1],
                                        online_seconds=float(s['online']),
                                        marked_directions=[rows[i-1]['directions'] for i in ids])
                panels[case] = dict(methods=info, tolerance_drawn=show_tol, inset_seconds=inset,
                                    x_limits=list(ax.get_xlim()), y_limits=list(ax.get_ylim()))
            fig.legend(list(legend.values()), list(legend), frameon=False, fontsize=7.7,
                       loc='upper center', bbox_to_anchor=(.535, .98), borderaxespad=.15,
                       ncol=3 if len(legend) > 4 else 2, handlelength=2.7, columnspacing=1.6)
            trial_style.save(fig, stem, True, chart)
        finally:
            plt.close(fig)
    report = stem.with_suffix('.qa.json')
    qa = json.loads(report.read_text(encoding='utf8'))
    qa.update(source_data='trace.csv', source_sha256=digest(folder / 'trace.csv'),
              summary_sha256=digest(folder / 'summary.csv'),
              gpu=next(iter(summary.values()))['gpu'], tolerance=TOL,
              panels=panels, common_initial_condition=[0., 1.], omitted_rows=0, x_axis=axis,
              residual='Measured true relative transformed residual in the original space.')
    report.write_text(json.dumps(qa, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    print('Figure ready:', stem)


def render(folder=OUT, *, fresh=False):
    traces, summary = measured(folder, fresh=fresh)
    render_one(folder, traces, summary, 'seconds', 'Cumulative solve time (s)', 'chains_time')
    render_one(folder, traces, summary, 'directions', 'Correction directions', 'chains_directions')


def shared_archive():
    """Compare only the common directions. Never combine timings across devices."""
    from chains_four_a100 import old, tt_records, NB, ceiling
    raw = NB.read_bytes()
    rows = [r for r in old.inspect(raw) if r['method']!='tt_sdgmres'] + tt_records(raw)
    assert len(rows) == 8
    for case in CASES:
        group = [r for r in rows if r['case']==case]
        assert {r['method'] for r in group} == set(STYLE)
        assert all(r['problem']==group[0]['problem'] and r['env']['dtype']=='torch.float64'
                   for r in group)
    folder = OUT.parent / 'chains_common'
    samples = {}
    fields = ('case','method','gpu','directions','residual','kind','source_cell')
    values = []
    for r in rows:
        method = r['method']
        case = r['case']
        tt = method=='tt_sdgmres'
        cell = (ceiling.main.CELL if case=='markov' else ceiling.CELL) if tt else old.CELL
        gpu = r['env']['gpu']
        assert gpu == (GPU if tt else 'NVIDIA L4')
        at = 0
        rec = []
        for t in r['trace']:
            n = at+t['correction_dim'] if 'cycles' in r else t['step']
            if t['kind']=='solver_check':
                at = n
            if n>160:
                break
            assert n==10*len(rec) and 0 < t['residual'] < math.inf
            rec.append((n,t['residual']))
            values.append((case,method,gpu,n,t['residual'],t['kind'],cell))
        assert rec[0]==(0,1.) and rec[-1][0]==160 and len(rec)==17
        samples[case,method] = rec
        print(case,method,rec[-1])
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'trace.csv').open('w',encoding='utf-8-sig',newline='') as fd:
        w=csv.writer(fd)
        w.writerow(fields)
        w.writerows(values)
    stem = folder / 'chains_directions'
    plt, trial_style = chart.plt, chart.trial_style
    with plt.rc_context():
        trial_style.apply(plt)
        plt.rcParams['path.simplify'] = False
        fig, axes = plt.subplots(1,2,figsize=(7.65,3.98))
        fig.subplots_adjust(left=.095, bottom=.212, right=.979, top=.818, wspace=.232)
        labels={}
        for j,(case,title) in enumerate(CASES.items()):
            ax=axes[j]
            ax.set(yscale='log', xlabel='Correction directions',xlim=(0,166))
            if j==0:
                ax.set_ylabel('True relative transformed residual')
            ax.set_xticks([0,40,80,120,160])
            ax.yaxis.set_major_locator(LogLocator(base=10,numticks=11))
            ax.yaxis.set_minor_locator(LogLocator(base=10,subs=(2,5),numticks=11))
            ax.yaxis.set_minor_formatter(NullFormatter())
            for i,(m,(label,color,dash,marker)) in enumerate(STYLE.items()):
                x,y=zip(*samples[case,m])
                lbl=label+('  [A100]' if m=='tt_sdgmres' else '  [L4]')
                is_top = m in ('dgmres','sdgmres')
                indices=([2,6,10,14],[4,8,12,16],[1,5,9,13,16],[3,7,11,15,16])[i]
                line,=ax.plot(x,y,color=color,ls=dash,lw=1.03 if is_top else 1.32,
                         marker=marker,ms=5.8 if marker=='.' else 3.7,mew=.83,
                         mfc=color if marker=='.' else 'white', markevery=indices,
                         zorder=3 if is_top else 2)
                labels[lbl]=line
            ax.plot(0.,1.,'o',color='.14',clip_on=False,ms=3.6,mew=0,zorder=5)
            ax.margins(y=.065)
            trial_style.axes(ax)
            trial_style.caption(ax,j,title,offset=42)
        fig.legend(list(labels.values()),list(labels),loc='upper center',bbox_to_anchor=(.53,.985),
                   frameon=False,fontsize=8.15,ncol=2,handlelength=3,columnspacing=2.)
        trial_style.save(fig,stem,True,chart)
        plt.close(fig)
    report=stem.with_suffix('.qa.json')
    qa=json.loads(report.read_text(encoding='utf8'))
    qa.update(source_data='trace.csv', source_sha256=digest(folder/'trace.csv'),
              archive_sha256=digest(NB), display='Common recorded directions only, no time comparison',
              gpu_by_method={r['method']:r['env']['gpu'] for r in rows},
              samples=len(values),directions=[0,160],common_initial_condition=[0.,1.])
    report.write_text(json.dumps(qa,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--shared', action='store_true', help='Archived common directions, without times')
    mode.add_argument('--fresh', action='store_true', help='New single-GPU H100 or L4 runs')
    args = parser.parse_args()
    if args.shared:
        shared_archive()
    elif args.fresh:
        render(FRESH, fresh=True)
    else:
        render()
