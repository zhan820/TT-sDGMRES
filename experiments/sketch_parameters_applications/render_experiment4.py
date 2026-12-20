"""Local typesetting of the three fixed-space measurements in experiment 4.

Run python -B render_experiment4.py --results results_L4 --audit.
The 20 maps for each method, dimension and row count are retained. Only
the within-group summaries are plotted. No runtime or data files are edited.
"""
from pathlib import Path
import argparse
import math
import os
import sys
import plot_results as plots
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import trial_plot_style as ts


def collect(rows):
    """Guard against mixing incomplete sweeps, thresholds or TTStack ranks."""
    groups = {}
    for r in rows:
        if r['_experiment_number'] != 4:
            continue
        key = (r['_order'], r['_sketch_name'], r['_sketch_rows'])
        d, method, s = key
        if (r['status'] != 'completed' or r['phase'] != 'embedding' or
                not r['space_independent_of_test_sketch'] or r['space_rank'] != 13 or
                r['N'] != 3**d or r['embedding_threshold'] != .5 or
                (method == 'TTStack' and r['sketch_rank'] != 8)):
            raise ValueError(f'Unexpected fixed-space test at {key}')
        delta = max(abs(r['sigma_min']**2 - 1), abs(r['sigma_max']**2 - 1))
        if (not math.isclose(r['distortion'], delta) or r['embedding_success'] != (delta <= .5)
                or not math.isclose(r['true_to_sketch_ratio'], r['ls_true_relative_residual'] /
                                    r['ls_sketch_residual_in_true_rhs_units'])
                or not math.isclose(r['quasioptimal_ratio'], r['ls_true_relative_residual'] /
                                    r['unsketched_ls_relative_residual'])):
            raise ValueError(f'Inconsistent statistics at {key}')
        groups.setdefault(key, []).append(r)
    expected = {(d, k, s) for d in (3,5,7,9) for k in plots.SKETCHES for s in (32,64,128)}
    if set(groups) != expected or any(sorted(r['seed'] for r in g) != list(range(20))
                                      for g in groups.values()):
        raise ValueError('Expected 24 combinations with seeds 0 through 19.')
    return groups


def curves(plt, groups, metric):
    from matplotlib.ticker import NullLocator
    import numpy as np
    dist = metric == 'distortion'
    ylabel = 'Squared-norm distortion' if dist else 'True / sketched residual norm'
    ticks = [.5,1,2,5,10,20] if dist else [1,2,5,10,20,50]
    lo,hi = (.33,31.) if dist else (.75,70.)
    reference = .5 if dist else 1.
    fig,axes = plt.subplots(2,2,figsize=(7.2,7.4))
    fig.subplots_adjust(left=.101,right=.976,top=.970,bottom=.141,wspace=.275,hspace=.368)
    sizes=(32,64,128)
    for i,(d,ax) in enumerate(zip((3,5,7,9),axes.flat)):
        ts.axes(ax)
        ax.set_yscale('log')
        ax.set_ylim(lo,hi)
        ax.set_yticks(ticks,[f'{v:g}' for v in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlim(-.36,2.36)
        ax.set_xticks(range(3),[str(s) for s in sizes])
        ax.set_xlabel(r'Sketch size $s$')
        ax.set_ylabel(ylabel)
        ax.axhline(reference,ls=':',lw=.75,color='.40',zorder=1)
        for j,method in enumerate(plots.SKETCHES):
            stats=np.array([plots.quantile([r[metric] for r in groups[d,method,s]])
                            for s in sizes])
            lower,mid,upper=stats.T
            if not np.all(np.isfinite(stats) & (stats>lo) & (stats<hi)):
                raise ValueError('Revisit the shared axis limits.')
            # Categorical dodge, with the row counts labelled at group centres.
            x=np.arange(3)+(-.060 if j==0 else .060)
            ax.errorbar(x,mid,yerr=[mid-lower,upper-mid],color=ts.COLORS[i],
                        fmt='x--' if j==0 else '.-', ms=4, mew=.85,lw=.83,
                        capsize=2.9,capthick=.75,elinewidth=.7,zorder=2+j,label=method)
        ts.legend(ax,loc='upper right',fontsize=7.5)
        group='升维对照' if d==3 else '降维'
        ts.caption(ax,i,rf'$d={d},\ N={3**d}$ （{group}）',offset=39)
    note='Dotted line: '+('distortion threshold 0.5' if dist else 'norm ratio 1')
    fig.text(.52,.018,'Median and 10th–90th percentiles over 20 seeds.    '+note+'.',
             ha='center',va='bottom',fontsize=8.25)
    return fig


def pass_table(plt, groups):
    """A single three-rule table keeps all 24 denominators visible."""
    fig,ax=plt.subplots(figsize=(7.2,2.83))
    fig.subplots_adjust(left=.023,right=.977,bottom=.03,top=.974)
    ax.set_xlim(0,100);ax.set_ylim(0,100);ax.axis('off')
    def txt(x,y,val,**kw):
        ax.text(x,y,str(val),ha='center',va='center',**kw)
    def rule(y,left=0,right=100,lw=.72):
        ax.plot([left,right],[y,y],color='black',lw=lw,solid_capstyle='butt')
    txt(50,94.3,'Subspace embedding tests passed out of 20',weight='bold',fontsize=10.5)
    rule(86,lw=1.)
    for x,name in zip([4,14.5,26.5],['Order '+r'$d$',r'$N$','Regime']):
        txt(x,73.2,name,fontsize=9.6)
    for j,method in enumerate(('Row-wise KR',r'TTStack ($R=8$)')):
        cx=50.5+33*j
        txt(cx,79,method,fontsize=9.6)
        rule(73,cx-15.6,cx+15.6,lw=.5)
        for x,s in zip((cx-10.75,cx,cx+10.75),(32,64,128)):
            txt(x,66.3,rf'$s={s}$',fontsize=10.5)
    rule(60)
    for i,d in enumerate((3,5,7,9)):
        y=53.55-11.15*i
        txt(4,y,d,fontsize=9.6)
        txt(14.5,y,f'{3**d:,}',fontsize=9.6)
        txt(26.5,y,r'$s>N$' if d==3 else r'$s<N$',fontsize=9.6)
        for j,method in enumerate(plots.SKETCHES):
            for k,s in enumerate((32,64,128)):
                group=groups[d,method,s]
                passed=sum(r['embedding_success'] for r in group)
                txt(50.5+33*j+(k-1)*10.75,y,f'{passed}/{len(group)}',fontsize=9.6,
                    weight='bold' if passed else 'normal',color=ts.COLORS[i] if passed else 'black')
    rule(48,lw=.42);rule(14,lw=1.)
    txt(50,6.1,'Pass criterion: squared-norm distortion at most 0.5 on the fixed 13-dimensional subspace.',
        fontsize=8.5)
    return fig


def render(folder,rows,plt,audit):
    groups=collect(rows)
    ts.apply(plt)
    names=[]
    for name,metric in [('experiment4_distortion','distortion'),
                        ('experiment4_residual_reliability','true_to_sketch_ratio'),
                        ('experiment4_success',None)]:
        fig=curves(plt,groups,metric) if metric else pass_table(plt,groups)
        ts.save(fig,folder/name,audit,plots)
        plt.close(fig);names.append(name)
    return names


if __name__=='__main__':
    os.environ['PYTHONIOENCODING']='utf-8'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--audit',action='store_true')
    args=parser.parse_args()
    folder=args.results.resolve()
    print(render(folder,plots.load_rows(folder),plots.setup(),args.audit))

