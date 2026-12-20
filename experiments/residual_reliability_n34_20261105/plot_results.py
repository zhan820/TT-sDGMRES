"""Measured residuals only; SIAM-like serif line plots, no smoothing.

Main panels use the seed chosen in design.json before the run (seed 3).
All five independent KR/STTA seed pairs are retained in the CSV files and
the first-crossing table; a representative trajectory is not a seed average.
The primary blue curve uses the algorithm's small least-squares numerator,
divided by ||Ab|| to match the true residual's denominator.
The recovered sketch is retained in a separate three-curve diagnostic.
"""
import argparse
import csv
import json
import math
import shutil
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, MaxNLocator

sys.path.insert(0,str(Path(__file__).resolve().parent/'_qa'))
from audit_panel_alignment import require_matplotlib_panel_alignment

matplotlib.rcParams.update({
    'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
    'mathtext.fontset':'stix','font.size':9,'axes.labelsize':10,
    'axes.titlesize':10,'axes.linewidth':.8,'xtick.labelsize':9,'ytick.labelsize':9,
    'legend.fontsize':9,'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,
    'svg.fonttype':'none','xtick.direction':'in','ytick.direction':'in',
    'xtick.top':True,'ytick.right':True,'savefig.dpi':600,
})
COLORS=dict(true='#BD3E37',sketch='#777777',algorithm='#2865AD')


def load(path):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,json.JSONDecodeError):return None


def selected_folder(root,label):
    selection=load(root/'selected_runs.json') or {}
    selected=selection.get(label,label)
    if Path(selected).name!=selected:raise ValueError('Selected run must be a direct results subdirectory')
    return root/selected


def save_figure(fig,path):
    fig.canvas.draw()
    if len(fig.axes)>1:
        require_matplotlib_panel_alignment(fig,json_out=str(path)+'.alignment.json',
            overlay_svg=str(path)+'.alignment.svg',require_panel_labels=True,strict=True)
    for suffix in ('.pdf','.svg','.png'):
        fig.savefig(str(path)+suffix,dpi=600,facecolor='white')
    plt.close(fig)


def decorate(ax,label,title,target,xmax,ylim):
    ax.set_yscale('log')
    ax.set_xlim(0,xmax)
    ax.set_ylim(*ylim)
    ax.set_yticks([1.,1e-2,1e-4,1e-6])
    ax.yaxis.set_minor_locator(LogLocator(base=10,subs=[]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_locator(MaxNLocator(4,integer=True))
    ax.tick_params(which='major',length=3.2,width=.75)
    ax.axhline(target,color='#8C8C8C',lw=.8,ls=(0,(4,3)),zorder=0)
    ax.set_title(title,pad=7)
    ax.annotate(label,xy=(0,1),xycoords='axes fraction',xytext=(-18,7),
                textcoords='offset points',ha='left',va='bottom',weight='bold',fontsize=10)


def common_limits(datasets,keys):
    rows=[r for data in datasets if data is not None for r in data['history']]
    xmax=max((r['iteration'] for r in rows),default=0)
    xmax=max(10,10*math.ceil(1.04*xmax/10))
    values=[r[key] for r in rows for key in keys if key in r]
    if any(not math.isfinite(v) or v<=0 for v in values):
        raise ValueError('Every plotted residual must be finite and positive')
    lower=min(1e-6,10.**math.floor(math.log10(min(values,default=1e-6))))
    upper=max(1.5,1.1*max(values,default=1.))
    return xmax,(lower,upper)


def plot_trajectories(root, figures, preset, include_recovered=False, common_denominator=False, output_name=None):
    seed=preset['representative_seed']
    fig,axes=plt.subplots(2,2,figsize=(6.8,4.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.975,bottom=.115,top=.84,hspace=.37,wspace=.20)
    datasets=[load(selected_folder(root,f'main_d{d}')/f'seed_{seed}.json') for d in preset['dimensions']]
    if common_denominator:
        scaling=load(root/'rhs_normalization.json')
        if scaling is None:raise ValueError('Common denominator requires measured RHS norms')
        factors={(r['d'],r['seed']):r for r in scaling['records']}
        normalized=[]
        for data in datasets:
            if data is None:normalized.append(None);continue
            entry=factors[(data['d'],data['seed'])]
            if entry['n']!=data['n'] or entry['rows']!=data['rows']:
                raise ValueError('RHS normalization data do not match this run')
            history=[]
            for original in data['history']:
                row=dict(original)
                for key in ['rho_alg','rho_sketch_recovered']:
                    if key in row:row[key]*=entry['rhs_norm_ratio']
                history.append(row)
            normalized.append(dict(data,history=history))
        datasets=normalized
        fig.subplots_adjust(top=.79)
        fig.text(.54,.88,rf'Both residuals divided by $\|Ab\|$; representative seed {seed}',
                 ha='center',fontsize=9)
    keys=['rho_true','rho_alg']+(['rho_sketch_recovered'] if include_recovered else [])
    xmax,ylim=common_limits(datasets,keys)
    for label,d,ax,data in zip('abcd',preset['dimensions'],axes.flat,datasets):
        decorate(ax,label,rf'$n={int(data["n"]) if data is not None else int(preset["n"])},\ d={d}$',preset['target'],xmax,ylim)
        if data is None:
            ax.text(.5,.52,'Not started',ha='center',va='center',transform=ax.transAxes,color='.5')
            continue
        specs=[('rho_true','true','-','True residual'),
               ('rho_alg','algorithm','--','Sketched residual' if common_denominator else 'Reported sketched residual')]
        if include_recovered:
            specs.append(('rho_sketch_recovered','sketch',':','Sketched after recovery'))
        for key,color,ls,title in specs:
            rows=[r for r in data['history'] if key in r]
            ax.plot([r['iteration'] for r in rows],[r[key] for r in rows],
                    color=COLORS[color],ls=ls,lw=1.2,label=title,
                    zorder=1 if key=='rho_sketch_recovered' else 3)
        if data['status']!='true_target_met':
            ax.text(.97,.94,data['status'].replace('_',' '),ha='right',va='top',
                    transform=ax.transAxes,fontsize=8,color='.4')
    for ax in axes[-1]:ax.set_xlabel('Iteration')
    for ax in axes[:,0]:ax.set_ylabel(r'Residual / $\|Ab\|$' if common_denominator else 'Relative transformed residual')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',
               bbox_to_anchor=(.54,.975),ncol=3 if include_recovered else 2,
               handlelength=2.4,columnspacing=1.3,fontsize=8.5)
    name=output_name or ('residual_common_normalization' if common_denominator else 'residual_decomposition' if include_recovered else 'residual_reliability')
    save_figure(fig,figures/name)


def dimension_gaps(root, figures, preset):
    """Use all fixed seeds at one common accuracy milestone, not unequal endpoints.

    Ratios are descriptive; five seeds do not establish a general dimension law.
    Missing/not-yet-crossed seeds remain explicit and are never imputed.
    """
    records=[];summary=[]
    scaling=load(root/'rhs_normalization.json')
    factors={} if scaling is None else {(r['d'],r['seed']):r['rhs_norm_ratio'] for r in scaling['records']}
    for d in preset['dimensions']:
        rows=[]
        for seed in preset['seeds']:
            data=load(selected_folder(root,f'main_d{d}')/f'seed_{seed}.json')
            crossing=None if data is None else data.get('first_crossing')
            rec=dict(d=d,seed=seed,status='not_started' if data is None else data['status'],
                     iteration=None,total_gap=None,recovery_gap=None,embedding_gap=None,
                     common_denominator_gap=None,rhs_norm_ratio=factors.get((d,seed)))
            if crossing is not None:
                a,t,s=(crossing[k] for k in ['rho_alg','rho_true','rho_sketch_recovered'])
                if min(a,t,s)<=0 or not all(math.isfinite(v) for v in [a,t,s]):
                    raise ValueError('Invalid first-crossing residual')
                rec.update(iteration=crossing['iteration'],total_gap=t/a,
                           recovery_gap=s/a,embedding_gap=t/s)
                if rec['rhs_norm_ratio'] is not None:
                    rec['common_denominator_gap']=t/a/rec['rhs_norm_ratio']
                rows.append(rec)
            records.append(rec)
        summary.append(dict(d=d,observed=len(rows),expected=len(preset['seeds']),
            medians={key:float(np.median([r[key] for r in rows if r[key] is not None]))
                     if any(r[key] is not None for r in rows) else None
                     for key in ['total_gap','recovery_gap','embedding_gap','common_denominator_gap']}))
    with (root/'dimension_gap_first_crossing.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (root/'dimension_gap_summary.json').write_text(json.dumps(dict(
        milestone='First algorithm-reported relative residual <= target',target=preset['target'],
        statistic='All fixed seeds, with medians; descriptive, not a probability estimate',
        interpretation='Total gap = recovery gap times embedding gap, per run; this identity is not an additive error attribution',
        dimensions=summary),indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,3,figsize=(6.8,3.15),sharex=True)
    fig.subplots_adjust(left=.085,right=.98,bottom=.26,top=.73,wspace=.40)
    specs=[('total_gap',r'$\rho^{\mathrm{true}}/\rho^{\mathrm{alg}}$','Total discrepancy'),
           ('recovery_gap',r'$\rho^{S,\mathrm{rec}}/\rho^{\mathrm{alg}}$','Recovery discrepancy'),
           ('embedding_gap',r'$\rho^{\mathrm{true}}/\rho^{S,\mathrm{rec}}$','Embedding discrepancy')]
    offsets=np.linspace(-.17,.17,len(preset['seeds']))
    for label,ax,(key,ylabel,title) in zip('abc',axes,specs):
        ax.set_yscale('log')
        ax.set_xticks(preset['dimensions'],labels=[f"{r['d']}\n({r['observed']}/{r['expected']})" for r in summary])
        ax.set_xlim(2.4,9.6)
        ax.set_xlabel(r'Dimension $d$');ax.set_ylabel(ylabel);ax.set_title(title,pad=7)
        ax.annotate(label,xy=(0,1),xycoords='axes fraction',xytext=(-18,7),
                    textcoords='offset points',weight='bold',fontsize=10,va='bottom')
        vals=[r[key] for r in records if r[key] is not None]
        lo=min(.7,.85*min(vals,default=1.));hi=max(1.5,1.2*max(vals,default=1.))
        ax.set_ylim(lo,hi);ax.axhline(1.,color='.65',ls=':',lw=.8,zorder=0)
        ticks=[v for v in [.1,.2,.5,1.,2.,5.,10.,20.,50.,100.] if lo<=v<=hi]
        ax.set_yticks(ticks,labels=[f'{v:g}' for v in ticks]);ax.yaxis.set_minor_locator(LogLocator(subs=[]))
        ax.yaxis.set_minor_formatter(NullFormatter())
        for item in summary:
            d=item['d'];group=[r for r in records if r['d']==d and r[key] is not None]
            for r in group:
                ax.plot(d+offsets[preset['seeds'].index(r['seed'])],r[key],'o',
                        ms=3.6,mfc='white',mec=COLORS['algorithm'],mew=.8)
            if group:
                med=item['medians'][key];ax.plot([d-.30,d+.30],[med,med],color='black',lw=1.3)
    fig.text(.53,.94,r'At first reported residual $\leq 10^{-5}$',ha='center',fontsize=10)
    fig.text(.53,.86,'Circles: fixed seeds; bars: medians; counts below dimension ticks',ha='center',fontsize=8)
    save_figure(fig,figures/'dimension_gap')
    if factors:
        plot_common_gap(figures,preset,records,summary)


def plot_common_gap(figures,preset,records,summary):
    """Show the actual five-seed statistic from the user's table, separately
    from the representative-seed residual trajectories.
    """
    fig,ax=plt.subplots(figsize=(5.2,3.2))
    fig.subplots_adjust(left=.13,right=.97,bottom=.19,top=.72)
    values=[r['common_denominator_gap'] for r in records if r['common_denominator_gap'] is not None]
    if any(v<=0 or not math.isfinite(v) for v in values):raise ValueError('Invalid common-denominator gap')
    upper=max(2.,1.23*max(values,default=1.))
    ax.set_xlim(2.4,9.6);ax.set_ylim(min(.85,.9*min(values,default=1.)),upper)
    ax.set_xticks(preset['dimensions']);ax.set_xlabel(r'Dimension $d$')
    ax.set_ylabel('True / sketched residual')
    ax.axhline(1.,color='.65',ls=':',lw=.8,zorder=0)
    offsets=np.linspace(-.16,.16,len(preset['seeds']))
    dx=[];medians=[]
    for item in summary:
        d=item['d'];group=[r for r in records if r['d']==d and r['common_denominator_gap'] is not None]
        for row in group:
            ax.plot(d+offsets[preset['seeds'].index(row['seed'])],row['common_denominator_gap'],
                    'o',ms=4,mfc='white',mec='.55',mew=.8,zorder=2)
        if group:
            median=item['medians']['common_denominator_gap'];dx.append(d);medians.append(median)
            label_y=max(r['common_denominator_gap'] for r in group)+.055*(upper-ax.get_ylim()[0])
            ax.text(d,label_y,rf'${median:.2f}\times$',ha='center',va='bottom',fontsize=9)
    ax.plot(dx,medians,'s-',color=COLORS['algorithm'],ms=4,lw=1.1,zorder=3)
    fig.text(.55,.96,r'Common denominator $\|Ab\|$',ha='center',fontsize=11)
    fig.text(.55,.87,r'At first original reported residual $\leq10^{-5}$',ha='center',fontsize=8.5)
    fig.text(.55,.79,'Open circles: five seeds; blue squares and numbers: medians',ha='center',fontsize=8)
    save_figure(fig,figures/'common_normalization_gap')


def matched_iteration_comparison(root,figures,preset):
    """Compare paired residuals at checkpoints observed in every selected run.

    The last common checkpoint follows data availability, not the largest gap.
    Compute each seed's ratio before taking quantiles. Do not interpolate,
    extrapolate, carry a stopped trajectory forward, or change solver stopping.
    """
    scaling=load(root/'rhs_normalization.json')
    if scaling is None:return
    factors={(r['d'],r['seed']):r for r in scaling['records']}
    runs={};common=None
    for d in preset['dimensions']:
        for seed in preset['seeds']:
            data=load(selected_folder(root,f'main_d{d}')/f'seed_{seed}.json')
            if data is None:return
            factor=factors[(d,seed)]
            if factor['n']!=data['n'] or factor['rows']!=data['rows']:
                raise ValueError('Matched-iteration RHS norm does not match run')
            rows={h['iteration']:h for h in data['history']
                  if 'rho_true' in h and 'rho_alg' in h}
            runs[d,seed]=(rows,factor['rhs_norm_ratio'])
            common=set(rows) if common is None else common.intersection(rows)
    iterations=sorted(common or [])
    if len(iterations)<2:return
    endpoint=iterations[-1];records=[];statistics=[];arrays={}
    for d in preset['dimensions']:
        values=[]
        for seed in preset['seeds']:
            rows,factor=runs[d,seed];trajectory=[]
            for k in iterations:
                true=rows[k]['rho_true'];sketch=rows[k]['rho_alg']*factor
                if min(true,sketch)<=0 or not all(map(math.isfinite,[true,sketch])):
                    raise ValueError('Invalid paired residual at common checkpoint')
                ratio=true/sketch;trajectory.append(ratio)
                records.append(dict(n=preset['n'],d=d,seed=seed,iteration=k,
                    rho_true=true,rho_sketch_common=sketch,ratio=ratio,
                    rhs_norm_ratio=factor))
            values.append(trajectory)
        arrays[d]=np.array(values)
        q25,median,q75=np.quantile(arrays[d],[.25,.5,.75],axis=0)
        statistics.extend(dict(d=d,iteration=k,median=float(median[i]),
            q25=float(q25[i]),q75=float(q75[i]),seed_count=len(preset['seeds']))
            for i,k in enumerate(iterations))
    with (root/'matched_iteration_ratios.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (root/'matched_iteration_summary.json').write_text(json.dumps(dict(
        n=preset['n'],dimensions=preset['dimensions'],seeds=preset['seeds'],
        common_iterations=iterations,comparison_iteration=endpoint,
        selection='Intersection of actual true-residual checkpoints in all selected runs',
        normalization='True and small-least-squares residuals both divided by norm(Ab)',
        ratio='rho_true / (rho_alg * rhs_norm_ratio)',
        uncertainty='Per-dimension median and 25th--75th percentiles of paired seed ratios; not a confidence interval',
        solver_changed=False,statistics=statistics),indent=2),encoding='utf-8')

    fig,axes=plt.subplots(1,2,figsize=(6.8,3.15),sharey=True)
    fig.subplots_adjust(left=.09,right=.975,bottom=.24,top=.78,wspace=.18)
    # Match the current order-scaling and TTStack experiments: red squares,
    # blue triangles, black circles; extend to a fourth series in dark green.
    colors=['#ff0000','#0000ff','#202020','#008000']
    markers=['s','^','o','D'];styles=['-','--','-.',':']
    displayed=[float(v) for a in arrays.values() for v in a[:,-1]]
    displayed.extend(float(v) for a in arrays.values()
                     for v in np.quantile(a,[.25,.75],axis=0).flat)
    upper=max(2.,math.ceil((max(displayed)+.65)*2)/2)
    for label,ax,title in zip('ab',axes,['Matched iterations',rf'At iteration $k={endpoint}$']):
        for spine in ax.spines.values():
            spine.set_color('#333333');spine.set_linewidth(.45)
        ax.tick_params(colors='#aaaaaa',labelcolor='black',width=.45,length=4)
        ax.set_ylim(0,upper);ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))
        ax.axhline(1.,color='.6',ls=(0,(3,3)),lw=.8,zorder=0)
        ax.set_title(title,pad=7)
        ax.annotate(label,xy=(0,1),xycoords='axes fraction',xytext=(-18,7),
                    textcoords='offset points',weight='bold',fontsize=10,va='bottom')
    offsets=np.linspace(-.17,.17,len(preset['seeds']))
    for i,d in enumerate(preset['dimensions']):
        color=colors[i%len(colors)];q25,median,q75=np.quantile(arrays[d],[.25,.5,.75],axis=0)
        axes[0].fill_between(iterations,q25,q75,color=color,alpha=.12,linewidth=0)
        axes[0].plot(iterations,median,color=color,lw=.9,ls=styles[i%4],
            marker=markers[i%4],ms=3.6,markevery=3,mfc=color,mew=.45,label=rf'$d={d}$')
        for offset,value in zip(offsets,arrays[d][:,-1]):
            axes[1].plot(d+offset,value,marker=markers[i%4],linestyle='none',
                         mfc=color,mec=color,mew=.45,ms=4,zorder=3)
        axes[1].plot([d-.33,d+.33],[median[-1],median[-1]],color=color,lw=1.7,zorder=4)
        axes[1].text(d,max(arrays[d][:,-1])+.20,rf'${median[-1]:.2f}\times$',
                     ha='center',va='bottom',fontsize=9)
    axes[0].set_xlim(iterations[0],endpoint)
    axes[0].set_xticks(sorted(set([iterations[0],
        *[k for k in range(20,endpoint,20) if endpoint-k>=.14*endpoint],endpoint])))
    axes[0].set_xlabel(r'Iteration $k$');axes[0].set_ylabel('True / sketched residual')
    dims=preset['dimensions'];axes[1].set_xlim(min(dims)-.7,max(dims)+.7)
    axes[1].set_xticks(dims);axes[1].set_xlabel(r'Dimension $d$')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=len(dims),
               bbox_to_anchor=(.54,.995),columnspacing=1.9,handlelength=2.4)
    fig.text(.53,.065,'Lines: medians; bands: interquartile ranges. Right: all five seeds and medians.',
             ha='center',fontsize=8)
    save_figure(fig,figures/'matched_iteration_gap')


def main(root):
    design=load(root/'design.json')
    if design is None:raise FileNotFoundError('No experiment design.json')
    preset=design['preset']; seed=preset['representative_seed']
    figures=root/'figures';figures.mkdir(exist_ok=True)
    all_rows=[];crossings=[]
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not (folder/'config.json').exists():continue
        for file in sorted(folder.glob('seed_*.json')):
            data=load(file)
            if data is None:continue
            base={k:data[k] for k in ('label','n','d','seed','rows','round_eps','target','status')}
            base['selected_for_dimension_plot']=(folder==selected_folder(root,f"main_d{data['d']}"))
            all_rows.extend(dict(base,**row) for row in data['history'])
            crossing=data['first_crossing']
            crossings.append(dict(base,first_alg_crossing=None if crossing is None else crossing['iteration'],
                rho_alg=None if crossing is None else crossing['rho_alg'],
                rho_sketch_recovered=None if crossing is None else crossing['rho_sketch_recovered'],
                rho_true=None if crossing is None else crossing['rho_true'],
                false_stop=None if crossing is None else crossing['false_stop'],
                final_iteration=data['history'][-1]['iteration'],
                last_checked_true=next((r['rho_true'] for r in reversed(data['history']) if 'rho_true' in r),None)))
    for filename,rows in [('all_measurements.csv',all_rows),('first_crossing.csv',crossings)]:
        if not rows:continue
        fields=list(dict.fromkeys(key for row in rows for key in row))
        with (root/filename).open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    plot_trajectories(root,figures,preset,output_name='residual_original_normalization')
    plot_trajectories(root,figures,preset,include_recovered=True)
    if (root/'rhs_normalization.json').exists():
        plot_trajectories(root,figures,preset,common_denominator=True)
        # User-selected primary display; byte-identical aliases avoid drawing
        # duplicate data with subtly different settings. Preserve the old definition.
        for suffix in ['.pdf','.svg','.png','.alignment.json','.alignment.svg']:
            shutil.copy2(figures/('residual_common_normalization'+suffix),
                         figures/('residual_reliability'+suffix))
        (figures/'display_definition.json').write_text(json.dumps(dict(
            primary='residual_reliability',normalization='Both use norm(Ab)',
            true='norm(Ab-A^2*xhat)/norm(Ab)',
            sketch='norm(W*y-SAb)/norm(Ab)',
            original_definition='residual_original_normalization',
            ratio_statistic='Five-seed median at first ORIGINAL reported criterion <= target',
            solver_changed=False),indent=2),encoding='utf-8')
    else:
        plot_trajectories(root,figures,preset)
    dimension_gaps(root,figures,preset)
    matched_iteration_comparison(root,figures,preset)

    panels=[('main_d5','400 rows, rounding $10^{-5}$'),
            ('control_rows800','800 rows, rounding $10^{-5}$'),
            ('control_round1e7','400 rows, rounding $10^{-7}$')]
    if all((root/folder/f'seed_{seed}.json').exists() for folder,_ in panels):
        fig,axes=plt.subplots(1,3,figsize=(6.8,2.6),sharex=True,sharey=True)
        fig.subplots_adjust(left=.095,right=.975,bottom=.22,top=.72,wspace=.21)
        datasets=[load(root/folder/f'seed_{seed}.json') for folder,_ in panels]
        xmax,ylim=common_limits(datasets,['rho_true','rho_sketch_recovered','rho_alg'])
        for label,ax,(folder,title),data in zip('abc',axes,panels,datasets):
            decorate(ax,label,title,preset['target'],xmax,ylim)
            for key,color,ls,text in [('rho_true',COLORS['true'],'-','True'),
                                    ('rho_alg',COLORS['algorithm'],'--','Algorithm-reported'),
                                    ('rho_sketch_recovered',COLORS['sketch'],':','Sketched after recovery')]:
                rows=[r for r in data['history'] if key in r]
                ax.plot([r['iteration'] for r in rows],[r[key] for r in rows],color=color,ls=ls,lw=1.1,label=text)
            if data['status']!='true_target_met':
                ax.text(.97,.94,data['status'].replace('_',' '),ha='right',va='top',
                        transform=ax.transAxes,fontsize=7.5,color='.4')
            ax.set_xlabel('Iteration')
        axes[0].set_ylabel('Relative transformed residual')
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.54,.99),
                   fontsize=8.5,handlelength=2.5,columnspacing=1.3)
        save_figure(fig,figures/'residual_controls')
    print(json.dumps(dict(measurements=len(all_rows),runs=len(crossings),figures=str(figures))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path,nargs='?',default=Path(__file__).parent/'results')
    main(parser.parse_args().root)
