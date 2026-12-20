"""Measured residuals only; SIAM-like serif line plots, no smoothing.

Main panels use the seed chosen in design.json before the run (seed 3).
All five independent KR/STTA seed pairs are retained in the CSV files and
the first-crossing table; a representative trajectory is not a seed average.
"""
import argparse
import csv
import json
import math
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
COLORS=dict(true='#BD3E37',sketch='#2865AD',algorithm='#333333')


def load(path):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,json.JSONDecodeError):return None


def save_figure(fig,path):
    fig.canvas.draw()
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
    fig,axes=plt.subplots(2,2,figsize=(6.8,4.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.975,bottom=.115,top=.84,hspace=.37,wspace=.20)
    datasets=[load(root/f'main_d{d}'/f'seed_{seed}.json') for d in [3,5,7,9]]
    xmax,ylim=common_limits(datasets,['rho_true','rho_sketch_recovered'])
    for label,d,ax,data in zip('abcd',[3,5,7,9],axes.flat,datasets):
        decorate(ax,label,rf'$n=16,\ d={d}$',preset['target'],xmax,ylim)
        if data is None:
            ax.text(.5,.52,'Not started',ha='center',va='center',transform=ax.transAxes,color='.5')
            continue
        checked=[r for r in data['history'] if r.get('rho_true') is not None]
        x=[r['iteration'] for r in checked]
        # Values are actual positive norms; no clipping, invented points or
        # arbitrary offsets are used to improve apparent convergence.
        if any(r['rho_true']<=0 or r['rho_sketch_recovered']<=0 for r in checked):
            raise ValueError('Nonpositive norm on a logarithmic residual axis')
        ax.plot(x,[r['rho_true'] for r in checked],color=COLORS['true'],lw=1.25,label='True residual')
        ax.plot(x,[r['rho_sketch_recovered'] for r in checked],color=COLORS['sketch'],lw=1.15,
                ls=(0,(4,2)),label='Sketched residual')
        if data['status']!='true_target_met':
            status=data['status'].replace('_',' ')
            ax.text(.97,.94,status,ha='right',va='top',transform=ax.transAxes,fontsize=8,color='.4')
    for ax in axes[-1]:ax.set_xlabel('Iteration')
    for ax in axes[:,0]:ax.set_ylabel('Relative transformed residual')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.54,.975),ncol=2,handlelength=2.7,
               columnspacing=2.2)
    save_figure(fig,figures/'residual_reliability')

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
                                    ('rho_sketch_recovered',COLORS['sketch'],'--','Sketched after recovery'),
                                    ('rho_alg',COLORS['algorithm'],':','Algorithm-reported')]:
                rows=[r for r in data['history'] if key in r]
                ax.plot([r['iteration'] for r in rows],[r[key] for r in rows],color=color,ls=ls,lw=1.1,label=text)
            ax.set_xlabel('Iteration')
        axes[0].set_ylabel('Relative transformed residual')
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.54,.99),
                   fontsize=8.5,handlelength=2.5,columnspacing=1.3)
        save_figure(fig,figures/'residual_controls')
    print(json.dumps(dict(measurements=len(all_rows),runs=len(crossings),figures=str(figures))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path,nargs='?',default=Path(__file__).parent/'results')
    main(parser.parse_args().root)
