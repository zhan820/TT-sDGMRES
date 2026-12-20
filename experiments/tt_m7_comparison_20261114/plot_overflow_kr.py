"""Plot measured residuals of the single KR run. Run after overflow_kr.py --export."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

out=Path(__file__).resolve().parents[2]/'output'/'experiments'/'tt_m7_comparison_20261114'/'overflow_kr_12pow7'
with (out/'trace.csv').open(encoding='utf-8-sig') as stream:
    rows=list(csv.DictReader(stream))
def values(key):
    return [float(t[key]) for t in rows]

plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
    'mathtext.fontset':'stix','font.size':11,'pdf.fonttype':42,'axes.linewidth':.85,
    'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True})
fig,axs=plt.subplots(1,2,sharey=True,figsize=(7.55,3.22))
fig.subplots_adjust(left=.096,right=.98,bottom=.19,top=.813,wspace=.085)
for ax,key,label,ticks in zip(axs,('step','seconds'),('Iteration','Net solve time (s)'),
                              ([0,50,100,150,200,250,300],[0,20,40,60,80,100])):
    x=values(key)
    ax.set_yscale('log')
    ax.plot(x,values('residual'),color='black',lw=1.35,marker='o',mfc='white',ms=4.3,
            mew=1.,markevery=3,label='True transformed residual',zorder=3)
    ax.plot(x,values('sketch_residual'),color='.32',lw=1.35,dashes=(4,2),marker='s',
            mfc='.32',ms=3,markevery=(2,3),label='KR sketch residual')
    ax.set(xlim=(-.018*ticks[-1],ticks[-1]*1.022),xticks=ticks,ylim=(1.e-3,1.25),xlabel=label)
    ax.yaxis.set_minor_locator(LogLocator(base=10,subs=(.2,.4,.6,.8)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(which='both',pad=4)
axs[0].set_ylabel('Relative residual')
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,
           bbox_to_anchor=(.53,1.005),handlelength=2.8,columnspacing=2.)
for ext in ('pdf','png'):
    fig.savefig(out/('convergence.'+ext),dpi=190)
plt.close(fig)
