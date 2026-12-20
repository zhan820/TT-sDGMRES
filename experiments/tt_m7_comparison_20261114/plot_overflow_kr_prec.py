"""Compare recorded true transformed residuals for a single matched KR seed.
Run after exporting the preconditioned notebook with overflow_kr_prec.py.
"""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

root=Path(__file__).resolve().parents[2]/'output'/'experiments'/'tt_m7_comparison_20261114'
out=root/'overflow_kr_preconditioned_12pow7'
old,new=[json.loads((folder/'record.json').read_text(encoding='utf8'))
         for folder in (root/'overflow_kr_12pow7',out)]
assert new['preconditioner']=='three_term_right_exp_sum'
assert new['config']==old['config'] and new['window']==old['window']==1
assert new['sketch']==old['sketch']=='gaussian_rowwise_kr'
for key in ['operator_hash','rhs_hash']:
    assert old['problem'][key]==new['problem'][key]
assert old['env']['dtype']==new['env']['dtype']=='torch.float64'
def values(rr,key):
    return np.array([row[key] for row in rr['trace']],dtype=float)
for r in (old,new):
    assert np.all(np.diff(values(r,'step'))>0)
    assert all(np.isfinite(values(r,k)).all() and min(values(r,k))>0
               for k in ('residual','sketch_residual'))
    assert abs(r['residual']-r['dense_check'])<5e-10
mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
    'mathtext.fontset':'stix','font.size':11,'pdf.fonttype':42,'axes.linewidth':.8,
    'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True})
fig,ax=plt.subplots(figsize=(6.6,3.5))
fig.subplots_adjust(left=.13,right=.962,bottom=.165,top=.84)
ax.set_yscale('log')
x=values(new,'step')
y=values(new,'residual')
s=values(new,'sketch_residual')
i=int(y.argmin())
b=values(old,'residual')
ax.plot(values(old,'step'),b,color='.38',dashes=(5,2),lw=1.3,marker='s',mfc='white',ms=4,
        markevery=3,label='No preconditioner')
ax.plot(x,y,color='black',lw=1.5,marker='o',mfc='white',mew=1,ms=4.5,markevery=(1,3),
        label='Preconditioned',zorder=3)
ax.plot(x,s,color='.28',dashes=(1.3,1.7),lw=1.2,label='Preconditioned (KR estimate)')
if i!=len(x)-1:
    ax.plot(x[i],y[i],marker='*',ms=10,color='black',zorder=5)
ax.plot(x[-1],y[-1],marker='o',ms=5,color='black',zorder=5)
last=max(x[-1],values(old,'step')[-1])
ax.set(xlim=(-.016*last,1.022*last),xticks=np.arange(0,last+1,50),
       ylim=(10**(math.floor(math.log10(min(y.min(),s.min(),b.min())*0.94))),1.35),
       xlabel='Iteration',ylabel='Relative transformed residual')
ax.yaxis.set_minor_locator(LogLocator(base=10,subs=(2,4,6,8)))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.tick_params(which='both',pad=4)
fig.legend(*ax.get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,
           bbox_to_anchor=(.525,.99),handlelength=2.1,handletextpad=.55,
           columnspacing=1.42,fontsize=10.2)
for ext in ('pdf','png'):
    fig.savefig(out/('convergence.'+ext),dpi=200)
plt.close(fig)
print('minimum',x[i],y[i], 'terminal',x[-1],y[-1],'baseline',b[-1])
