"""Run after overflow_kr_augmented.py --export. The previous run has one known solution error."""
from pathlib import Path
import sys,json,math
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator,NullFormatter
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parents[2]/'output'/'experiments'/'tt_m7_comparison_20261114'
out=root/'overflow_kr_augmented_12pow7'
old,new=[json.loads((d/'record.json').read_text(encoding='utf8'))
         for d in (root/'overflow_kr_preconditioned_12pow7',out)]
assert new['config']==old['config'] and old['sketch']==new['sketch'] and new['window']==old['window']==1
assert old['env']['gpu']==new['env']['gpu']=='NVIDIA L4'
assert new['preconditioner']==old['preconditioner'] and new['objective']=='projected_constant'
for key in ('operator_hash','rhs_hash'): assert old['problem'][key]==new['problem'][key]
for obj in (old,new):
    assert obj['precision']['reference_accepted']
    assert abs(obj['precision']['mean_rhs']-old['precision']['mean_rhs'])<1.e-10
    assert obj['rel_error']==obj['precision']['relative_error_centered']
def vec(obj,key):return np.array([t[key] for t in obj['trace']])
x=vec(new,'step')
y=vec(new,'residual')
z=vec(new,'relative_error_centered')
u=vec(old,'step')
v=vec(old,'residual')
assert np.all(np.diff(x)>0) and np.all(np.isfinite(y+z)) and min(y.min(),z.min(),v.min())>0.
assert max(abs(vec(new,'dense_check')-y))<5e-10 and abs(z[-1]-new['rel_error'])<1e-10
assert abs(z[0]-1)<1.e-12
mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
    'mathtext.fontset':'stix','font.size':10.5,'pdf.fonttype':42,'axes.linewidth':.75,
    'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True})
fig,axs=plt.subplots(1,2,figsize=(7.45,3.38))
fig.subplots_adjust(left=.083,right=.976,bottom=.158,top=.733,wspace=.265)
last=max(x.max(),u.max())
ref=dict(c='.38',lw=1.2,marker='s',ms=4.1,mew=.95,mfc='white',dashes=(4.2,2.1))
aug=dict(c='.05',lw=1.3,marker='o',ms=4.2,mew=1,mfc='white',markevery=(1,3))
axs[0].plot(u,v,markevery=3,**ref)
axs[1].plot([u[-1]],[old['rel_error']],**dict(ref,ms=5.8,mew=1.15),zorder=4)
axs[1].axhline(1e-3,color='.42',lw=1.05,dashes=(1,2))
for a,q,h in zip(axs,[y,z],['(a) Relative transformed residual','(b) Relative Drazin solution error']):
    a.set_yscale('log')
    a.plot(x,q,**aug)
    i=q.argmin()
    a.plot(x[i],q[i],marker='*',ms=9.7,c='black',zorder=5)
    a.set_title(h,fontsize=11.5,pad=8)
    lower=min(q.min(),v.min()) if a is axs[0] else min(q.min(),.001)
    a.set(xlim=(-.022*last,1.032*last),xticks=np.arange(0,last+1,50),
          ylim=(10**(math.floor(math.log10(lower*0.87)*2)/2.),1.48*max(1,q.max())),xlabel='Iteration')
    a.yaxis.set_minor_locator(LogLocator(base=10,subs=(2,4,6,8)))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.tick_params(which='both',pad=4)
fig.legend(handles=[Line2D([],[],label='Previous',**ref),
                    Line2D([],[],label='Augmented + SVD',**{k:v for k,v in aug.items() if k!='markevery'}),
                    Line2D([],[],label='Best checkpoint',marker='*',ms=9,c='black',ls='none'),
                    Line2D([],[],label='0.1% error target',color='.42',lw=1.1,dashes=(1,2))],
           loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.515,1.004),
           handlelength=2.45,handletextpad=.48,columnspacing=1.6,fontsize=10.5)
fig.canvas.draw()
assert np.max(np.abs(np.array(axs[0].bbox.bounds[1:])-np.array(axs[1].bbox.bounds[1:])))<1.e-6
audit_path=Path(__file__).resolve().parents[1]
if (audit_path/'audit_panel_alignment.py').exists():
    sys.path.insert(0,str(audit_path))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(fig,strict=True)
for ext in ('pdf','png'):
    fig.savefig(out/('accuracy.'+ext),dpi=205)
plt.close(fig)
print('Minimum residual',x[y.argmin()],y.min(),'minimum error',x[z.argmin()],z.min(),'end',x[-1],z[-1])
