"""Side-by-side trajectories of the two 12^7 experiments at their selected rank caps."""
import json, math, csv
from plot_chain_limits import chart, OUT, digest, LogLocator, NullFormatter
from matplotlib.ticker import MaxNLocator

def render():
    folder=OUT/'all'
    rec=json.loads((folder/'manifest.json').read_text(encoding='utf8'))['runs']
    plt,trial_style=chart.plt,chart.trial_style
    runs=[next(r for r in rec if r['case']==case and r['method']==method)
          for case,method in [('markov','high'),('overflow','sync1728')]]
    with plt.rc_context():
        trial_style.apply(plt)
        plt.rcParams['path.simplify']=False
        fig,axes=plt.subplots(2,2,figsize=(7.65,6.6))
        fig.subplots_adjust(left=.098,right=.975,top=.911,bottom=.127,hspace=.543,wspace=.22)
        for col,r in enumerate(runs):
            ax,lower=axes[:,col]
            hist=r['trace']
            x=[t['step'] for t in hist]
            y=[t['residual'] for t in hist]
            z=[t['sketch_residual'] for t in hist]
            b=[t.get('basis_bytes',0)/2**30 for t in hist]
            assert r['steps']==x[-1] and max(x)<=300 and x[0]==0
            period=max(1,len(hist)//6)
            marks=sorted(set([*range(0,len(x),period),len(x)-1]))
            ax.set_yscale('log')
            ax.yaxis.set_major_locator(LogLocator(base=10,numticks=11))
            ax.yaxis.set_minor_locator(LogLocator(base=10,subs=(2,5),numticks=11))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.plot(x,y,color=trial_style.COLORS[2],marker='o',mfc='white',markevery=marks,
                    ms=3.45,lw=1.25,label='True transformed residual',zorder=4)
            ax.plot(x,z,ls='--',color='#b74532',lw=1.15,label='Sketched residual')
            ax.plot(0.,1.,'o',color='.1',clip_on=False,ms=3.,zorder=9)
            ax.set_xlabel('Correction directions')
            if col==0:
                ax.set_ylabel('Relative residual')
                lower.set_ylabel('Basis storage (GiB)')
            lower.plot(x,b,marker='D',ms=3.2,markevery=marks,color=trial_style.COLORS[3],lw=1.25,
                       mfc='white',label='TT basis')
            lower.plot(x,[k*12**7*8/2**30 for k in x],color='.32',ls='--',lw=1.1,label='Full basis (FP64)')
            lower.set_xlabel('Correction directions')
            for a in (ax,lower):
                a.set_xlim(0,307)
                a.set_xticks([0,50,100,150,200,250,300])
                trial_style.axes(a)
            lower.set_ylim(0,85)
            lower.set_yticks([0,20,40,60,80])
            name=['Markov chain','Overflow queue'][col]
            trial_style.caption(ax,col,name+', '+r'$r_{\max}=%d$'%r['rank_cap'],offset=41)
            trial_style.caption(lower,col+2,name+', '+r'$\varepsilon_{\mathrm{TT}}=10^{%d}$'%round(math.log10(r['round_eps'])),offset=41)
        for a,yy in [(axes[0,0],.983),(axes[1,0],.482)]:
            handles,labels=a.get_legend_handles_labels()
            fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.535,yy),ncol=2,
                       handlelength=2.75,columnspacing=2.,frameon=False,fontsize=8.5)
        stem=folder/'residual_storage'
        try: trial_style.save(fig,stem,True,chart)
        finally: plt.close(fig)
        qa=json.loads(stem.with_suffix('.qa.json').read_text(encoding='utf8'))
        qa.update(source_data='manifest.json',source_sha256=digest(folder/'manifest.json'),
                  baseline='8*k*12^7 bytes. Same number of full FP64 vectors, not allocated.',
                  selections=[(r['case'],r['method'],r['steps'],r['residual']) for r in runs])
        stem.with_suffix('.qa.json').write_text(json.dumps(qa,indent=2),encoding='utf8')

if __name__=='__main__':render()

