"""Plot the English paper from archived measurements. Run via reproduce.py."""

import logging
logging.getLogger('fontTools').setLevel(logging.ERROR)
import hashlib
import json
import string
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from audit_panel_alignment import require_matplotlib_panel_alignment
from experiments.tt_m7_comparison_20261114 import amen_scale_plot

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "output/experiments/tt_m7_comparison_20261114"
OUT = ROOT / "generated/figures"
QA = ROOT / "generated/checks"
ORIGINAL_STYLE = mpl.rcParams.copy()

# All dimensions in final printed points. Markers may be sparse but lines
# keep every measured vertex, even in long traces.
mpl.rcParams.update({
    "font.family":["cmr10","DejaVu Serif","Arial"],"mathtext.fontset":"cm",
    "axes.formatter.use_mathtext":True,"axes.unicode_minus":False,
    "font.size":9,"axes.labelsize":9.4,"axes.titlesize":9.6,
    "axes.labelpad":2.8,"axes.titlepad":4.4,"axes.edgecolor":"#212121",
    "axes.linewidth":.52,"axes.axisbelow":True,
    "xtick.direction":"in","ytick.direction":"in","xtick.top":True,"ytick.right":True,
    "xtick.labelsize":8.35,"ytick.labelsize":8.35,"xtick.major.pad":2.6,"ytick.major.pad":2.5,
    "xtick.major.width":.47,"ytick.major.width":.47,"xtick.major.size":3.1,"ytick.major.size":3.1,
    "xtick.color":"#636363","ytick.color":"#636363","xtick.labelcolor":"black","ytick.labelcolor":"black",
    "grid.color":"#bdbdbd","grid.linewidth":.44,"grid.linestyle":(0,(3.4,3.1)),
    "legend.fontsize":7.9,"legend.framealpha":1,"legend.frameon":True,"legend.fancybox":False,
    "legend.edgecolor":"#242424","legend.labelspacing":.28,"legend.handletextpad":.52,
    "legend.borderaxespad":.42,"legend.borderpad":.36,"legend.handlelength":1.95,
    "legend.columnspacing":1.42,"lines.linewidth":.92,"lines.markersize":3.2,
    "lines.solid_capstyle":"round","lines.scale_dashes":False,"lines.markeredgewidth":.55,
    "path.simplify":False,"pdf.fonttype":42,"svg.fonttype":"none",
    "figure.facecolor":"white","savefig.facecolor":"white","figure.dpi":140,"axes.facecolor":"white"})
R,B,T,K,V="#e9161c","#182ce5","#008684","#141414","#843e9b"
SQUARE=(R,"s"); TRI=(B,"^"); CIRC=(T,"o"); DIAM=(K,"d"); DOWN=(V,"v")
DASH=(0,(3.3,2.25))
W=459
RR2=r"$\|A(b-Ax_k)\|_2\,/\,\|A b\|_2$"
sources = {}


def record_source(path):
    sources[path.relative_to(D).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()


def write_sources(tag, num, notes):
    details = {"figure": num, "notes": notes, "data_sha256": sources}
    (QA / (tag + ".sources.json")).write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def csv(key):
    fp=D/(key+'.csv')
    record_source(fp)
    return pd.read_csv(fp)
def frame(h,rows=1,cols=2,*,width=W,left=40,right=6,top=7,bottom=27,gx=44,gy=41):
    xw=(width-left-right-gx*(cols-1))/cols
    yh=(h-top-bottom-gy*(rows-1))/rows
    f,axs=plt.subplots(rows,cols,figsize=(width/72,h/72),squeeze=False)
    f.subplots_adjust(left=left/width,right=1-right/width,top=1-top/h,bottom=bottom/h,
                      wspace=gx/xw,hspace=gy/yh)
    for ax in axs.ravel():
        ax.grid(visible=True,axis='y',which='major')
        ax.yaxis.set_minor_locator(NullLocator())
    return f,axs.flatten()
def save(f,num,notes,axes=None):
    tag=FIGURES[num][0]
    f.canvas.draw()
    # Trim guides to the open plot area. Leave legends and inset ticks clear.
    for ax in f.axes:
        obstacles=[z for z in [ax.get_legend(),*ax.child_axes] if z is not None]
        if obstacles:
            boxes=[z.get_tightbbox(f.canvas.get_renderer()).expanded(1.025,1.06).transformed(ax.transAxes.inverted()) for z in obstacles]
            for guide in ax.get_ygridlines():
                y=ax.transAxes.inverted().transform(guide.get_transform().transform(guide.get_xydata()[0]))[1]
                lo,hi=0.,1.
                for box in boxes:
                    if box.y0<=y<=box.y1:
                        if box.x0>0.04:
                            if box.x1<.96:
                                ax.axhline(guide.get_ydata()[0],xmin=box.x1,xmax=hi,color=guide.get_color(),lw=.44,ls=(0,(3.4,3.1)),zorder=.5)
                            hi=max(0.,box.x0)
                        else: lo=min(1.,box.x1)
                guide.set_xdata([lo,hi])
    for ax in f.axes:
        for trace in ax.lines:
            if trace.get_transform()!=ax.transData: continue
            for vals,bounds in [(trace.get_xdata(),ax.get_xlim()),(trace.get_ydata(),ax.get_ylim())]:
                z=np.asarray(vals,float)
                if not len(z): continue
                assert min(z)>=min(bounds) and max(z)<=max(bounds), (num,bounds,min(z),max(z))
    verdict=require_matplotlib_panel_alignment(f,axes=axes,json_out=QA/(tag+'.alignment.json'),
             tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    f.savefig(OUT/(tag+'.pdf'),metadata={'Creator':'Matplotlib','Title':'Figure '+num,
             'CreationDate':None,'ModDate':None})
    if num.startswith('3'):
        f.savefig(OUT/(tag+'.png'),dpi=450)
        if num=='3.2': f.savefig(OUT/(tag+'.svg'))
    f.savefig(QA/(tag+'.png'),dpi=320)
    print(num,tag,verdict.get('verdict',''),flush=True)
    write_sources(tag, num, notes)
    plt.close(f)
def framed(leg):
    leg.get_frame().set_linewidth(.49)
    return leg
def key(ax,loc='upper right',**kw):
    return framed(ax.legend(loc=loc,**kw))
def shared(f,handles=None,n=4,top=1.5,**kw):
    if handles is None: handles=f.axes[0].get_legend_handles_labels()[0]
    return framed(f.legend(handles=handles,loc='upper center',ncol=n,borderaxespad=0,
             bbox_to_anchor=(.5,1-top/(72*f.get_figheight())),**kw))
def line(ax,x,y,style,label=None,*,size=3,ls='-',lw=.92,at=None,hollow=False,z=3,**kw):
    color,mk=style
    assert np.isfinite(np.asarray(x,float)).all() and np.isfinite(np.asarray(y,float)).all()
    return ax.plot(x,y,marker=mk,color=color,label=label,linestyle=ls,markevery=at,
           mfc="white" if hollow else color,mec=color,ms=size,lw=lw,zorder=z,**kw)[0]
def proxy(st,label,**kw):
    return Line2D([],[],color=st[0],marker=st[1],label=label,**kw)
def xaxis(ax,ticks,limits,label=None,labels=None):
    ax.set_xticks(ticks,labels if labels is not None else [f'{t:g}' for t in ticks])
    ax.set_xlim(*limits)
    if label: ax.set_xlabel(label)
def yaxis(ax,ticks,limits,label=None,log=False,powers=False):
    if log:
        ax.set_yscale('log')
        ax.yaxis.set_minor_locator(NullLocator())
        assert limits[0]>0
    labels=[rf'$10^{{{int(round(np.log10(t)))}}}$' if powers else f'{t:g}' for t in ticks]
    ax.set_yticks(ticks,labels)
    ax.set_ylim(*limits)
    if label: ax.set_ylabel(label)
def residual(ax,label="Relative residual",lo=3e-9,decades=8):
    yaxis(ax,10.**np.arange(-decades,1,2),(lo,1.95),label,True,True)
def title(ax,i,name):
    ax.set_title(f'({string.ascii_lowercase[i]})  '+name)
def diagram(height):
    f,ax=plt.subplots(figsize=(420/72,height/72))
    f.subplots_adjust(left=0,right=1,bottom=0,top=1)
    ax.set(xlim=(0,420),ylim=(height,0))
    ax.set_axis_off()
    return f,ax
def txt(ax,x,y,st,sz=10,c=K,**kw):
    ax.text(x,y,st,fontsize=sz,color=c,ha='center',va='center',**kw)
def arrow(ax,x0,y0,x1,y1,c=K):
    ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=7.6,
                   shrinkA=0,shrinkB=0,lw=.76,color=c))
def fig31():
    # All entries are symbolic. Lexicographic order with i3 varying fastest.
    f,ax=diagram(121)
    for j,(letter,hit) in enumerate(zip('abc',(0,1,0))):
        x=4+j*60
        txt(ax,x+21,10,rf'$\Omega_{j+1}$',11.6)
        for row in range(3):
            for col in range(2):
                sel=(row==1 and col==hit)
                y=21+row*17
                fc='#ffe9e9' if sel else ('#f2f5ff' if row==1 else 'white')
                ax.add_patch(Rectangle((x+21*col,y),21,17,fc=fc,ec='#575757',lw=.48))
                val='$'+letter+f'_{col+1}$' if row==1 else r'$\ast$'
                txt(ax,x+21*col+10.5,y+8.2,val,10.6 if row==1 else 7.4,R if sel else (B if row==1 else '#989898'))
        ax.add_patch(Rectangle((x+21*hit,38),21,17,fc='none',ec=R,lw=.9))
        if j<2: txt(ax,x+51,46.5,r'$\otimes$',11)
    arrow(ax,171,46.5,202,46.5)
    txt(ax,186,34,r'$j=2$',9.5)
    txt(ax,312,15,r'$\sqrt{3}\, S_{\rm KR}(2,:)$',11.7)
    combos=list(product([1,2],repeat=3))
    assert combos[2]==(1,2,1)
    for j,(i,k,m) in enumerate(combos):
        x=208+26*j
        txt(ax,x+13,29,str(j+1),9.2,R if j==2 else K)
        ax.add_patch(Rectangle((x,36),26,21,ec='#444444',fc='#ffe9e9' if j==2 else 'white',lw=.48))
        txt(ax,x+13,46.3,rf'$a_{i}b_{k}c_{m}$',9.25,R if j==2 else K)
    ax.add_patch(Rectangle((260,36),26,21,ec=R,fc='none',lw=.9))
    ax.plot([4,416],[82,82],c='#aaa',ls=(0,(3,3)),lw=.5)
    txt(ax,72,101,r'$(i_1,i_2,i_3)=(1,2,1)$',10.3)
    arrow(ax,131,101,142,101)
    txt(ax,211,101,r'$q=4(1-1)+2(2-1)+1=3$',9.4)
    arrow(ax,276,101,287,101)
    txt(ax,351,101,r'$S_{\rm KR}(2,3)=3^{-1/2}a_1b_2c_1$',10.3,R)
    save(f,'3.1','Second row, column 3. The factor 1/sqrt(3) applies once to the entire row.')


def fig32():
    f,ax=diagram(142)
    for j,color in enumerate((R,B)):
        y=16+j*72
        txt(ax,15,y,rf'$T_{j+1}$',11.5,color)
        txt(ax,15,y+36,r'$x$',11.5)
        ax.plot([44,57],[y,y],color=K,lw=.72)
        for x in [72,139]:
            ax.plot([x+15,x+52],[y,y],color=K,lw=.72)
            ax.plot([x+13.5,x+53.5],[y+36,y+36],color=K,lw=.72)
        txt(ax,36,y,r'$\alpha$',10)
        for m,x in enumerate([72,139,206],1):
            ax.plot([x,x],[y+10,y+27.5],color=K,lw=.71)
            txt(ax,x+10,y+18.7,rf'$i_{m}$',8.6)
            ax.add_patch(Rectangle((x-15,y-10),30,20,fc=('#fff0f0' if j==0 else '#eef1ff'),ec=color,lw=.82,zorder=3))
            txt(ax,x,y,rf'$G_{m}$',10,color,zorder=4)
            ax.add_patch(Ellipse((x,y+36),27,17,fc='white',ec=K,lw=.67,zorder=3))
            txt(ax,x,y+35.8,rf'$C_{m}$',9.8,zorder=4)
            if m<3:
                txt(ax,x+33.5,y-7,rf'$\rho_{m}$',8.5)
                txt(ax,x+33.5,y+42.4,rf'$r_{m}$',8.5)
        arrow(ax,228,y+17,258,y+17,color)
        txt(ax,279,y+17,rf'$T_{j+1}x$',10.9,color)
    ax.plot([3,282],[70,70],lw=.5,c='#bbb',ls=(0,(3,3)))
    txt(ax,319,70,r'$S_{\rm TT}x=2^{-1/2}$',11.2)
    for side,delta in ((355,5),(416,-5)):
        ax.plot([side+delta,side,side,side+delta],[10,10,130,130],lw=.8,c=K)
    for j in range(4):
        txt(ax,385.5,25+30*j,rf'$(T_{j//2+1}x)_{j%2+1}$',10.7,[R,B][j//2])
    ax.plot([360,411],[70,70],color='#888',ls=(0,(3,3)),lw=.51)
    save(f,'3.2','Two independent blocks contract with the same three input cores. The output keeps the left edge alpha and is scaled once.')

def initial_point(ax,y):
    assert ax.get_xlim()[0]==0
    ax.plot(0,y,marker='o',ms=2.7,color=K,lw=0,mew=0,zorder=7,clip_on=False)

def fig54():
    df=csv("neumann_sketches_12pow7/trace")
    f,axes=frame(145,left=37,right=5,top=5,gx=31,bottom=26)
    for j,ax in enumerate(axes):
        residual(ax,RR2 if j==0 else None,lo=1.85e-9)
        for m,st,name in [('dgmres',DIAM,'DGMRES'),('sdgmres16',CIRC,'sDGMRES'),
                          ('krp16',SQUARE,'TT-sDGMRES (KRP)'),('two16',TRI,'TT-sDGMRES (BTTS)')]:
            t=df[df.method==m].sort_values('step')
            x=t['seconds' if j else 'step'].values
            y=t.residual.values
            assert x[0]==0 and y[0]==1 and np.all(np.diff(x)>0)
            sparse=m=='dgmres'
            if sparse: assert t.step.tolist()==[0,10,20,30,40,50,57]
            line(ax,x,y,st,name,size=3.3 if sparse else 1.85,
                 at=(1,1) if sparse else ({"krp16":3,"two16":1,"sdgmres16":2}[m],5),
                 lw=.83,ls=DASH if sparse else '-',hollow=sparse,z=5 if sparse else 3)
            if j==0 and m=='dgmres':
                line(ax,x[-1:],y[-1:],st,size=6.8,ls='none',hollow=True,z=6,mew=.85)
            else:
                line(ax,x[-1:],y[-1:],st,size=2.7 if j==0 and m=='sdgmres16' else 3.65,ls='none',z=7)
        if j==0: xaxis(ax,np.arange(0,141,20),(0,143),'(a)  Iteration')
        else: xaxis(ax,[0,5,10,15,20],(0,20.58),'(b)  Time (s)')
        initial_point(ax,1)
        key(ax,fontsize=7.45,markerscale=1.18)
    save(f,'5.4','Step and time comparison. 7, 58, 133, 87 observations. DGMRES has 6 measured checks after initialization. Nested markers preserve both endpoints at step 57.')
def fig55():
    t=csv('neumann_storage/storage')
    f,axes=frame(149,left=39,right=6,top=5,gx=43)
    for j,ax in enumerate(axes):
        col=['basis_MiB','peak_GPU_MiB'][j]
        for m,st,name in [('dgmres',DIAM,'DGMRES'),('krp16',SQUARE,'TT-sDGMRES (KRP)'),('two16',TRI,'TT-sDGMRES (BTTS)')]:
            v=t[t.method==m].sort_values('d')
            assert list(v.d)==list(range(3,8 if m=='dgmres' else 9))
            line(ax,v.d,v[col],st,name,ls=DASH if m=='dgmres' else '-',size=3.7 if m=='two16' else 3.1)
        xaxis(ax,range(3,9),(2.8,8.2),['(a)','(b)'][j]+r'  Tensor order $d$')
        if j==0: yaxis(ax,10.**np.arange(-1,5),(.077,5.5e4),'Basis storage (MiB)',True,True)
        else: yaxis(ax,10.**np.arange(1,5),(5,5.5e4),'Peak GPU allocation (MiB)',True,True)
        key(ax,'upper left',fontsize=7.5)
    save(f,'5.5','17 solves. Ordinary DGMRES was tested through d=7. The right panel shows peak allocated bytes divided by 2^20.')
def fig512():
    t=csv('overflow_comparison/trace')
    f,axes=frame(164,cols=3,top=22,left=37,gx=19,right=6)
    for j,ax in enumerate(axes):
        residual(ax,"Relative residual" if j==0 else None)
        if j: ax.tick_params(labelleft=False)
        for m,st,name in [('dgmres40',DIAM,'DGMRES(40)'),('tt200',SQUARE,r'TT-sDGMRES ($r_{\max}=200$)'),
                          ('tt343',TRI,r'TT-sDGMRES ($r_{\max}=343$)')]:
            group=t[t.method==m].sort_values('step')
            v=group[group.seconds<=2.5] if j==2 else group
            x=v['seconds' if j else 'step'].values
            assert x[0]==0 and v.residual.iloc[0]==1
            line(ax,x,v.residual,st,name,hollow=True,size=2.8,lw=.86,ls=DASH if m=='dgmres40' else '-',
                 at=(3,3) if len(v)>7 and not(j==2 and m!='dgmres40') else (1,1))
            if len(v)==len(group):
                line(ax,x[-1:],v.residual.values[-1:],st,size=3.75,ls='none',z=5)
        xaxis(ax,*[([0,100,200,300],(0,310),'(a)  Correction step'),
                   ([0,20,40,60,80],(0,82),'(b)  Time (s)'),
                   (np.arange(0,2.6,.5),(0,2.58),'(c)  Time (s)')][j])
        initial_point(ax,1)
    shared(f,n=3)
    save(f,'5.12','All 92 observations in (a,b). The zoom draws only actual checks up to 2.5 s, not synthetic ends.')
def fig513():
    t=csv('overflow_comparison/rank_diagnostic')
    f,(a,b)=frame(152,left=35,right=6,top=6,gx=40)
    v=t[t.cap==343].sort_values('j')
    assert len(v)==30 and v.solution_rank.max()==192
    assert v.j.tolist()==list(range(10,301,10))
    # k=0 indicates the empty basis and the zero iterate, not a vector v_0.
    steps=np.r_[0,v.j.values]
    line(a,steps,np.r_[0,v.basis_rank],TRI,r'Basis vector $v_j$',at=(1,1),size=2.85)
    line(a,steps,np.r_[0,v.solution_rank],SQUARE,r'Iterate $x_j$',at=(1,1),size=2.45)
    xaxis(a,np.arange(0,301,50),(0,310),r'(a)  Correction step $j$')
    yaxis(a,[0,100,200,300,343],(0,365),'Maximum TT rank')
    initial_point(a,0)
    key(a,'center right',bbox_to_anchor=(1,.69),fontsize=7.65)
    for th,st in zip([1,.2,.05,0],[TRI,SQUARE,CIRC,DIAM]):
        v=t[(t.method=='Full Arnoldi')&(t.theta==th)].sort_values('j')
        assert len(v)==(25 if th else 6)
        line(b,v.j,v['r3_svd_eps_1e-8'],st,rf'$\theta={th:g}$',size=3,at=3 if th else 1,clip_on=False)
    xaxis(b,[1,5,10,15,20,25],(1,25.8),r'(b)  Basis index $j$')
    yaxis(b,[0,50,100,150,200,250],(0,253),'Numerical rank')
    key(b,'upper left',fontsize=7.7)
    save(f,'5.13','(a) Empty basis and zero iterate at the origin. Maximum over internal bonds at each recorded step, cap 343. (b) Third unfolding of untruncated full Arnoldi, relative SVD tolerance 1e-8. Theta=0 stops at j=6.')
def fig514():
    t=csv('overflow_sizes/checkpoints')
    t=t[(t.construction=='direct')&(t.rank_cap==343)]
    assert len(t)==248
    f,axes=frame(319,2,left=37,right=9,top=36,gx=39,gy=34)
    for j,ax in enumerate(axes):
        n=[7,12][j//2]
        rank_panel=bool(j%2)
        title(ax,j,rf'$N={n}^7$')
        for i,(th,st) in enumerate(zip([1,.05,.01,.001],[DIAM,SQUARE,TRI,CIRC])):
            d=t[(t.n==n)&(t.theta==th)].sort_values('step')
            assert d.step.tolist()==list(range(0,301,10))
            assert d.kind.iloc[0]=='initial' and d.residual.iloc[0]==1
            if rank_panel:
                # The initial checkpoint precedes basis construction. The solver
                # defines the peak over an empty basis as zero (chain_limits.py).
                y=d.basis_max_rank.to_numpy(copy=True)
                assert np.isnan(y[0]) or y[0]==0
                y[0]=0
                assert np.all(y[1:]>0) and np.all(np.diff(y)>=0)
            else:
                y=d.residual
            line(ax,d.step,y,st,rf'$\theta={th:g}$',size=3,ls=DASH if not i else '-',
                 at=(i+1,4),hollow=i in (0,2),lw=.88,clip_on=False)
        xaxis(ax,np.arange(0,301,50),(0,300),'Correction step' if j>=2 else None)
        if rank_panel: yaxis(ax,[0,100,200,300,343],(0,362),'Peak basis TT rank')
        else: residual(ax,"Relative residual",5e-8,6)
        initial_point(ax,0 if rank_panel else 1)
    shared(f)
    save(f,'5.14','All 31 residual values and 30 measured ranks per run. At step zero, before any basis vector is generated, the empty-basis peak is defined as zero.')
def fig52():
    t=csv('ttstack_study/distortion_runs')
    assert len(t)==400 and not t.duplicated(['d','R','seed']).any()
    assert (t.groupby(['d','R']).seed.nunique()==20).all()
    assert (t.groupby('d').seed.nunique()==20).all()
    np.testing.assert_allclose(t.ab_distortion,np.abs(t.ab_ratio**2-1),atol=1e-14)
    np.testing.assert_allclose(t.delta,np.maximum(abs(t.sigma_min**2-1),abs(t.sigma_max**2-1)),atol=1e-14)
    f,axes=frame(166,top=23,left=39,right=6,gx=41)
    for j,ax in enumerate(axes):
        for i,(rank,st) in enumerate(zip([1,2,4,8,16],[SQUARE,CIRC,DIAM,TRI,DOWN])):
            group=t[t.R==rank].groupby('d')[['ab_distortion','delta'][j]]
            assert (group.size()==20).all()
            q=group.quantile([.25,.5,.75]).unstack()
            x=q.index.values+(i-2)*.145
            ax.errorbar(x,q[.5],yerr=[q[.5]-q[.25],q[.75]-q[.5]],fmt='none',
                        ecolor=st[0],elinewidth=.65,capsize=1.65,capthick=.65,alpha=.85)
            line(ax,x,q[.5],st,'KRP' if i==0 else rf'BTTS ($R={rank}$)',size=3.2)
        xaxis(ax,[3,5,7,9],(2.46,9.54),['(a)','(b)'][j]+r'  Tensor order $d$')
        if j==0: yaxis(ax,[.02,.05,.1,.2,.5,1],(.011,1.35),r'Distortion of $Ab$',True)
        else: yaxis(ax,[.3,.5,1,2,5],(.23,5.8),r'Subspace distortion $\delta$',True)
    shared(f,n=5,fontsize=7.95,columnspacing=1.25)
    save(f,'5.2','20 seeds per configuration at every order. Median and 25th to 75th percentiles. Horizontal offsets separate the five sets of error bars.')
def fig53():
    t=csv('ttstack_study/rank_runs')
    assert len(t)==25 and t.converged.sum()==24
    f,axes=frame(145,top=22,left=33,right=6,gx=36)
    for j,ax in enumerate(axes):
        for i,k in enumerate(['KRP','R2','R4','R8','R16']):
            v=t[t.variant==k].sort_values('repeat')
            vals=v[['steps','solve_s'][j]].values
            assert len(vals)==5
            for rep,val,status in zip(v.repeat,vals,v.converged):
                sty=(TRI if i else SQUARE) if status else (K,'x')
                line(ax,[i+(rep-2)*.113],[val],sty,ls='none',size=3.1 if status else 5,mew=.6 if status else 1.1)
            ax.plot([i+.29,i+.45],[np.median(vals)]*2,lw=1.25,c=K,solid_capstyle='butt')
        xaxis(ax,range(5),(-.43,4.55),None,['KRP']+[rf'$R={r}$' for r in (2,4,8,16)])
        if j==0: yaxis(ax,[80,100,120,150,200,300],(73,340),'(a)  Correction steps',True)
        else: yaxis(ax,[3,5,10,20,40],(2.62,48),'(b)  Time (s)',True)
    shared(f,[proxy(SQUARE,'KRP',ls='none'),proxy(TRI,'BTTS',ls='none'),Line2D([],[],c=K,lw=1.22,label='Median'),
              proxy((K,'x'),'Not converged',ls='none',ms=5,mew=1.1)])
    save(f,'5.3','Five runs left to right. The one nonconverged R=2 run counts in both terminal medians, with its full time and steps.')

def fig56():
    records=D/'history_width/records.json'
    record_source(records)
    raw=json.loads(records.read_text(encoding='utf-8-sig'))
    runs={(r['variant'],int(r['repeat'])):r for r in raw}
    assert len(raw)==len(runs)==50
    f,(a,b)=frame(173,left=34,right=7,top=19,bottom=28,gx=49)
    title(a,0,'Basis construction')
    title(b,1,'Time to convergence')
    counts=[]
    for i,(st,sty) in enumerate(zip(['F32','F64','F96','F128','History'],[DIAM,SQUARE,CIRC,DOWN,TRI])):
        # Each step j counts splits in calls 1,...,j-1 for the runs reaching j.
        samples=np.full((10,60),np.nan)
        ratios=[]
        for seed in range(10):
            r=runs[st,seed]; ref=runs['History',seed]
            end=min(60,r['steps'])
            calls=np.array([e[:7] for e in r['split_log']['basis'] if e[0]<end],dtype=float)
            assert len({tuple(x[:2]) for x in calls})==6*(end-1)==len(calls)
            samples[seed,:end]=np.cumsum(np.bincount(calls[:,0].astype(int),weights=calls[:,6],minlength=end))
            if r['status']==ref['status']=='converged': ratios.append(r['online']/ref['online'])
        med=np.nanmedian(samples,axis=0)
        assert med[49]==[23,2,1,1,1.5][i]
        assert not np.isnan(samples[:,:58]).any()
        assert np.isfinite(samples[:,-1]).sum()==[10,10,9,10,9][i]
        assert med[0]==0
        line(a,range(61),np.r_[0.,med],sty,st,at=(2+2*i,10),size=3.1,
             ls=['-',DASH,(0,(1.5,1.9)),'-.','-'][i],drawstyle='steps-post',lw=.9,
             hollow=i in (2,3),clip_on=False)
        if st=='History': continue
        counts.append(len(ratios))
        line(b,i+np.linspace(-.20,.20,len(ratios)),ratios,(B,'o'),ls='none',size=2.8)
        b.plot([i+.24,i+.44],[np.median(ratios)]*2,color=K,lw=1.3)
    assert counts==[7,6,5,4]
    a.set_yscale('function',functions=(lambda x:np.log1p(np.maximum(x,-.95)),np.expm1))
    yaxis(a,[0,1,2,5,10,20,50],(0,69),'Median cumulative expansions')
    xaxis(a,range(0,61,10),(0,61.5),'Number of basis vectors')
    initial_point(a,0)
    key(a,'upper left',fontsize=7.45,handlelength=2)
    xaxis(b,range(4),(-.45,3.51),'Initial width (paired runs)',[f'{v} ({k})' for v,k in zip([32,64,96,128],counts)])
    yaxis(b,[.1,.2,.5,1,2,5,10,20,50],(.072,150),r'$T_{\rm fixed}/T_{\rm history}$',True)
    b.axhline(1,color='#555555',ls=DASH,lw=.69)
    key(b,loc='upper center',handles=[proxy((B,'o'),'Paired run',ls='none'),Line2D([],[],c=K,label='Median',lw=1.25)],ncol=2,fontsize=7.35)
    save(f,'5.6','The empty basis has zero expansions. Pointwise medians of all runs reaching each step. Through step 58: 10 per strategy. Steps 59 and 60: 9 for F96 and History, 10 otherwise. Ratios use jointly converged pairs.')
def fig51():
    t=csv('paper_checks/local_cpu/checkpoints')
    t=t[(t.kind=='perf') & t.arm.isin(['direct','w2'])].copy()
    assert len(t)==90
    f,axes=frame(311,2,width=386,left=36,right=6,top=36,bottom=27,gx=40,gy=47)
    for i,(ax,cap) in enumerate(zip(axes,['First pair','First pair','Terminal time','Terminal residual'])):
        title(ax,i,cap)
        if i in [0,1,3]:
            yaxis(ax,10.**np.arange(-2,1),(.00125,4.1),'Relative residual',True,True)
        else:
            yaxis(ax,[360,380,400,420,440],(354,452),'Net time (s)')
        if i==0: xaxis(ax,[0,60,120,180,240,300],(0,312),'Correction step')
        elif i==1: xaxis(ax,[0,100,200,300,400],(0,465),'Net time (s)')
        else: xaxis(ax,range(1,6),(.53,5.47),'Paired run')
    for h,(m,sty,nm) in enumerate([('direct',TRI,'Direct'),('w2',SQUARE,'Recurrence')]):
        one=t[(t.arm==m)&(t.repeat==0)].sort_values('step')
        assert one.step.tolist()==list(range(0,281,40))+[300]
        for i,x in enumerate(['step','seconds']):
            assert one[x].iloc[0]==0 and one.residual.iloc[0]==1
            line(axes[i],one[x],one.residual,sty,nm,at=(1,1),hollow=h==1,size=4.0 if h==0 else 2.8,ls=DASH if h else '-')
        final=t[(t.arm==m)&(t.step==300)].sort_values('repeat')
        assert len(final)==5 and final.residual.min()>1e-8
        for i,y in enumerate(['seconds','residual']):
            ax=axes[i+2]
            xs=np.arange(1,6)+(.12 if h else -.12)
            if h:
                for xx,y0,y1 in zip(xs,previous[i],final[y]):
                    ax.plot([xx-.24,xx],[y0,y1],lw=.7,c='#6b6b6b',zorder=2)
            line(ax,xs,final[y],sty,ls='none',hollow=h==1,size=3.8 if not h else 3.35)
        previous=[final.seconds,final.residual]
    for ax in axes[:2]: initial_point(ax,1)
    shared(f,n=2)
    save(f,'5.1','First run in (a,b), paired terminal results of all five runs in (c,d), including failures. Each method has nine observations per run.')
def diagnostic():
    r=csv('direct_validation/measured/diagnostics')
    assert len(r)==1440 and not r.duplicated(['case','repeat','step','eps_b','eps_x']).any()
    assert r.eligible.all() and (r.delta<1).all() and (r.tau>0).all()
    v=r.rho*np.sqrt((2-(r.rho/r.tau)**2)/(1-r.delta**2))+r.recon_term
    np.testing.assert_allclose(v,r.bound_412,rtol=3e-11,atol=1e-15)
    assert (v>=r.true_residual).all() and (r.gap-r.recon_term).abs().max()<5.33e-15
    r['ratio']=v/r.true_residual
    return r
def diagframe(h,width):
    f,axes=frame(h,2,width=width,left=42,right=6,top=39,bottom=27,gx=47,gy=72)
    for j,ax in enumerate(axes):
        title(ax,j,['Neumann-Poisson '+r'$(a=1)$','Jordan '+r'$(a=3)$'][j%2])
        xaxis(ax,[0,4,8,12,16],(0,16.56),r'Correction step $k$')
    return f,axes
def fig57():
    t=diagnostic()
    f,axes=diagframe(353,436)
    ss=[DIAM,CIRC,TRI,SQUARE,DOWN]
    tol=[1e-12,1e-10,1e-8,1e-6,1e-4]
    for j,ax in enumerate(axes):
        v=t[t['case']==('poisson' if j%2==0 else 'jordan')]
        if j<2:
            # Include an exact zero without a fictitious positive log floor.
            ax.set_yscale('symlog',linthresh=1e-15,linscale=1.55,base=10)
            ax.yaxis.set_minor_locator(NullLocator())
            exps=range(-15,-2,3)
            ax.set_yticks([0]+[10.**e for e in exps],['0']+[rf'$10^{{{e}}}$' for e in exps])
            ax.set_ylim(0,.009)
            ax.set_ylabel('Relative residual gap')
        elif j==2: yaxis(ax,10.**np.arange(-4,1),(4.5e-5,1.55),r'$\tau_k\,/\,\|g\|_F$',True,True)
        else: yaxis(ax,10.**np.arange(-2,1),(.0031,1.55),r'$\tau_k\,/\,\|g\|_F$',True,True)
        for i,(e,st) in enumerate(zip(tol,ss)):
            a=v[(v.eps_b==(1e-12 if j<2 else e)) & (v.eps_x==(e if j<2 else 1e-12))]
            assert len(a)==80
            u=a.groupby('step')[['gap','recon_term','tau']].median()
            assert u.index.tolist()==list(range(1,17))
            x=np.arange(17)
            if j<2:
                assert min(u.gap.min(),u.recon_term.min())>=1e-15
                line(ax,x,np.r_[0.,u.gap],(st[0],None),lw=.84,z=3-i*.11)
                indices=sorted(set(range(i,16,5)).union(np.flatnonzero(u.recon_term.values>1e-11)))
                line(ax,u.index,u.recon_term,st,ls='none',hollow=True,at=indices,size=3.6,z=5)
            else:
                line(ax,x,np.r_[1.,u.tau],st,lw=.84,at=(i+1,5),z=3-i*.1)
                line(ax,u.index,u.tau,st,ls='none',at=(i,5),z=5)
        initial_point(ax,0 if j<2 else 1)
    for top,s in [(1.5,'x'),(177,'b')]:
        handles=[proxy(st,rf'$\varepsilon_{s}=10^{{{int(np.log10(e))}}}$',mfc='white' if s=='x' else st[0]) for st,e in zip(ss,tol)]
        shared(f,handles,n=5,top=top,fontsize=7.7,columnspacing=1.22,handlelength=1.55)
    save(f,'5.7','Each step shows the median of five repeated measurements at each tolerance. Vertical coordinates already normalized by ||g||. The exact zero gap uses a linear segment below 1e-15. The initial relative minimum is 1. Gap lines and markers for the reconstruction term are independent. Tolerance symbols alternate to distinguish coincident curves.')
def fig58():
    t=diagnostic()
    f,axes=diagframe(351,431)
    # On span(g), delta_0=|q-1|, q=||Sg||^2/||g||^2. Thus the normalized
    # bound at k=0 is sqrt((2*q-q**2)/(1-delta_0**2)) = 1.
    first=t[t.step==1]
    q=(first.rho/first.sketch_residual)**2
    assert len(first)==90 and (np.abs(q-1)<1).all()
    np.testing.assert_allclose((2*q-q**2)/(1-(q-1)**2),1.)
    steps=np.arange(17)
    for j,ax in enumerate(axes):
        v=t[t['case']==('poisson' if j%2==0 else 'jordan')]
        if j<2:
            k=v[(v.eps_b==1e-12)&(v.eps_x==1e-12)].groupby('step')
            assert (k.size()==5).all()
            u=k[['true_residual','bound_412']].median()
            yaxis(ax,10.**np.arange(-4 if j==0 else -2,1),
                  (4.5e-5 if j==0 else .0031,1.55),'Relative residual',True,True)
            assert u.index.tolist()==list(steps[1:])
            line(ax,steps,np.r_[1.,u.true_residual],SQUARE,'True transformed residual',size=3.1,at=(1,2))
            line(ax,steps,np.r_[1.,u.bound_412],TRI,'Joint bound (4.12)',size=3.75,ls=DASH,hollow=True,at=(2,2))
        else:
            k=v.groupby('step').ratio
            assert (k.size()==45).all()
            u=k.quantile([.5,.95]).unstack()
            yaxis(ax,[1,1.2,1.4,1.6,1.8],(.95,1.89),'Bound / true residual')
            assert u.index.tolist()==list(steps[1:])
            line(ax,steps,np.r_[1.,u[.5]],TRI,'Median',size=3.1,at=(1,1))
            line(ax,steps,np.r_[1.,u[.95]],SQUARE,'95th percentile',hollow=True,size=3.05,at=(1,1))
            ax.axhline(1,color=K,lw=.65,ls=DASH,label='Equality')
        initial_point(ax,1)
    shared(f,n=2)
    shared(f,axes[2].get_legend_handles_labels()[0],n=3,top=176)
    save(f,'5.8','Two fixed-tolerance panels use the median of five observations per step. Each ratio panel summarizes all 45 observations per step. Exact initialization equals 1, excluded from all 1440 measured checks.')

HIGH=[('recent_fixed',DIAM,r'$\ell=1$, fixed'),('recent_history',CIRC,r'$\ell=1$, history'),
      ('select_fixed',SQUARE,'Select, fixed'),('select_history',TRI,'Select, history')]
def highdim():
    d=pd.concat([csv('highdim/a100/curves'),csv('highdim/preconditioned/curves')],ignore_index=True)
    final=d.sort_values('step').groupby(['case','variant','seed']).tail(1)
    assert len(final)==80 and (final.residual<=1e-6).all() and (final.sketch_residual<=1e-6).all()
    d=d[d.seed==20261114]
    assert len(d)==176 and d.kind.value_counts().to_dict()=={"initial":16,"offline":128,"solver_check":32}
    for _,u in d.groupby(['case','variant']):
        assert np.all(np.diff(u.seconds)>0) and u.step.tolist()==list(range(len(u)))
        assert u.seconds.iloc[0]==0 and u.residual.iloc[0]==1 and u.residual.iloc[-1]<=1e-6
        u=u[u.step>0]
        for key in ['basis','solution']:
            np.testing.assert_array_equal(u[key+'_rank'],u[[key+f'_r{i:02d}' for i in range(1,20)]].max(axis=1))
    return d
def highline(ax,u,col,i,xcol='seconds',mark=None):
    style=HIGH[i][1]
    assert u[xcol].iloc[0]==0 and u[col].iloc[0]==(1 if col=='residual' else 0)
    if mark is None: mark=(1,1)
    line(ax,u[xcol],u[col],style,HIGH[i][2],ls=[DASH,'-',(0,(2.4,1.6)),'-'][i],
         at=mark,hollow=i in [0,2],size=[3.55,2.9,3.15,3.65][i],lw=.86)
def fig59():
    d=highdim()
    f,axes=frame(335,2,width=454,left=36,right=7,gx=32,top=37,gy=46,bottom=27)
    for j,(ax,k,nm) in enumerate(zip(axes,['neumann','repair','markov','convection'],
              ['Neumann-Poisson','Machine repair (projected)','Coupled Markov chain (PC)','Convection-diffusion (PC)'])):
        title(ax,j,nm)
        residual(ax,"Relative residual" if not j%2 else None,1.8e-7,6)
        ax.axhline(1e-6,color='#4a4a4a',ls=DASH,lw=.67)
        xaxis(ax,*[([0,.25,.5,.75,1,1.25],(0,1.32)),([0,.2,.4,.6,.8],(0,.83)),
                      ([0,4,8,12,16],(0,19.65)),([0,1,2,3],(0,3.22))][j],'Time (s)')
        if j==2:
            ins=ax.inset_axes([.49,.60,.48,.36])
            xaxis(ins,range(4),(0,3.2))
            yaxis(ins,[1e-4,1e-2,1],(5e-6,2.45),None,True,True)
            ins.tick_params(axis='both',labelsize=7.6,pad=1.6,length=2)
        for i,(v,_,_) in enumerate(HIGH):
            u=d[(d['case']==k)&(d.variant==v)].sort_values('step')
            highline(ax,u,'residual',i)
            if j==2: highline(ins,u[u.step<4],'residual',i)
        initial_point(ax,1)
        if j==2: initial_point(ins,1)
    shared(f)
    save(f,'5.9','First paired run of 16 traces, 176 records. Times exclude offline diagnostics. Inset in (c) shows the first three steps.',axes=list(axes))
def fig510():
    d=highdim()
    f,axes=frame(369,3,width=418,left=36,right=7,gx=37,top=37,gy=29,bottom=28)
    for j,ax in enumerate(axes):
        right=j%2
        k='convection' if right else 'markov'
        col=['residual','basis_rank','solution_rank'][j//2]
        title(ax,j,[['Coupled Markov chain','Convection-diffusion'][right],
                    r'Basis vector $v_k$',r'Iterate $\widehat{x}_k$'][j//2])
        if j<2:
            residual(ax,"Relative residual" if not right else None,1.72e-7,6)
            ax.axhline(1e-6,color='#4a4a4a',ls=DASH,lw=.67)
        else:
            ticks=[[0,32,64,96,128],[0,64,128,192,256],[0,16,32,48,64],[0,40,80,120,160]][j-2]
            yaxis(ax,ticks,(0,1.10*ticks[-1]),None if right else 'Maximum TT rank')
        stop=7 if right else 4
        xaxis(ax,range(stop+1),(0,1.04*stop),r'Correction step $k$' if j>=4 else None)
        v=d[d['case']==k].sort_values('step')
        for i,(method,st,_) in enumerate(HIGH):
            u=v[v.variant==method]
            highline(ax,u,col,i,'step',[])
            if j==4: assert u.solution_rank.tolist()==[0,12,34,64,65]
            # Coincident values keep their true abscissae. Rotate markers
            # across successive observations to expose the overlapping curves.
            idx=[]
            for h,(_,row) in enumerate(u.iterrows()):
                if row.step==0: continue
                at=v[v.step==row.step]
                near=at[abs(at[col]-row[col])<=.045*row[col]]
                same=[z for z,_,_ in HIGH if z in set(near.variant)]
                if method==same[(h if j<2 else h-1)%len(same)]: idx.append(h)
            if idx: line(ax,u.step,u[col],st,ls='none',at=idx,size=3.65,hollow=i in [0,2],z=5)
        initial_point(ax,1 if j<2 else 0)
    shared(f)
    save(f,'5.10','Same measured preconditioned runs as Figure 5.9, horizontal axis k throughout. At k=0 the recorded rank fields denote an empty basis and the zero iterate. All four Markov solution rank sequences coincide. Symbols alternate on overlapping traces.')



def fig511():
    # Use just the six-panel time-to-accuracy plot. The standalone AMEn
    # reporting command also writes summaries into the input directory.
    root = D / 'highdim/amen_equal'
    records = amen_scale_plot.load(root)
    dimensions = [4, 8, 12, 16, 20]
    sizes = [4, 8, 16, 32]
    grid = [(20, d) for d in dimensions] + [(n, 5) for n in sizes]
    expected = {(case, method, n, d) for case in amen_scale_plot.CASES
                for method in amen_scale_plot.METHODS for n, d in grid}
    assert set(records) == expected
    for run in records.values():
        assert set(run) == {20261114, 20261115, 20261116}
        assert all(t is not None for t in run.values())
    for row in amen_scale_plot.read_records(root):
        record_source(root / row['file'])

    with mpl.rc_context(ORIGINAL_STYLE):
        drawn = amen_scale_plot.draw(QA, 'd', 20, dimensions, records, n_grid=(5, sizes))
    if not drawn:
        raise ValueError("No measurements for the AMEn comparison")
    tag = FIGURES['5.11'][0]
    for ext in ('pdf', 'png', 'svg', 'alignment.json'):
        dest = OUT if ext == 'pdf' else QA
        (QA / ('time_d.' + ext)).replace(dest / (tag + '.' + ext))
    write_sources(tag, '5.11', 'Median time to relative solution error at most 1e-6. '
                  'Three seeds per point, 54 points across six panels.')
    print('5.11', tag, 'PASS', flush=True)


# These filenames match the graphics included in the English manuscript.
FIGURES = {
    '3.1': ('row_kr_zh', fig31),
    '3.2': ('ttstack_network_compact_zh', fig32),
    '5.1': ('convection_columns', fig51),
    '5.2': ('ttstack_distortion', fig52),
    '5.3': ('ttstack_rank_sweep', fig53),
    '5.4': ('neumann_sketches_12pow7', fig54),
    '5.5': ('neumann_storage', fig55),
    '5.6': ('history_width', fig56),
    '5.7': ('direct_gap', fig57),
    '5.8': ('joint_bound', fig58),
    '5.9': ('highdim_all_cases', fig59),
    '5.10': ('highdim_preconditioned', fig510),
    '5.11': ('amen_scaling', fig511),
    '5.12': ('overflow_comparison', fig512),
    '5.13': ('overflow_rank_diagnostic', fig513),
    '5.14': ('overflow_sizes', fig514),
}
