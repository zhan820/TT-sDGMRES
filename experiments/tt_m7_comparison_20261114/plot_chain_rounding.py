"""Plot and audit the saved five-mode comparison. No solver invocation."""
import csv
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, NullFormatter, MaxNLocator
import numpy as np

from chain_rounding_comparison import OUT, validate

METHODS = {
    'sdgmres': ('sDGMRES', '#20252c', '-', 'o'),
    'qr_svd': ('TT-sDGMRES (QR + SVD)', '#188053', (0,(5,2.5)), 's'),
    'krp': ('TT-sDGMRES (original KRP)', '#bb4720', (0,(1.8,1.8)), 'D'),
    'predictive': ('TT-sDGMRES (rank prediction)', '#175cb0', (0,(6,2,1.5,2)), '^')
}
MODELS = {'markov': 'Interacting Markov chain', 'overflow': 'Overflow queue'}
NAMES = ['sDGMRES','TT-sDGMRES（QR + SVD）','TT-sDGMRES（原始 KRP）','TT-sDGMRES（历史秩预测 KRP）']
STATUS = {'converged':'收敛','iteration_limit':'步数上限','time_limit':'时间上限',
          'basis_breakdown':'基向量生成中断','rank_cap':'秩上限','tolerance_missed':'复算未达标',
          'gpu_memory_limit':'显存上限'}


def series(r, key):
    t = r['trace']
    x = np.array([0.]+[v[key] for v in t[1:]])
    y = np.array([v['residual'] for v in t])
    assert y[0]==1 and y[-1]==r['residual'] and np.all(y>0)
    assert np.all(np.diff(x)>0)
    return x,y


def curves(ax, by, key, inset=False):
    # Draw the curves first and then stagger the symbols at measured points.
    lines = {}
    for m,(label,color,style,sym) in METHODS.items():
        x,y=series(by[m],key)
        line,=ax.plot(x,y,color=color,lw=1.05 if inset else 1.55,
                      ls=style,label=label,solid_capstyle='round')
        assert np.array_equal(line.get_ydata(),y)
        lines[m]=line
    ax.figure.canvas.draw()
    marks=[]
    for j,(m,(_,color,style,sym)) in enumerate(METHODS.items()):
        x,y=lines[m].get_data()
        xy=ax.transData.transform(np.column_stack((x,y)))
        order=[]
        if x[-1]<=ax.get_xlim()[1]:
            order.append(len(x)-1)
        if not inset:
            for goal in (.12,.34,.56,.78):
                target=goal+(j-1.5)*.047
                if target>=.995:
                    continue
                order+=list(np.argsort(np.abs(x/x[-1]-target))[:2])
        else:
            order.extend(range(3,len(x)-1,6))
        selected=[]
        for i in order:
            if i==0 or x[i]>ax.get_xlim()[1]:
                continue
            normxy=ax.transAxes.inverted().transform(xy[i])
            if normxy[0]<.034 and i!=len(x)-1:
                continue
            if any(np.linalg.norm(xy[i]-v)<(9 if inset else 14) for v in marks):
                continue
            if i!=len(x)-1 and any(np.linalg.norm(xy[i]-xy[ii])<31 for ii in selected):
                continue
            selected.append(i)
            marks.append(xy[i])
        ax.plot(x[selected],y[selected],marker=sym,ms=3.35 if inset else 4.45,
                ls='none',color=color,mfc='white',mew=.85 if inset else 1.02,zorder=5)
    ax.plot([0],[1],marker='o',ms=2.8 if inset else 3.9,ls='none',color='#20252c',zorder=6)


def panel(ax, by, key, title):
    ends = [series(r,key)[0][-1] for r in by.values()]
    ax.set_yscale('log')
    ax.set_xlim(-.018*max(ends),1.035*max(ends))
    ax.set_ylim(2.4e-9,2.1)
    ax.yaxis.set_major_locator(FixedLocator(10.**np.arange(0,-9,-2)))
    ax.yaxis.set_minor_locator(FixedLocator(10.**np.arange(-1,-9,-2)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    if key=='step' and max(ends)==300:
        ax.xaxis.set_major_locator(FixedLocator(np.arange(0,301,50)))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True,steps=[1,2,2.5,5,10]))
    ax.grid(which='major',axis='y',color='0.875',linestyle=':',lw=.6)
    ax.axhline(1e-8,ls=(0,(2,2)),lw=.85,color='.37')
    ax.set_title(title,pad=8,fontsize=12.1)
    ax.set_xlabel('Iteration' if key=='step' else 'Cumulative solve time (s)',labelpad=4)
    curves(ax,by,key)
    if key=='seconds' and max(ends)/min(ends)>8:
        # Same linear time unit in the inset, with clipping at the right boundary.
        stop=float(np.ceil(1.25*min(ends)))
        zoom=ax.inset_axes([.565,.61,.388,.30])
        zoom.set_yscale('log')
        zoom.set_xlim(-.02*stop,stop)
        zoom.set_ylim(ax.get_ylim())
        zoom.yaxis.set_major_locator(FixedLocator([1,1e-4,1e-8]))
        zoom.yaxis.set_minor_locator(NullLocator())
        zoom.xaxis.set_major_locator(MaxNLocator(nbins=4,integer=True))
        zoom.tick_params(labelsize=7.25,width=.5,length=2,pad=1.6)
        zoom.set_title('First %g s'%stop,fontsize=8,pad=3)
        for p in zoom.spines.values():
            p.set_linewidth(.6)
        curves(zoom,by,key,True)


def render(records, root):
    for key,name in [('step','iterations'),('seconds','time')]:
        with plt.rc_context({'font.family':'serif','font.size':10.4,'mathtext.fontset':'stix',
                             'pdf.fonttype':42,'axes.linewidth':.85,'xtick.direction':'in',
                             'ytick.direction':'in','path.simplify':False}):
            fig,axs=plt.subplots(1,2,figsize=(10.5,4.58),dpi=120)
            fig.subplots_adjust(left=.082,right=.986,top=.771,bottom=.14,wspace=.19)
            for i,(case,title) in enumerate(MODELS.items()):
                by={r['method']:r for r in records if r['case']==case}
                if i==0:
                    axs[i].set_ylabel('True relative transformed residual',labelpad=6)
                panel(axs[i],by,key,'(%s) %s'%('ab'[i],title))
            handles=[Line2D([],[],color=c,lw=1.5,ls=l,marker=m,ms=4.45,mfc='white',label=t)
                     for t,c,l,m in METHODS.values()]
            handles.append(Line2D([],[],ls=(0,(2,2)),lw=.85,color='.37',label=r'Tolerance $10^{-8}$'))
            fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.002),
                       ncol=3,columnspacing=2.35,frameon=False,handlelength=3.1,fontsize=10.35)
            for ext in ('pdf','png'):
                fig.savefig(root/(name+'.'+ext),dpi=220)
            plt.close(fig)


def report5(records,root):
    validate(records,False)
    assert len({r['device_name'] for r in records})==1
    gpu=records[0]['device_name']
    assert gpu in ('NVIDIA L4','Tesla T4','NVIDIA T4')
    discrepancy=max(abs(r['residual']-r['dense_check']) for r in records)
    npoints=sum(len(r['trace']) for r in records)
    lines=['# 五维马尔可夫链和溢出排队模型的 TT 截断对照','',
           rf'两个模型的规模均为 $12^5=248\,832$。八组均在同一张 {gpu} 上依次运行，每组各一次，使用双精度、零初值和不重启的 sDGMRES。TT 版本在构造基和重构解时均采用所列截断方式。',
           '',f"计算环境为 PyTorch {records[0]['torch_version']} 和 CUDA {records[0]['cuda_version']}。",
           '', '![按迭代步数比较](iterations.png)','', '![按累计求解时间比较](time.png)','',
           '图中纵坐标为真实相对变换残差 $\\|A(b-Ax_k)\\|_2/\\|Ab\\|_2$。四条曲线均从 $(0,1)$ 出发，按顺序连接实测点，只标记部分采样点。时间图的局部放大图与主图取自相同的实测序列。','',
           '## 实验设置','',
           '- 每组最多 300 步或 1000 秒净求解时间。在运算边界检查时间。真实残差和草图残差均不超过 $10^{-8}$ 时判定收敛。',
           '- 两个独立的正交 TTStack 草图各有 480 行，块秩 8。每步按辅助最小二乘系数的绝对值选取至多 4 个历史方向。问题种子 20261121，算法种子 20261114。',
           '- 马尔可夫链的构基与重构容差均为 $10^{-8}$，溢出排队模型均为 $10^{-6}$。五维模型的 TT 秩上限为 144。',
           '- 净求解时间包含初始化、草图构造、选基、截断、重构和必要的停止检验。额外诊断和停止后的全向量复核分别列出，预热不计时。中间 TT 采样点的时间记录在解重构后，本次验停开销计入后续时间。收敛或达到步数上限时的终点包含完整验停开销。',
           '- 确定性方法对各项作 QR 合并后统一作截断 SVD。原始 KRP 在 CPU 上生成随机因子，每次增补 8 列。历史秩预测 KRP 在 GPU 上生成随机因子，使用批量 QR，按上一次的秩预估采样列数，每次增补 32 列。两者的耗时差反映了整套实现的差异。','']
    hits=[]
    for case,title in zip(MODELS,('相互作用马尔可夫链','溢出排队模型')):
        by={r['method']:r for r in records if r['case']==case}
        lines += ['## '+title,'','|方法|步数|净时间（秒）|额外诊断（秒）|终值复核（秒）|重构前残差|终值残差|峰值 TT 秩|停止原因|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---|']
        for k,m in enumerate(METHODS):
            r=by[m]
            lines.append(f"|{NAMES[k]}|{r['steps']}|{r['online']:.3f}|{r['extra']:.3f}|{r['verification_seconds']:.3f}|"
                         f"{r['trace'][-1]['before_round']:.4e}|{r['residual']:.4e}|{r['peak_rank'] or '—'}|{STATUS.get(r['status'],r['status'])}|")
        lines+=['','### 首次观测到指定精度的净求解时间（秒）','',
                '|方法|$10^{-2}$|$10^{-3}$|$10^{-4}$|$10^{-5}$|$10^{-6}$|$10^{-7}$|$10^{-8}$|',
                '|---|---:|---:|---:|---:|---:|---:|---:|']
        for k,m in enumerate(METHODS):
            r=by[m]
            values=[NAMES[k]]
            for exponent in range(2,9):
                target=10.**(-exponent)
                hit=next((t for t in r['trace'] if t['residual']<=target),None)
                values.append(f"{hit['seconds']:.4f}" if hit else '—')
                hits.append(dict(case=case,method=m,target=target,
                                 step=hit['step'] if hit else '',seconds=hit['seconds'] if hit else '',
                                 residual=hit['residual'] if hit else ''))
            lines+=['|'+'|'.join(values)+'|']
        lines += ['','仅按真实残差统计，采用首个满足该阈值的实测点，不作时间插值。空缺表示记录中没有达到该精度的点。','']
    lines += ['## 两种随机截断的采样开销','',
              '|模型|截断方式|构基扩充次数|重构扩充次数|总采样列数|净求解时间（秒）|',
              '|---|---|---:|---:|---:|---:|']
    for r in records:
        if r['method'] not in ('krp','predictive'):
            continue
        a=r['stats']['local_round_stats']
        b=r['stats']['final_round_stats']
        title='马尔可夫链' if r['case']=='markov' else '溢出排队'
        tag='原始 KRP' if r['method']=='krp' else '历史秩预测 KRP'
        lines.append(f"|{title}|{tag}|{a['basis_expansions']}|{b['basis_expansions']}|"
                     f"{a['gaussian_columns']+b['gaussian_columns']}|{r['online']:.3f}|")
    lines += ['','扩充次数统计初始采样不足后继续增补采样基的次数。总采样列数对各模的高斯因子求和，包含初始采样和检验用列。','',
              '## 数据核对','',
              f'共 {npoints} 个检查点。每个算例的算子与右端项哈希值在四种方法之间分别一致。终值残差与独立全向量复算的最大绝对差为 {discrepancy:.3e}。', '',
              '表中重构前残差使用相同的基和系数，在原空间中计算。trace.csv 中的 round_impact 为 $\\|A^2(x_k-V_k y_k)\\|_2/\\|Ab\\|_2$。它度量重构造成的残差向量变化，两个残差范数的差还与方向有关。',
              '', '[汇总](summary.csv) · [检查点](trace.csv) · [首次达到阈值](first_observed.csv) · [原始记录](records.json)']
    (root/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    with (root/'first_observed.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(hits[0]))
        w.writeheader()
        w.writerows(hits)
    with zipfile.ZipFile(root/'chains_rounding.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in ('summary.csv','trace.csv','records.json','README.md','first_observed.csv',
                  'iterations.png','time.png','iterations.pdf','time.pdf','convergence.pdf','convergence.png'):
            z.write(root/f,f)
    print(gpu, npoints, 'terminal verification', discrepancy)


if __name__=='__main__':
    data=json.loads((OUT/'records.json').read_text(encoding='utf8'))
    validate(data,False)
    render(data,OUT)
    report5(data,OUT)
