"""Black-and-white scientific figures for measured experiments 4, 6 and 7.

Figure contract: compare sketch reliability on fixed independent spaces;
show the effects of solver parameters; compare methods on coupled problems.
No observations are generated, imputed or selected to improve appearance.
Python/Matplotlib produces vector PDF/SVG and 600-dpi PNG previews.  Serif
typography follows the user's requested mathematical/SIAM-style convention.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

METHODS=('dgmres','tt_dgmres','tt_sdgmres')
LABELS={'dgmres':'DGMRES','tt_dgmres':'TT-DGMRES','tt_sdgmres':'TT-sDGMRES'}
STYLE={'dgmres':('-', 'o'), 'tt_dgmres':('--','s'), 'tt_sdgmres':('-.','^')}
SKETCHES=('KR','TTStack')
SKETCH_STYLE={'KR':('--','o'),'TTStack':('-','s')}
RUN_NOTE=''


def finite(value):
    return isinstance(value,(float,int)) and not isinstance(value,bool) and math.isfinite(value)


def scalar(row,key,default=None):
    value=row.get(key,row.get('metrics',{}).get(key,default))
    return value if finite(value) else default


def config(row,key,default=None):
    return row.get('config',{}).get(key,row.get(key,default))


def success(row):
    return bool(row.get('converged',row.get('residual_success',row.get('status')=='converged')))


def experiment(row):
    value=str(row.get('experiment','')).lower()
    if value in ('4','experiment4','sketch','sketch_fidelity','reliability'): return 4
    if value in ('6','experiment6','parameters','parameter','parameter_sensitivity'): return 6
    if value in ('7','experiment7','applications','application','coupled'): return 7
    raise ValueError('Unrecognized experiment field: '+value)


def sketch_name(row):
    value=str(row.get('sketch_kind',row.get('sketch',row.get('method','')))).lower()
    if value in ('kr','khatri_rao','khatri-rao','gaussian_kr'): return 'KR'
    if value in ('ttstack','tt_stack','orthogonal_ttstack','tt','orthogonal'): return 'TTStack'
    raise ValueError('Unknown sketch kind '+value)


def order(row): return int(row.get('order',row.get('d')))
def rows_count(row): return int(row.get('s',row.get('sketch_rows',config(row,'sketch_rows',0))))
def display_case(row):
    value=str(row.get('case_id','case'))
    return re.sub(r'_(timing|trace)$','',value) if row.get('phase')=='smoke' else value


def display_phase(row):
    if row.get('phase')=='smoke':
        return 'trace' if str(row.get('case_id','')).endswith('_trace') else 'timing'
    return row.get('phase')


def case_order(rows): return sorted(set(display_case(r) for r in rows))
def safe(value): return re.sub(r'[^A-Za-z0-9_-]+','_',str(value)).strip('_') or 'case'
def dump(path,value): Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def fmt(value): return f'{value:.4g}' if finite(value) else '—'


def load_rows(folder):
    paths=sorted((folder/'records').rglob('*.json'))
    if not paths:
        paths=sorted(p for sub in ('experiment4','experiment6','experiment7','exp4','exp6','exp7')
                     for p in (folder/sub/'records').rglob('*.json'))
    rows=[]
    for path in paths:
        row=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(row,dict) or 'experiment' not in row: continue
        row=dict(row,_source_record=str(path.relative_to(folder)))
        row['_experiment_number']=experiment(row)
        if row['_experiment_number']==4:
            row['_sketch_name']=sketch_name(row)
            row['_order']=order(row)
            row['_sketch_rows']=rows_count(row)
            row.setdefault('distortion',row.get('distortion_squared'))
            row.setdefault('embedding_success',row.get('embedding_pass'))
            row.setdefault('ls_residual_ratio',row.get('true_to_sketch_ratio'))
        rows.append(row)
    return rows


def flattened(row):
    result={k:v for k,v in row.items() if k not in ('history','true_history','model_history','metrics')}
    result.update({k:v for k,v in row.get('metrics',{}).items() if k not in result})
    return result


def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v
                             for k,v in row.items()})


def setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','STIX Two Text','DejaVu Serif'],
        'mathtext.fontset':'stix','font.size':9,'axes.labelsize':9.5,'axes.titlesize':9.5,
        'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8.5,'legend.frameon':False,
        'axes.linewidth':.75,'lines.linewidth':1.2,'xtick.direction':'in','ytick.direction':'in',
        'xtick.top':True,'ytick.right':True,'axes.grid':False,'pdf.fonttype':42,
        'ps.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','savefig.facecolor':'white'})
    return plt


def auditors():
    candidates=[Path(__file__).resolve().parent,Path(__file__).resolve().parents[1]]
    if os.environ.get('NATURE_FIGURE_SCRIPTS'): candidates.insert(0,Path(os.environ['NATURE_FIGURE_SCRIPTS']))
    return next((p for p in candidates if (p/'audit_panel_alignment.py').exists()),None)


def save(fig,stem,audit):
    if RUN_NOTE: fig.text(.01,.006,RUN_NOTE,fontsize=7,ha='left',va='bottom')
    fig.canvas.draw()
    width,height=fig.get_size_inches()*72
    dump(str(stem)+'.axes_geometry.json',dict(width_pt=width,height_pt=height,axes=[dict(
        panel=chr(97+i),left_pt=a.get_position().x0*width,bottom_pt=a.get_position().y0*height,
        width_pt=a.get_position().width*width,height_pt=a.get_position().height*height)
        for i,a in enumerate(fig.axes)]))
    directory=auditors()
    qa=dict(typography='User-requested monochrome SIAM-style serif; no official journal compliance claim.',
            visual_review='pending',source_data='all_runs.csv; experiment-specific CSV tables')
    if directory:
        spec=importlib.util.spec_from_file_location('exp467_alignment',directory/'audit_panel_alignment.py')
        mod=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=mod
        spec.loader.exec_module(mod)
        mod.require_matplotlib_panel_alignment(fig,json_out=str(stem)+'.alignment.json',
            tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=True,strict=True)
        qa['alignment']='passed'
    else:
        qa['alignment']='pending: auditor unavailable'
        dump(str(stem)+'.alignment.json',dict(status='pending',reason='Auditor unavailable'))
    fig.savefig(str(stem)+'.pdf')
    fig.savefig(str(stem)+'.svg')
    fig.savefig(str(stem)+'.png',dpi=600)
    if audit and directory:
        for key,script,options in (
            ('source','validate_figure.py',[str(Path(__file__).resolve()),'--json']),
            ('text','audit_pdf_text.py',[str(stem)+'.pdf','--min-pt','5','--json']),
            ('collision','audit_figure_collisions.py',[str(stem)+'.pdf','--json-out',str(stem)+'.collision-audit.json'])):
            result=subprocess.run([sys.executable,str(directory/script),*options],capture_output=True,text=True,
                                  encoding='utf-8',errors='replace')
            Path(str(stem)+'.'+key+'-audit.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
            qa[key]={'exit_code':result.returncode}
            if result.returncode==1:
                if key=='source':
                    parsed=json.loads(result.stdout)
                    failures=[r for r in parsed.get('findings',[]) if r.get('level')=='FAIL']
                    if failures and all(r.get('check_id')=='FONT-FAMILY' for r in failures):
                        qa[key]['exception']='Serif requested for mathematical SIAM-style figures.'
                        continue
                dump(str(stem)+'.qa.json',qa)
                raise RuntimeError(f'{key} audit failed for {stem.name}')
    else: qa['rendered_audits']='pending: run --audit where auditors are installed'
    dump(str(stem)+'.qa.json',qa)


def grid(plt,count,height=2.35):
    cols=1 if count==1 else 2
    nr=math.ceil(count/cols)
    fig,axes=plt.subplots(nr,cols,figsize=(7.2 if cols==2 else 4.0,height*nr+.75),squeeze=False)
    fig.subplots_adjust(left=.11 if cols==2 else .19,right=.97,bottom=.14 if nr==1 else .115,
                        top=.80 if nr==1 else .86,wspace=.38,hspace=.55)
    for i,ax in enumerate(axes.flat):
        if i<count:
            ax.annotate(chr(97+i),xy=(0,1),xycoords='axes fraction',xytext=(-29,8),
                        textcoords='offset points',fontsize=10,fontweight='bold',ha='left',va='bottom')
        else: ax.set_visible(False)
    return fig,list(axes.flat)[:count]


def quantile(values):
    import numpy as np
    return [float(x) for x in np.quantile(values,[.1,.5,.9])]


def group_series(ax,xs,groups,key,style,label,quantiles=True,positive=False):
    import numpy as np
    valid=[]
    for x,group in zip(xs,groups):
        values=[scalar(r,key) for r in group if scalar(r,key) is not None
                and (not positive or scalar(r,key)>0)]
        if values:
            lo,mid,hi=quantile(values)
            valid.append((x,lo,mid,hi))
    if not valid: return
    x,lo,mid,hi=map(np.asarray,zip(*valid))
    ls,mk=style
    ax.plot(x,mid,color='black',linestyle=ls,marker=mk,markersize=4,markerfacecolor='white',label=label)
    if quantiles:
        ax.errorbar(x,mid,yerr=[mid-lo,hi-mid],fmt='none',color='black',capsize=2,linewidth=.8)


def sketch_figures(folder,rows,plt,audit):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter
    rows=[r for r in rows if r['_experiment_number']==4]
    if not rows: return []
    ds=sorted(set(r['_order'] for r in rows))
    outputs=[]
    stats=[]
    for d in ds:
        for kind in SKETCHES:
            for s in sorted(set(r['_sketch_rows'] for r in rows if r['_order']==d)):
                group=[r for r in rows if r['_order']==d and r['_sketch_name']==kind and r['_sketch_rows']==s]
                if not group: continue
                vals=[scalar(r,'distortion') for r in group if scalar(r,'distortion') is not None]
                ratios=[scalar(r,'ls_residual_ratio') for r in group if scalar(r,'ls_residual_ratio') is not None]
                stats.append(dict(d=d,s=s,sketch=kind,recorded=len(group),valid_distortions=len(vals),
                    distortion_q10=quantile(vals)[0] if vals else None,
                    distortion_median=quantile(vals)[1] if vals else None,
                    distortion_q90=quantile(vals)[2] if vals else None,
                    success_fraction=sum(bool(r.get('embedding_success')) for r in group)/len(group),
                    ls_ratio_median=statistics.median(ratios) if ratios else None))
    write_csv(folder/'experiment4_summary.csv',stats)
    for field,ylabel,stem,log in (
        ('distortion','Squared-norm distortion','experiment4_distortion',True),
        ('embedding_success','Empirical success fraction','experiment4_success',False),
        ('ls_residual_ratio','True / sketched residual norm','experiment4_residual_reliability',True)):
        fig,axes=grid(plt,len(ds))
        for ax,d in zip(axes,ds):
            sub=[r for r in rows if r['_order']==d]
            xs=sorted(set(r['_sketch_rows'] for r in sub))
            for kind in SKETCHES:
                groups=[[r for r in sub if r['_sketch_name']==kind and r['_sketch_rows']==s] for s in xs]
                if field=='embedding_success':
                    values=[sum(bool(r.get(field)) for r in g)/len(g) if g else math.nan for g in groups]
                    ls,mk=SKETCH_STYLE[kind]
                    ax.plot(xs,values,color='black',linestyle=ls,marker=mk,markerfacecolor='white',label=kind)
                else: group_series(ax,xs,groups,field,SKETCH_STYLE[kind],kind,positive=log)
            ax.set_title(rf'$d={d}$',pad=8)
            ax.set_xlabel('Sketch rows')
            ax.set_ylabel(ylabel)
            ax.set_xticks(xs)
            if log:
                ax.set_yscale('log')
                ax.yaxis.set_minor_formatter(NullFormatter())
            else: ax.set_ylim(-.04,1.04)
            if field=='distortion': ax.axhline(.5,color='.55',linestyle=':',linewidth=.75)
            if field=='ls_residual_ratio': ax.axhline(1,color='.55',linestyle=':',linewidth=.75)
        handles=[Line2D([],[],color='black',linestyle=SKETCH_STYLE[k][0],marker=SKETCH_STYLE[k][1],
                        markerfacecolor='white',label=k) for k in SKETCHES]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.995),ncol=2)
        save(fig,folder/stem,audit);plt.close(fig);outputs.append(stem)
    return outputs


def scan(row):
    val=str(row.get('scan',row.get('parameter_scan',row.get('sweep','')))).lower()
    if val in ('block_rank','rank','block','r'): return 'block_rank'
    return 'restart_window'


def parameter_figures(folder,rows,plt,audit):
    import numpy as np
    from matplotlib.ticker import MaxNLocator,NullFormatter
    rows=[r for r in rows if r['_experiment_number']==6 and (RUN_NOTE or r.get('phase')!='smoke')]
    if not rows: return []
    outputs=[]
    sweep=[r for r in rows if scan(r)=='restart_window']
    if sweep:
        ms=sorted(set(int(config(r,'m')) for r in sweep))
        wins=sorted(set(int(config(r,'window')) for r in sweep))
        fig,axes=grid(plt,2,height=2.65)
        for ax,field,title in zip(axes,('solve_call_seconds','iterations'),('Termination time (s)','Arnoldi steps')):
            values=np.full((len(ms),len(wins)),np.nan)
            texts={}
            for i,m in enumerate(ms):
                for j,w in enumerate(wins):
                    g=[r for r in sweep if config(r,'m')==m and config(r,'window')==w]
                    v=[scalar(r,field) for r in g if scalar(r,field) is not None]
                    if v:
                        values[i,j]=statistics.median(v)
                        texts[i,j]=(f'{values[i,j]:.2g}' if field=='solve_call_seconds' else f'{values[i,j]:.0f}')
                        if not all(success(r) for r in g): texts[i,j]+='*'
            im=ax.imshow(values,cmap='Greys',aspect='auto',interpolation='nearest',vmin=0)
            lo,hi=im.get_clim()
            for i in range(len(ms)):
                for j in range(len(wins)):
                    val=values[i,j]
                    text=texts.get((i,j),'NA')
                    ax.text(j,i,text,ha='center',va='center',color='white' if finite(float(val)) and val>.55*hi else 'black',fontsize=8.5)
            ax.set_xticks(range(len(wins)),wins)
            ax.set_yticks(range(len(ms)),ms)
            ax.set_xlabel('Orthogonalization window')
            ax.set_ylabel('Restart length')
            ax.set_title(title,pad=8)
            ax.tick_params(top=False,right=False)
        fig.text(.5,.97,'Medians over seeds; * at least one run did not meet tolerance',ha='center',fontsize=8)
        stem='experiment6_restart_window'
        save(fig,folder/stem,audit);plt.close(fig);outputs.append(stem)
    ranks=[r for r in rows if scan(r)=='block_rank']
    if ranks:
        xs=sorted(set(int(config(r,'sketch_rank')) for r in ranks))
        groups=[[r for r in ranks if config(r,'sketch_rank')==rank] for rank in xs]
        fig,axes=grid(plt,2)
        for ax,key,ylabel in zip(axes,('solve_call_seconds','true_relative_residual'),('Termination time (s)','Relative transformed residual')):
            group_series(ax,xs,groups,key,('-','o'),'TT-sDGMRES',positive=key=='true_relative_residual')
            ax.set_xlabel('TTStack block rank')
            ax.set_ylabel(ylabel)
            ax.set_xticks(xs)
            if key=='true_relative_residual':
                ax.set_yscale('log');ax.yaxis.set_minor_formatter(NullFormatter())
                tol=float(config(ranks[0],'tol',1e-8));ax.axhline(tol,color='.55',linestyle=':',linewidth=.8)
            for x,g in zip(xs,groups):
                failed=[scalar(r,key) for r in g if not success(r) and scalar(r,key) is not None]
                if failed: ax.scatter([x]*len(failed),failed,marker='x',c='black',s=20,zorder=4)
        fig.text(.5,.97,'Fixed sketch size; median and 10–90% seed range; × denotes no convergence',ha='center',fontsize=8)
        stem='experiment6_block_rank'
        save(fig,folder/stem,audit);plt.close(fig);outputs.append(stem)
    return outputs


def trace_history(row):
    values=row.get('true_history',row.get('history',[]))
    if not isinstance(values,list): return []
    return [p for p in values if scalar(p,'true_relative_residual') is not None]


def application_figures(folder,rows,plt,audit):
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator,NullFormatter
    app=[r for r in rows if r['_experiment_number']==7 and (RUN_NOTE or r.get('phase')!='smoke')]
    if not app: return []
    outputs=[]
    traces=[r for r in app if display_phase(r)=='trace']
    cases=case_order(app)
    if traces:
        fig,axes=grid(plt,len(cases),height=2.35)
        for ax,case in zip(axes,cases):
            group=[r for r in traces if display_case(r)==case]
            for method in METHODS:
                matches=[r for r in group if r['method']==method]
                if not matches: continue
                row=sorted(matches,key=lambda r:(r.get('seed',0),r.get('repeat',0)))[0]
                hist=trace_history(row)
                xs=[p.get('total_arnoldi_steps',p.get('total_steps',p.get('arnoldi_step'))) for p in hist]
                ys=[p['true_relative_residual'] for p in hist]
                good=[(x,y) for x,y in zip(xs,ys) if finite(x) and finite(y) and y>0]
                if good:
                    x,y=zip(*good);ls,mk=STYLE[method]
                    ax.plot(x,y,color='black',linestyle=ls,marker=mk,markersize=3.5,
                            markerfacecolor='white',markevery=max(1,len(x)//8),label=LABELS[method])
                    if not success(row): ax.plot(x[-1],y[-1],'kx',markersize=6)
            ax.set_title(case.replace('_',' '),pad=8)
            ax.set_xlabel('Arnoldi step')
            ax.set_ylabel('Relative transformed residual')
            ax.set_yscale('log');ax.yaxis.set_minor_formatter(NullFormatter())
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
            ax.axhline(float(config(group[0],'tol',1e-8)) if group else 1e-8,color='.55',linestyle=':',linewidth=.75)
        fig.legend(handles=[Line2D([],[],color='black',linestyle=STYLE[m][0],marker=STYLE[m][1],
                     markerfacecolor='white',label=LABELS[m]) for m in METHODS],loc='upper center',
                     bbox_to_anchor=(.5,.995),ncol=3)
        stem='experiment7_convergence'
        save(fig,folder/stem,audit);plt.close(fig);outputs.append(stem)
    timing=[r for r in app if display_phase(r)=='timing']
    if timing:
        fig,axes=grid(plt,4,height=2.35)
        fields=('solve_call_seconds','peak_basis_bytes','peak_gpu_allocated_bytes','relative_solution_error')
        labels=('Termination time (s)','Peak basis storage (MiB)','Peak allocated GPU memory (MiB)','Relative solution error')
        for ax,key,ylabel in zip(axes,fields,labels):
            has_positive=any(scalar(r,key,0)>0 for r in timing)
            plotted=False
            for j,method in enumerate(METHODS):
                xs=[];mids=[];lows=[];highs=[];fails=[]
                for i,case in enumerate(cases):
                    group=[r for r in timing if display_case(r)==case and r['method']==method and r.get('seed',0)==0]
                    vals=[scalar(r,key) for r in group if scalar(r,key) is not None
                          and (not has_positive or scalar(r,key)>0)]
                    if key.endswith('_bytes'): vals=[v/2**20 for v in vals]
                    if not vals: continue
                    x=i+(j-1)*.17
                    xs.append(x);mids.append(statistics.median(vals));lows.append(min(vals));highs.append(max(vals))
                    if not all(success(r) for r in group): fails.append((x,statistics.median(vals)))
                if xs:
                    plotted=True
                    ls,mk=STYLE[method]
                    mids=np.array(mids);lows=np.array(lows);highs=np.array(highs)
                    ax.errorbar(xs,mids,yerr=[mids-lows,highs-mids],color='black',linestyle='none',
                                marker=mk,markerfacecolor='white',capsize=2,label=LABELS[method])
                    if fails: ax.scatter(*zip(*fails),marker='x',c='black',s=30,zorder=4)
            ax.set_xticks(range(len(cases)),[str(i+1) for i in range(len(cases))])
            ax.set_xlabel('Case')
            ax.set_ylabel(ylabel)
            if has_positive:
                ax.set_yscale('log');ax.yaxis.set_minor_formatter(NullFormatter())
            else:
                ax.set_ylim(-.05,.5)
                ax.set_yticks([0])
            if not plotted:
                ax.set_yticks([])
                message='No GPU allocation on CPU' if RUN_NOTE and key=='peak_gpu_allocated_bytes' else 'No finite observations'
                ax.text(.5,.5,message,transform=ax.transAxes,ha='center',va='center',fontsize=8)
        fig.legend(handles=[Line2D([],[],color='black',linestyle='none',marker=STYLE[m][1],
                     markerfacecolor='white',label=LABELS[m]) for m in METHODS],loc='upper center',
                     bbox_to_anchor=(.5,.995),ncol=3)
        stem='experiment7_cost_storage'
        save(fig,folder/stem,audit);plt.close(fig);outputs.append(stem)
    return outputs


def export_report(folder,rows,manifest):
    write_csv(folder/'all_runs.csv',[flattened(r) for r in rows])
    for number in (4,6,7): write_csv(folder/f'experiment{number}_runs.csv',[flattened(r) for r in rows if r['_experiment_number']==number])
    trace=[]
    for row in rows:
        if row['_experiment_number']==7 and display_phase(row)=='trace':
            trace.extend(dict(case_id=row.get('case_id'),method=row.get('method'),seed=row.get('seed'),**p) for p in trace_history(row))
    write_csv(folder/'experiment7_true_residuals.csv',trace)
    counts={str(n):sum(r['_experiment_number']==n for r in rows) for n in (4,6,7)}
    text=['# 实验四、六、七：测量结果','','以下仅为 CPU 小规模正确性检查，不是正式性能结果。' if RUN_NOTE else '正式记录与未完成记录均保留。',
        f'已读取 {len(rows)} 条记录：实验四 {counts["4"]} 条，实验六 {counts["6"]} 条，实验七 {counts["7"]} 条。',
        '', '## 实验四：草图可靠性','',
        '在与待测草图独立的固定残差空间上比较 KR 与 TTStack。曲线为种子中位数，误差棒为第 10—90 百分位范围，不是置信区间。经验成功率按全部已记录种子计算；阈值为范数平方失真不超过 0.5。',
        '真实残差与草图残差之比是同一固定小问题上的经验测量，不作为自适应迭代空间的独立嵌入概率保证。',
        '', '## 实验六：参数影响','',
        '热图给出各参数组种子中位数；星号表示该组至少一次未达到真实残差容差，NA 表示没有可用数值。时间统一称为终止耗时。TTStack 块秩图中草图总行数固定，误差棒为第 10—90 百分位范围。',
        '', '| 扫描 | m | 窗口 | 块秩 | 种子 | 状态 | 时间/s | Arnoldi 步 | 真实相对变换残差 |',
        '|:---|---:|---:|---:|---:|:---|---:|---:|---:|']
    for r in rows:
        if r['_experiment_number']==6:
            text.append('| '+' | '.join(map(str,[scan(r),config(r,'m'),config(r,'window'),config(r,'sketch_rank'),
                r.get('seed'),r.get('status'),fmt(scalar(r,'solve_call_seconds')),fmt(scalar(r,'iterations')),
                fmt(scalar(r,'true_relative_residual'))]))+' |')
    apps=[r for r in rows if r['_experiment_number']==7]
    text+=['','## 实验七：复杂算例综合比较','',
        '收敛图使用独立 trace 运行保存的真实变换残差。普通时间与存储图只汇总种子 0 的重复计时：中位数及最小—最大范围。额外随机种子保留于下表及 CSV，不混入计时重复区间。叉号表示未达到容差。',
        '计时若未收敛仅表示终止耗时；基的逻辑存储与 PyTorch 峰值已分配显存分别统计。',
        '算例编号：'+ '；'.join(f'{i+1} = {c}' for i,c in enumerate(case_order(apps))),
        '', '| 算例 | 方法 | 阶段 | 种子 | 重复 | 状态 | 时间/s | 基/MiB | 显存/MiB | 真实残差 | 解误差 |',
        '|:---|:---|:---|---:|---:|:---|---:|---:|---:|---:|---:|']
    for r in apps:
        basis=scalar(r,'peak_basis_bytes');gpu=scalar(r,'peak_gpu_allocated_bytes')
        text.append('| '+' | '.join(map(str,[r.get('case_id'),LABELS.get(r.get('method'),r.get('method')),r.get('phase'),
            r.get('seed'),r.get('repeat'),r.get('status'),fmt(scalar(r,'solve_call_seconds')),
            fmt(basis/2**20 if basis is not None else None),fmt(gpu/2**20 if gpu is not None else None),
            fmt(scalar(r,'true_relative_residual')),fmt(scalar(r,'relative_solution_error'))]))+' |')
    if not rows: text+=['','尚无实验记录，未生成数据图。']
    (folder/'results.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    return counts


def main():
    global RUN_NOTE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--experiment',choices=('4','6','7','all'),default='all')
    args=parser.parse_args()
    folder=args.results.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8')) if (folder/'manifest.json').exists() else {}
    rows=load_rows(folder)
    if manifest.get('formal') is False or manifest.get('run_kind')=='smoke' or (rows and all(r.get('phase')=='smoke' for r in rows)):
        RUN_NOTE='CPU correctness checks only; not formal performance results.'
    counts=export_report(folder,rows,manifest)
    plt=setup()
    outputs=[]
    if args.experiment in ('4','all'): outputs+=sketch_figures(folder,rows,plt,args.audit)
    if args.experiment in ('6','all'): outputs+=parameter_figures(folder,rows,plt,args.audit)
    if args.experiment in ('7','all'): outputs+=application_figures(folder,rows,plt,args.audit)
    if args.experiment!='all' and (folder/'figure_manifest.json').exists():
        previous=json.loads((folder/'figure_manifest.json').read_text(encoding='utf-8'))
        outputs=list(dict.fromkeys(previous.get('outputs',[])+outputs))
    data=dict(records=len(rows),experiment_counts=counts,outputs=outputs,run_note=RUN_NOTE,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        observations_generated=False,source_rows_excluded=0,
        transformations=['Log plots show only strictly positive finite values; raw values remain in CSV.',
                         'Timing main summaries use seed0 repetitions; other seeds remain in tables.',
                         'Smoke solver runs are excluded from formal timing figures; all-smoke folders render labelled CPU checks.',
                         'Sketch intervals are 10–90% empirical seed quantiles, not confidence intervals.'])
    dump(folder/'figure_manifest.json',data)
    print(json.dumps(data,ensure_ascii=False))


if __name__=='__main__': main()
