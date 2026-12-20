"""Export all observations and figures; no failed-run exclusions."""
import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import argparse,json,math,html,sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
SKILL=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tag',default='final_once');args=ap.parse_args()
    out=ROOT/'output/experiments/tt_m7_comparison_20261114'/args.tag
    cfg=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    op=json.loads((out/'operator_audit.json').read_text(encoding='utf-8'))
    # Old protocols have only period=10. Never infer a final run from its folder name.
    arms=cfg.get('arms',['plain','m7_every10'] if cfg.get('period')==10 else [])
    if not arms or not set(arms)<={'plain','m7_every10','m7_final'} or {'m7_every10','m7_final'}<=set(arms):
        raise ValueError('Missing or inconsistent M7 schedule in protocol.json')
    periodic='m7_every10' in arms
    projected='m7_every10' if periodic else 'm7_final'
    title_en='Periodic M7 correction' if periodic else 'Single final M7 projection'
    title_zh='每 10 步 M7 修正（历史模式）' if periodic else '末次重构后一次 M7 投影'
    if arms==['plain']:
        title_en,title_zh='Plain TT-sDGMRES','无投影基线'
    summaries=[];history=[];actions=[];arnoldi=[]
    for folder in sorted(out.glob('*_r*')):
        if not (folder/'summary.json').exists():continue
        s=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        if s['arm'] not in arms or folder.name!=f"{s['arm']}_r{s['repeat']}":
            raise ValueError(f'Run disagrees with the M7 schedule: {folder}')
        if s['arm']=='m7_final' and (s['m7_calls']>1 or
                (s['status']!='failed' and (s['m7_calls']!=1 or s.get('last_event')!='post_m7'))):
            raise ValueError(f'Invalid one-shot projection record: {folder}')
        row={k:v for k,v in s.items() if k not in ('last_metrics','local_round_stats','final_round_stats','failure')}
        row.update(s['last_metrics'])
        row.update(failure_phase=s['failure']['phase'] if s['failure'] else '',
                   failure_message=s['failure']['error'] if s['failure'] else '')
        row['A_equivalent_actions']=s['A_actions']+s['A_fused_layers']
        row['projection_fraction']=s['projection_seconds']/s['online_seconds']
        summaries.append(row)
        log=folder/'history.jsonl'
        records=[json.loads(z) for z in log.read_text(encoding='utf-8').splitlines()] if log.exists() else []
        if any(z['arm']!=s['arm'] or z['repeat']!=s['repeat'] for z in records):
            raise ValueError(f'Mixed run histories: {folder}')
        if s['arm']=='m7_final' and any(z['m7_calls'] for z in records[:-1]):
            raise ValueError(f'Projection during an outer iteration: {folder}')
        history.extend(records)
        for a in json.loads((folder/'m7_actions.json').read_text(encoding='utf-8')):
            ar=dict(arm=s['arm'],repeat=s['repeat'],**{k:v for k,v in a.items() if k!='round_stats'})
            ar['outer_iteration']=a['outer_iteration'] if 'outer_iteration' in a else cfg['period']*a['call']
            ar['outer_iteration_derived_from_call']='outer_iteration' not in a
            actions.append(ar)
        for a in json.loads((folder/'arnoldi_audit.json').read_text(encoding='utf-8')):
            arnoldi.append(dict(arm=s['arm'],repeat=s['repeat'],**a))
    if not summaries or not history:
        raise ValueError('No recorded iterate for this experiment')
    summary=pd.DataFrame(summaries);h=pd.DataFrame(history);act=pd.DataFrame(actions)
    if not periodic:
        # Both arms are evaluated at the delivered endpoint, including its checks.
        # Intermediate unprojected diagnostics are retained only for the plot.
        times=summary.set_index(['arm','repeat'])
    summary.to_csv(out/'summary.csv',index=False,encoding='utf-8-sig')
    h.to_csv(out/'history_raw.csv',index=False,encoding='utf-8-sig')
    act.to_csv(out/'m7_actions_raw.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(arnoldi).to_csv(out/'arnoldi_raw.csv',index=False,encoding='utf-8-sig')
    targets=[]
    # Scheduled M7 must finish before its iterate counts as a target hit.
    # Pre-M7 observations are diagnostic only, never speedup evidence.
    for (arm,rep),g in h.groupby(['arm','repeat']):
        if not periodic:
            row=times.loc[(arm,rep)]
            g=g.iloc[-1:] if row.status!='failed' else g.iloc[:0]
        for metric,limits in [('drazin_relative_error',[1e-2,1e-3,1e-4,1e-6]),
                               ('true_transformed_residual',[1e-4,1e-6,1e-8])]:
            for limit in limits:
                ok=g[(g[metric]<=limit)&(g.event!='pre_m7')]
                targets.append(dict(arm=arm,repeat=rep,metric=metric,target=limit,
                                    reached=bool(len(ok)),
                                    seconds=(ok.iloc[0]['elapsed_online_seconds'] if periodic else
                                             row.online_seconds) if len(ok) else np.nan,
                                    iteration=ok.iloc[0]['iteration'] if len(ok) else np.nan))
    t=pd.DataFrame(targets);t.to_csv(out/'time_to_targets.csv',index=False,encoding='utf-8-sig')
    paired=[]
    for rep in range(1,cfg['repeats']+1):
        for metric,limit in [('drazin_relative_error',1e-2),('drazin_relative_error',1e-3),
                             ('true_transformed_residual',1e-4),('true_transformed_residual',1e-6),
                             ('true_transformed_residual',1e-8)]:
            z=t[(t.repeat==rep)&(t.metric==metric)&(t.target==limit)]
            if len(z)!=2: continue
            b=z[z.arm=='plain'].iloc[0];m=z[z.arm==projected].iloc[0]
            valid=bool(b.reached and m.reached)
            paired.append(dict(repeat=rep,metric=metric,target=limit,both_reached=valid,
                               plain_seconds=b.seconds,m7_seconds=m.seconds,
                               speedup_plain_over_m7=b.seconds/m.seconds if valid else np.nan))
    pd.DataFrame(paired).to_csv(out/'paired_time_to_targets.csv',index=False,encoding='utf-8-sig')
    figs=out/'figures';figs.mkdir(exist_ok=True)
    contract=dict(question=f"{title_en} at {cfg['n']}^{cfg['d']}",
        archetype='quantitative grid',backend='python',replicates=f"{cfg['repeats']} seeds, all runs retained",
        evidence=['Drazin error vs online time','Transformed backward error vs online time',
                  'Generalized-null component vs iteration','True transformed residual vs iteration'],
        floor='Null error values below 1e-17 are shown at 1e-17, raw values unchanged',
        inference='A failed endpoint is not a successful time-to-solution; no extrapolation',
        export='11.4x7.9 inch display figure, PDF/SVG editable text, PNG 300 dpi, font>=9 pt')
    (figs/'figure_contract.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':12,
        'axes.labelsize':11,'legend.fontsize':11,'pdf.fonttype':42,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(11.4,7.9))
    fig.subplots_adjust(left=.095,right=.975,bottom=.17,top=.82,wspace=.29,hspace=.43)
    panels=[('drazin_relative_error','elapsed_online_seconds','Relative Drazin solution error','Online time (s)'),
            ('transformed_backward_error','elapsed_online_seconds','Transformed backward error','Online time (s)'),
            ('null_relative_error','iteration','Generalized-null component / reference norm','Outer iteration'),
            ('true_transformed_residual','iteration','True transformed relative residual','Outer iteration')]
    colors={'plain':'#333333',projected:'#7E4C99'}
    labels={'plain':'TT-sDGMRES',projected:title_en}
    handles=[]
    for ai,(ax,(metric,xkey,title,xlabel)) in enumerate(zip(axes.flat,panels)):
        for arm in arms:
            for rep in range(1,cfg['repeats']+1):
                g=h[(h.arm==arm)&(h.repeat==rep)]
                if g.empty:continue
                row=summary[(summary.arm==arm)&(summary.repeat==rep)].iloc[0]
                if not periodic and row.status!='failed' and xkey=='elapsed_online_seconds':
                    g=g.copy()
                    g.loc[g.index[-1],xkey]=row.online_seconds
                if xkey=='elapsed_online_seconds' and row.online_seconds>g[xkey].iloc[-1]:
                    held=g.iloc[-1].copy();held[xkey]=row.online_seconds
                    g=pd.concat([g,pd.DataFrame([held])],ignore_index=True)
                vals=np.maximum(g[metric].to_numpy(),1e-17)
                line,=ax.plot(g[xkey],vals,color=colors[arm],lw=1.5 if rep==1 else 1.,
                    alpha=1 if rep==1 else .45,ls='-' if rep==1 else ('--' if rep==2 else ':'),
                    label=labels[arm] if rep==1 else None)
                if ai==0 and rep==1: handles.append(line)
                marker='o' if row.status=='converged_transformed_residual' else 'x'
                ax.plot(g[xkey].iloc[-1],vals[-1],marker=marker,color=colors[arm],ms=7,
                        markerfacecolor='none',markeredgewidth=1.4,ls='none')
        ax.set_yscale('log');ax.set_title(title,loc='left',pad=12)
        ax.set_xlabel(xlabel,labelpad=6);ax.grid(axis='y',alpha=.18);ax.set_xlim(left=0)
        ax.text(-.115,1.075,'abcd'[ai],transform=ax.transAxes,fontweight='bold',fontsize=13)
        if metric=='true_transformed_residual':ax.axhline(cfg['tol'],color='#777777',ls=':',lw=1)
    fig.suptitle(f"{title_en} at {cfg['n']}^{cfg['d']} = {cfg['N']:,} unknowns",x=.095,ha='left',y=.985,fontsize=17)
    fig.text(.095,.935,f"Zero initial guess | TT-round 1e-8 | OTTS: 480 rows | Seeds: {cfg['repeats']}",fontsize=11,color='#555555')
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.085,.91),ncol=2,frameon=False)
    fig.text(.095,.025,'All runs shown. Circle: residual target met; cross: failed or resource-limited endpoint.\n'
             'Online time includes M7 and true-residual checks; offline oracle audits are excluded.\n'
             f"Null components below 1e-17 are displayed at 1e-17. M7 uses at most {cfg['function_dim']} Arnoldi steps.",
             fontsize=9,color='#555555',linespacing=1.4,va='bottom')
    require_matplotlib_panel_alignment(fig,json_out=str(figs/'comparison.alignment.json'),
        overlay_svg=str(figs/'comparison.alignment.svg'),tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(figs/'comparison.pdf')
    fig.savefig(figs/'comparison.svg')
    fig.savefig(figs/'comparison.png',dpi=300)
    plt.close(fig)
    describe=[]
    for arm,g in summary.groupby('arm'):
        describe.append(dict(method=arm,runs=len(g),converged=int((g.status=='converged_transformed_residual').sum()),
          median_online_seconds=float(g.online_seconds.median()),
          median_projection_seconds=float(g.projection_seconds.median()),
          median_drazin_error=float(g.drazin_relative_error.median()),
          max_null_error=float(g.null_relative_error.max())))
    (out/'aggregate.json').write_text(json.dumps(describe,indent=2),encoding='utf-8')
    a=summary[summary.arm=='plain'];b=summary[summary.arm==projected]
    completed_a=int((a.status=='converged_transformed_residual').sum())
    completed_b=int((b.status=='converged_transformed_residual').sum())
    result_text=f'基线 {completed_a}/{len(a)} 次达到共同残差停止阈值，M7 版本 {completed_b}/{len(b)} 次达到。'
    if completed_a==len(a)==completed_b==len(b)==cfg['repeats']:
        ratio=float(a.online_seconds.median()/b.online_seconds.median())
        result_text+=f'两组总在线时间中位数分别为 {a.online_seconds.median():.3f} 秒和 {b.online_seconds.median():.3f} 秒，速度比（基线/M7）为 {ratio:.4f}。'
    else:
        result_text+='由于存在未完成运行，不能用终止耗时之比报告完整求解加速。'
    cols=['arm','repeat','status','attempted_iterations','last_completed_iteration','online_seconds','projection_seconds',
          'drazin_relative_error','null_relative_error','true_transformed_residual','max_tt_rank','tt_rounds','m7_calls']
    details=summary[cols].to_html(index=False,float_format=lambda x:f'{x:.6g}',escape=True)
    m7stats=f'M7 共调用 {len(act)} 次；'
    if len(act):
        m7stats+=f'小投影为恒等作用 {int(act.small_filter_identity.fillna(False).sum()) if "small_filter_identity" in act else 0} 次；'
        m7stats+=f'函数作用失败 {int((act.status=="failed").sum())} 次。'
    if periodic:
        schedule='历史模式在第 10、20、30…步修正当前解，随后更新基点和草图右端。非整十步结束时不追加修正。'
        timing='历史模式统计首次观测到目标的时间，投影前诊断不计入。'
    else:
        schedule='M7 只在外层求解结束且末次重构成功后执行一次。随后按返回向量重算草图和真实变换残差，复核不通过时不再迭代。'
        timing='两组均按返回解评价各目标，计入末次核验用时。中间点表示未投影解的诊断值。'
    if arms==['plain']:
        schedule='本组未开启 M7。'
    report=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{cfg['n']}^{cfg['d']} TT-sDGMRES · {title_zh}</title>
<style>body{{font:16px/1.8 "Microsoft YaHei",sans-serif;max-width:1240px;margin:35px auto;padding:0 24px;color:#222}}table{{border-collapse:collapse;font-size:12px;display:block;overflow:auto}}td,th{{padding:7px;border:1px solid #ddd}}img{{max-width:100%}}code{{background:#f4f4f4}}h2{{margin-top:34px}}</style>
<h1>{cfg['n']}^{cfg['d']} TT-sDGMRES · {title_zh}</h1>
<p><strong>{result_text}</strong></p>
<p>本报告记录实际完成的全部运行。问题维度为 {cfg['N']:,}，正式求解和诊断全程使用 TT 核；程序禁止大型张量 dense() 调用。小规模代数验证允许构造 16 维稠密参考。</p>
<h2>算例与统一参数</h2>
<p>A 为 {cfg['d']} 维 Neumann 路径图 Laplacian 的 Kronecker 和，按 4d 缩放。每个局部矩阵 {cfg['n']}×{cfg['n']}，MPO 秩 2。算子对称半正定、连通，只有一个半单零特征值，因此 index=1。该试验检验这一明确的对称算例，不能外推到一般非对称或高指数问题。</p>
<p>谱隙 g={op['gap']:.12g}，谱上界 U={op['spectral_max']:.12g}，移位 σ=g/2={op['sigma']:.12g}。在线 M7 使用这些边界，不使用零空间基或 Drazin 解。离线精确投影为 P=I−qqᵀ，仅用于核验。</p>
<p>沿用原算例生成器：x_D 是三个混合余弦模态秩一项之和，归一化后最大 TT 秩 3；b=A x_D+0.1q，故普通方程不相容，A^D b=x_D。两组均用零初值、相同问题、相同配对草图与截断种子。</p>
<ul><li>外层与辅助正交 TTStack：各 480 行，块秩 R=8、块数 P=60；q=4 的 sketch-and-select 不完全正交化。</li>
<li>外层 KRP 随机自适应 TT-round 容差 1e-8；抽样块 8、增量 8、验证样本 16、安全系数 0.5；没有确定性回退。</li>
<li>不重启，最多 {cfg['maxit']} 步；两组同时满足草图与真实变换相对残差 ≤1e-8 才停止。解误差和零空间 oracle 不参与停止。</li>
<li>存储秩上限 {cfg['rank_cap']}，外层基存储上限 {cfg['basis_bytes']//1024**2} MiB；每次运行在线软时限 {cfg['seconds']:g} 秒，函数单次软时限 90 秒。限制导致的失败全部保留。</li>
<li>{schedule} 函数 Krylov 维数上限 {cfg['function_dim']}，内部 TT-round 容差为 {cfg['function_round_eps']:g}，输出再按共同容差 1e-8 截断。</li></ul>
<h2>M7 与迭代关系的一致性</h2>
<p>M7 用 TT-Arnoldi 近似 (x+sign(A−σI)x)/2。内层作两遍完全正交化，只对小 Hessenberg 矩阵计算移位符号函数。固定维数无法保证精度。如果所有 Ritz 值的实部都大于 σ，小矩阵投影为恒等作用。</p>
<p>外层 Arnoldi 缺陷每 10 步通过实际 TT 核核验：‖Av_k−Σ h_ik v_i−h_next v_next‖/‖Av_k‖。TT 截断缺陷不会假设为零。{m7stats}</p>
<h2>全部结果</h2>{details}
<p>表中耗时包括草图建立、求解、解重构、M7 和共同的真实残差检查；精确解/零空间及 Arnoldi 事后审计另外计时。失败运行的时间是消耗预算，不能作为成功达到目标的时间。不同随机种子构成配对重复，执行顺序按重复交替。</p>
<p>误差指标对应最后可用的重构解，其步数由 last_completed_iteration 指明；attempted_iterations 记录实际尝试步数。发生在两次记录之间的失败不被补写成成功结果。</p>
<img src="figures/comparison.png" alt="全部重复的收敛与污染曲线">
<h2>如何解读</h2>
<p>{timing} 详见 time_to_targets.csv 与 paired_time_to_targets.csv。任一组未达到目标时，速度比留空。</p>
<p>若零空间误差远小于正确空间误差，即使使用精确零空间投影，当前 Drazin 误差也主要受正确空间误差控制。这里 P 是正交投影，离线正确空间误差等于精确投影后的 Drazin 误差。近似投影的输入/输出污染比只能衡量已观测向量，不能证明一般收敛性。</p>
<p>本例有正交误差分解 E_D²=E_R²+E_0²。精确投影把 E_0 变为零，保留 E_R；因此在 E_0 远小于 E_R 时，对当前解误差的改善很小。对当前这种只修正解、保留搜索基的实现，精确投影还满足 A²Px=A²x，不改变变换残差。近似投影可能扰动正确空间，必须另行核验，不能默认其作用等于精确 P。</p>
<p>本次实现采用普通函数 Krylov，没有预先提供临界特征向量。正式实验保留其固定维数误差、恒等过滤器和函数失败。结果只能评价该实现、该算例和该预算；不能据此否定所有符号投影算法。</p>
<h2>指标定义</h2><ul>
<li>Drazin 误差：‖x−x_D‖/‖x_D‖；广义零空间误差：‖Qx‖/‖x_D‖；正确空间误差：‖P(x−x_D)‖/‖x_D‖。</li>
<li>真实变换残差：‖A(b−Ax)‖/‖Ab‖。</li>
<li>变换系统范数型后向误差：‖Ab−A²x‖/(‖A²‖‖x‖+‖Ab‖)。这针对 A²x=Ab 的无结构扰动；不是原算子 A 的结构化后向误差。</li>
<li>普通方程后向误差：‖b−Ax‖/(‖A‖‖x‖+‖b‖)。右端含 0.1q，此指标不应期待趋零。</li>
<li>投影作用误差：‖M7(x)−Px‖/‖x‖，只离线计算；函数 Krylov 维数和实际 A 作用次数另列。</li>
<li>A_actions 为显式算子作用，含函数 Krylov 与停止核验；A_fused_layers 为直接收缩中每个 SA²v 的两个算子层。两者相加报告等价 A 次数，但直接收缩不等于实际调用两次 matvec。审计次数单列。</li>
<li>最大 TT 秩统计求解器实际保留/截断输出，包括函数内层；未将全维矩阵秩混入。TT-round 次数包括失败调用。</li></ul>
<h2>代码、记录和来源</h2>
<p>run.py 运行、test_engine.py 小规模验证、analyze.py 导出结果。protocol.json 冻结参数与源码哈希，executed_sources 保存求解启动时的源码快照；分析和绘图以最终交付脚本为准。candidate_tt_cores.npz 保存全部测量点的 TT 核。history_raw.csv、summary.csv、m7_actions_raw.csv、arnoldi_raw.csv 保留原始记录；失败详情在各运行 summary.json 中。</p>
<p>符号函数作用参考 <a href="https://arxiv.org/html/0704.3486v2">Bloch 等（2007）</a>；TTStack 参考 <a href="https://arxiv.org/html/2603.11009v3">Cazeaux 等（2026）</a>。正交 TTStack 与自适应迭代的实验使用不自动获得 Gaussian TTStack 的固定子空间概率保证。</p>
</html>'''
    (out/'实验报告.html').write_text(report,encoding='utf-8')
    print(summary[cols].to_string(index=False))
    print(json.dumps(describe,indent=2));print('OUTPUT',out)

if __name__=='__main__':main()
