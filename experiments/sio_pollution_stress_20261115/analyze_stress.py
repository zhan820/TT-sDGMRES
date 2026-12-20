"""Stress-test evidence: measured pollution, solution error, and oblique geometry.

Figure contract: determine whether the new fixture exposes larger spectral-null
components at unchanged TT-round tolerance, then compare the two actual solvers.
Main panels separate total error, detectable residual, and null pollution.
Geometry panels disclose distance to the correct subspace, cancellation of
oblique error components, and normwise backward error. All seeds and failures
remain visible; no trajectory smoothing or target-crossing interpolation.

Structural adaptation of the previous experiment's paired-data/figure helpers.
Python only, quantitative grids, editable PDFs/300 dpi PNGs, source CSV, final
alignment and PDF text/collision audits. A figure cannot establish its own
reference accuracy; the fixture and high-precision audits are reported too.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
_spec=importlib.util.spec_from_file_location('stress_legacy_analysis',
    HERE.parent/'sio_anchor_comparison_20261115/analyze.py')
base=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
plt=base.plt


def fmt(x):
    return f'{x:.4g}' if base.numeric(x) else 'NA'


def median(values):
    values=[x for x in values if base.numeric(x)]
    return statistics.median(values) if values else None


def load_runs(root,cfg):
    # Stress summaries already contain case; preserve it without passing two
    # values to the legacy dict(case=..., **summary) expression.
    runs,raw,summaries,missing=[],[],[],[]
    for case in cfg['cases']:
        for repeat in range(1,cfg['repeats']+1):
            for arm in cfg['arms']:
                folder=root/case/f'{arm}_r{repeat}'
                if not (folder/'summary.json').exists():
                    missing.append(dict(case=case,repeat=repeat,arm=arm))
                    summary=dict(arm=arm,repeat=repeat,status='incomplete')
                else:summary=base.read_json(folder/'summary.json')
                rows=[]
                if (folder/'history.jsonl').exists():
                    for line in (folder/'history.jsonl').read_text(encoding='utf-8').splitlines():
                        if line.strip():rows.append(dict(json.loads(line),case=case,run_status=summary['status']))
                times=[r['elapsed_online_seconds'] for r in rows]
                if any(b<a for a,b in zip(times,times[1:])):raise ValueError('Nonmonotone measured times')
                flat=dict(base.flatten(summary),case=case)
                flat['max_rank_all_recorded_categories']=max(summary.get(k,1) for k in ('max_tt_rank','max_latent_rank','max_intermediate_rank'))
                flat['observed_checkpoints']=len(rows)
                flat['max_null_relative_error']=max((r['null_relative_error'] for r in rows),default=None)
                flat['offline_online_residual_max_abs_difference']=max((abs(r['true_transformed_residual']-r['online_true_transformed_residual']) for r in rows),default=None)
                raw.extend(rows);summaries.append(flat)
                runs.append(dict(case=case,arm=arm,repeat=repeat,summary=summary,rows=rows,folder=folder))
    return runs,raw,summaries,missing


def inspect_geometry(root,cfg,runs):
    audits={case:base.read_json(root/case/'operator_audit.json') for case in cfg['cases']}
    rows=[]
    for run in runs:
        for row in run['rows']:
            ratio=row.get('projected_decomposition_cancellation_ratio')
            error=row.get('drazin_relative_error')
            distance=row.get('distance_to_range_relative')
            pollution=row.get('null_relative_error')
            qnorm=row.get('projector_norm')
            # Distance to a hyperplane cannot exceed the norm of the error.
            if all(base.numeric(v) for v in (distance,error)) and distance>error+1e-10:
                raise ValueError('Distance-to-range exceeds total error')
            if all(base.numeric(v) for v in (distance,pollution,qnorm)):
                difference=abs(pollution-qnorm*distance)
                if difference>1e-9*max(1.,pollution):
                    raise ValueError('Oblique projector / distance identity failed')
            rows.append(dict(case=run['case'],arm=run['arm'],repeat=run['repeat'],
                iteration=row['iteration'],elapsed_online_seconds=row['elapsed_online_seconds'],
                projector_norm=qnorm,drazin_relative_error=error,null_relative_error=pollution,
                output_null_relative_error=row.get('output_null_relative_error'),
                distance_to_range_relative=distance,
                projected_decomposition_cancellation_ratio=ratio,
                reference_null_coefficient=row.get('reference_null_coefficient'),
                null_coefficient_precision_discrepancy=row.get('null_coefficient_precision_discrepancy')))
    return audits,rows


def geometry_curves(ax,runs,metric):
    base.curves(ax,runs,metric)
    if metric=='projected_decomposition_cancellation_ratio':
        ax.set_yscale('linear')
        ax.axhline(1.,color='#999999',lw=.7,linestyle=':')
        peak=max(row[metric] for run in runs for row in run['rows'])
        ax.set_ylim(.9,max(1.1,peak*1.08))


def save_figure(fig,path,qa):
    sys.path.insert(0,str(qa))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=str(path)+'.alignment.json',
        overlay_svg=str(path)+'.alignment.svg',tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(str(path)+'.pdf')
    fig.savefig(str(path)+'.svg')
    fig.savefig(str(path)+'.png',dpi=300)
    plt.close(fig)
    results=[]
    commands=[('text',[sys.executable,'-X','utf8',str(qa/'audit_pdf_text.py'),str(path)+'.pdf','--min-pt','5','--json']),
        ('collision',[sys.executable,'-X','utf8',str(qa/'audit_figure_collisions.py'),str(path)+'.pdf','--json-out',str(path)+'.collision-audit.json','--overlay-pdf',str(path)+'.collision-audit.pdf'])]
    for label,cmd in commands:
        r=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8',errors='replace')
        Path(str(path)+f'.{label}-audit.log').write_text(r.stdout+r.stderr,encoding='utf-8')
        results.append(dict(audit=label,returncode=r.returncode))
    return dict(figure=path.name,audits=results)


def figures(root,cfg,runs,audits,qa):
    base.rcparams()
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
        'pdf.fonttype':42,'svg.fonttype':'none'})
    out=root/'analysis'
    records=[]
    for case in cfg['cases']:
        subset=[r for r in runs if r['case']==case]
        op=audits[case]
        common_title=(f"Oblique stress: shear = {op.get('shear',0):g}, "
                      f"||Q|| = {op.get('projector_norm',1):.3g} | {cfg['n']}^{cfg['d']} = {cfg['N']:,}")
        for suffix,panels in (
            ('accuracy_and_pollution',[
                ('drazin_relative_error','a  Drazin solution accuracy','Relative solution error'),
                ('true_transformed_residual','b  True transformed residual','Relative transformed residual'),
                ('null_relative_error','c  Spectral null pollution','Relative spectral null error')]),
            ('geometry_and_backward_error',[
                ('distance_to_range_relative','a  Distance to correct subspace','Relative distance of error to range'),
                ('projected_decomposition_cancellation_ratio','b  Oblique-component cancellation','Decomposition cancellation factor'),
                ('transformed_backward_error','c  Backward error','Transformed Frobenius backward error')])):
            fig,axes=plt.subplots(1,3,figsize=(12,4.8))
            fig.subplots_adjust(left=.075,right=.985,bottom=.30,top=.70,wspace=.36)
            fig.suptitle(common_title,y=.98,fontsize=13)
            base.legend(fig)
            for ax,(metric,title,ylabel) in zip(axes,panels):
                if metric=='projected_decomposition_cancellation_ratio': geometry_curves(ax,subset,metric)
                else: base.curves(ax,subset,metric,residual_target=cfg['tol'] if metric=='true_transformed_residual' else None)
                ax.set_title(title,loc='left',pad=11)
                ax.set_ylabel(ylabel)
            fig.text(.075,.17,f"TT-round {cfg['round_eps']:.0e}; zero initial guess; all {cfg['repeats']} paired seeds. Bold: repeat 1; faint: remaining repeats.",fontsize=8.3)
            fig.text(.075,.115,'Endpoints: circle residual stop; square failure; x timeout; triangle iteration limit. Last measured checkpoint shown.',fontsize=8.3)
            if suffix=='accuracy_and_pollution':
                note='Null metric uses Q(x - reference). Oblique projection can amplify error components; compare all three panels.'
            else:
                note='Distance = null error / ||Q||. Cancellation factor = (||Pe|| + ||Qe||) / ||e||. Backward error uses ||A^2||F.'
            fig.text(.075,.06,note,fontsize=8.3)
            records.append(save_figure(fig,out/f'{case}_{suffix}',qa))
    pressure=max(cfg['cases'],key=lambda case:audits[case].get('projector_norm',1))
    subset=[r for r in runs if r['case']==pressure]
    by_round=[]
    for r in subset:
        by_round.append(dict(r,rows=[dict(row,elapsed_online_seconds=row['tt_rounds']) for row in r['rows']]))
    fig,axes=plt.subplots(1,2,figsize=(9,4.7))
    fig.subplots_adjust(left=.10,right=.98,bottom=.29,top=.69,wspace=.35)
    fig.suptitle(f"Measured output pollution vs TT-round count | ||Q|| = {audits[pressure].get('projector_norm',1):.3g}",y=.98,fontsize=12)
    base.legend(fig)
    for ax,metric,title,ylabel in zip(axes,('null_coefficient','null_relative_error'),
        ('a  Signed spectral null error','b  Absolute spectral null error'),
        ('Signed left-null error coefficient','Relative spectral null error')):
        base.curves(ax,by_round,metric,signed=metric=='null_coefficient')
        if metric=='null_coefficient':
            # The tiny symmetric-log core is retained, but crowded labels near
            # zero are omitted; every measured value remains in the curve.
            peak=max(abs(row['null_coefficient']) for r in subset for row in r['rows'])
            exponent=math.ceil(math.log10(max(peak,1e-13)))
            positive=[10.**e for e in range(-9,exponent+1,2)]
            ax.set_yticks([-v for v in reversed(positive)]+[0]+positive)
        ax.set_title(title,loc='left',pad=11);ax.set_ylabel(ylabel)
        ax.set_xlabel('Cumulative TT-round calls')
    fig.text(.10,.18,'All 3 paired seeds; curves show audited output checkpoints, not every local truncation.',fontsize=8.2)
    fig.text(.10,.12,'Counts include basis, latent/solution sums and output rounds. Equal counts are not equal iterations.',fontsize=8.2)
    fig.text(.10,.06,'Bold: repeat 1; faint: repeats 2-3. All nonconverged endpoints remain visible.',fontsize=8.2)
    records.append(save_figure(fig,out/'stress_pollution_vs_round_count',qa))
    return records


def report(root,cfg,runs,paired,geometry,audits,screen_dirs,sensitivity_dirs):
    lines=['12^6 SIO 大零空间污染压力测试：原始组与锚定组对比',
        f"正式标签：{root.name}；阶段：{cfg.get('stage')}；实际维度：{cfg['N']:,}。",
        f"已结束 {sum(r['summary']['status']!='incomplete' for r in runs)}/{len(runs)} 组。所有失败及未收敛组保留。",'',
        '实验构造与公平性',
        '六个实际 TT 核，秩二 Kronecker 和算子；非零谱含正负数，零特征值唯一且半单，index=1。',
        '局部归一化 shear 相似变换增大零谱投影的倾斜程度；所有成员保持相同特征值。',
        '参考解通过多个 CP 项之间的全局约束相消制造，不再对每个 CP 项单独置一个局部零因子。',
        '同谱家族成员的参考解和右端项随约束改变，因此跨 shear 对照不是完全相同右端项的单因素测试。',
        '每个算例内部两算法使用完全相同的算子、右端项、零初值、草图、配对种子、秩上限和停止规则。',
        f"相对 TT-round 容差 {cfg['round_eps']:.0e}；实际残差和实际草图残差均 <= {cfg['tol']:.0e} 时停止。",
        f"每组最多 {cfg['maxit']} 步，在线软上限 {cfg['seconds']} 秒，秩上限 {cfg['rank_cap']}。",
        '前一轮算例使用秩上限128，本轮使用256；不能把跨轮的总时间直接作加速比。本轮各配对方法的资源上限相同。',
        '不向初值或迭代向量人工添加污染；不在线使用零空间投影；本次没有 M7。',
        '原 SIO 从 Ab 生成基并拟合 SA²V；锚定组从 b 生成潜变量基并拟合 SA³U，再输出 round(A round(Uc))。',
        '锚定组额外算子作用及输出截断计入成本。所有 LS 列来自实际存储的 TT 基，不沿用失效 Hessenberg 系数。','',
        '筛选与验证',
        '候选筛选仅运行原 SIO，依据污染幅度和数值审计选择压力水平，不根据锚定组是否获胜选择。',
        '正式随机种子与筛选种子分开；筛选记录完整保留。该算例是探索性构造的压力测试，不能估计一般问题的发生频率。']
    selection=root.parent/'selection_protocol.json'
    if selection.exists():
        sel=base.read_json(selection)
        lines.append('参数选择记录：'+str(sel.get('selection_reason')))
        lines.append('筛选目标1e-4并非必须达标的结果标签；当前正式结果以实际测值报告，不将接近目标写成已超过目标。')
    for screen in screen_dirs:
        if (screen/'all_summaries.json').exists():
            for s in base.read_json(screen/'all_summaries.json'):
                lines.append(f"筛选 {screen.name} / {s['case']} / {s['arm']}: status={s['status']}; peak null={fmt(s.get('max_null_relative_error'))}; last Drazin={fmt(s.get('last_metrics',{}).get('drazin_relative_error'))}。");
    lines+=['','如何解释大污染',
        '记 e=x-x*，Q=q l^T，||q||=1，l^T q=1，P=I-Q。',
        'Drazin 解误差 = ||e||/||x*||；谱零空间污染 = ||Qe||/||x*||；正确空间误差 = ||Pe||/||x*||。',
        '代码同时保留 ||Qx|| 和 Qx*；如果参考解有微小数值污染，不能将它误认为在线算法产生的污染。',
        '正确空间距离 = |l^T e|/(||l|| ||x*||) = 谱污染/||Q||。这是误差向量到 range(A) 的欧氏距离。',
        '分解相消因子 = (||Pe||+||Qe||)/||e||。强斜投影下，两个谱分量可能很大但互相抵消，使总误差仍小。',
        '因此大谱污染本身不等于 Drazin 解同样差；必须同时看总误差和空间距离。',
        '真实变换残差 ||A(b-Ax)||/||Ab|| 看不到零空间分量。',
        '后向误差采用 ||A(b-Ax)||F/(||A²||F ||x||F+||Ab||F)，属于变换系统的 Frobenius 范数型指标。','',
        '算子与审计底噪']
    for case,op in audits.items():
        lines.append(f"{case}: ||Q||={fmt(op.get('projector_norm'))}; nonzero gap={fmt(op.get('nonzero_gap'))}; reference null coefficient={fmt(op.get('reference_null_coefficient'))}; duality error={fmt(op.get('duality_error'))}; ||Aq||={fmt(op.get('null_action_norm'))}; longdouble mantissa bits={op.get('longdouble_mantissa_bits')}。")
        if op.get('longdouble_mantissa_bits',52)<=52:
            lines.append('  本平台 longdouble 不增加有效位数；不同收缩路径的一致性不能冒称任意精度复核。只有另存的独立 mpmath 审计记录可以支持高精度验证。')
    mp_csv=root/'high_precision_audit/final_null_audit.csv'
    if mp_csv.exists():
        with mp_csv.open(encoding='utf-8-sig',newline='') as f: mp_rows=list(csv.DictReader(f))
        lines+=['','60位十进制独立终点复核',
            'mpmath 对实际保存的 float64 TT 核与左零向量逐核做60位收缩；不会把整张量展开。它复核已表示的数值张量，而非假定理想实数算子完全无舍入。']
        for row in mp_rows:
            lines.append(f"{row['arm']} / repeat {row['repeat']}: high-precision null={fmt(float(row['null_relative_error_mp']))}; difference from original audit={fmt(float(row['null_relative_error_absolute_difference']))}。")
            if row.get('source_null_relative'):
                lines.append(f"  截断前 AY 的零分量={fmt(float(row['source_null_relative']))}；输出截断误差的零分量={fmt(float(row['rounding_null_relative']))}。")
        lines+=['高精度复核确认原组约1e-5的谱污染不是单次双精度审计的计算假象。',
            '锚定组截断前 AY 的零分量约1e-12，输出截断后约1e-9至1e-8，说明最后一次 TT-round 仍会引入零空间分量。',
            '这不证明原组污染全部由 TT-round 单独引起；强非正规性、有限精度算子作用、基递推及截断都可能参与。']
    lines+=['','逐组结果（终点不是共同精度）']
    for run in runs:
        s=run['summary']; last=run['rows'][-1] if run['rows'] else {}; peak=max((r['null_relative_error'] for r in run['rows']),default=None)
        lines.append(f"{run['case']} / {run['arm']} / repeat {run['repeat']}: {s['status']}; last k={last.get('iteration')}; online={fmt(s.get('online_seconds'))} s; Drazin={fmt(last.get('drazin_relative_error'))}; null={fmt(last.get('null_relative_error'))}; peak null={fmt(peak)}; true residual={fmt(last.get('true_transformed_residual'))}; distance={fmt(last.get('distance_to_range_relative'))}; cancellation={fmt(last.get('projected_decomposition_cancellation_ratio'))}。")
        if s.get('failure'): lines.append('  phase='+str(s['failure'].get('phase'))+'; '+str(s['failure'].get('error')))
    lines+=['','每组描述统计（中位数 [最小, 最大]；三次配对随机重复，不作显著性推断）']
    for case in cfg['cases']:
        for arm in cfg['arms']:
            subset=[r for r in runs if r['case']==case and r['arm']==arm]
            lines.append(f"{case} / {arm}: statuses={dict(Counter(r['summary']['status'] for r in subset))}")
            for metric in ('drazin_relative_error','null_relative_error','distance_to_range_relative','projected_decomposition_cancellation_ratio'):
                values=[r['rows'][-1].get(metric) for r in subset if r['rows']]
                values=[x for x in values if base.numeric(x)]
                if values:lines.append(f"  last {metric}: {fmt(median(values))} [{fmt(min(values))}, {fmt(max(values))}]")
            peaks=[max((row['null_relative_error'] for row in r['rows']),default=None) for r in subset]
            peaks=[x for x in peaks if base.numeric(x)]
            if peaks:lines.append(f"  peak null: {fmt(median(peaks))} [{fmt(min(peaks))}, {fmt(max(peaks))}]")
    lines+=['','最后共同迭代的配对比较（未强行匹配终点）']
    shared=base.paired_checkpoints(runs,cfg)
    for case in cfg['cases']:
        for rep in range(1,cfg['repeats']+1):
            candidates=[row for row in shared if row['case']==case and row['repeat']==rep]
            if not candidates:continue
            row=max(candidates,key=lambda z:z['iteration'])
            lines.append(f"{case}, repeat {rep}, k={row['iteration']}: plain/anchor null={fmt(row.get('plain_sio.null_relative_error'))}/{fmt(row.get('anchored_sio.null_relative_error'))}; Drazin={fmt(row.get('plain_sio.drazin_relative_error'))}/{fmt(row.get('anchored_sio.drazin_relative_error'))}。")
    lines+=['','共同精度比较',
        '联合门槛要求 Drazin 解误差和真实变换残差同时达标；使用首个实际核验检查点，不插值。',
        '时间比=原组/锚定组；大于1表示锚定更快。任何一组未达标时不补造收敛时间。']
    for case in cfg['cases']:
        for target in base.TARGETS:
            pairs=[p for p in paired if p['case']==case and p['target']==target and p['metric']=='joint_true_accuracy']
            ok=[p for p in pairs if p['both_reached']]
            text=f"{case}, target {target:.0e}: {len(ok)}/{len(pairs)} pairs reach jointly"
            if pairs and len(ok)==len(pairs):text+=f"; paired time-ratio median={fmt(median([p['speedup_plain_over_anchored'] for p in ok]))}"
            lines.append(text+'。')
    sensitivity_rows=[]
    if sensitivity_dirs:
        lines+=['','独立截断容差敏感性（不混入主实验）',
            '主实验容差保持1e-8。下面固定同一压力算例比较更紧截断，所有失败保留，不能把不同容差的运行合并计算主实验速度。']
        for directory in sensitivity_dirs:
            scfg=base.read_json(directory/'protocol.json')
            sruns,sraw,ssummaries,smissing=load_runs(directory,scfg)
            prefix=directory.name
            base.write_csv(root/'analysis'/f'{prefix}_raw_history.csv',sraw)
            base.write_csv(root/'analysis'/f'{prefix}_summary.csv',ssummaries)
            for r in sruns:
                last=r['rows'][-1] if r['rows'] else {}
                peak=max((z['null_relative_error'] for z in r['rows']),default=None)
                same=[z for z in runs if z['case']==r['case'] and z['arm']==r['arm'] and z['summary'].get('seed')==r['summary'].get('seed')]
                main_peak=max((z['null_relative_error'] for z in same[0]['rows']),default=None) if same else None
                item=dict(dataset=prefix,round_eps=scfg['round_eps'],case=r['case'],arm=r['arm'],repeat=r['repeat'],seed=r['summary'].get('seed'),
                    status=r['summary']['status'],last_iteration=last.get('iteration'),peak_null=peak,
                    main_eps8_peak_null_same_seed=main_peak,
                    last_drazin_error=last.get('drazin_relative_error'),last_transformed_residual=last.get('true_transformed_residual'),
                    failure_error=(r['summary'].get('failure') or {}).get('error'))
                sensitivity_rows.append(item)
                lines.append(f"eps={scfg['round_eps']:.0e}, {r['arm']}, repeat {r['repeat']}: {r['summary']['status']}; peak null={fmt(peak)}; last Drazin={fmt(last.get('drazin_relative_error'))}; last residual={fmt(last.get('true_transformed_residual'))}。")
                if item['failure_error']:lines.append('  '+str(item['failure_error']))
        lines+=['更紧截断下锚定组峰值下降，支持末端截断误差会影响剩余谱污染。',
            '原组仍可能出现约1e-5污染及 KRP 随机验证失败；失败消息中的局部可达秩限制不等于配置的全局256秩上限。不能据此把原组全部污染归因于截断，亦不能隐藏失败只比较成功结果。']
        base.write_csv(root/'analysis/sensitivity_comparison.csv',sensitivity_rows)
    lines+=['','计时与记录',
        '在线计时含草图初始化、迭代、重构及实际残差停止检查。参考解、零空间、输出误差、Arnoldi 审计、日志及核快照复制另记离线时间。',
        '总墙钟含离线诊断；终态 NPZ 压缩导出不计求解时间。512MiB 仅为基存储预算，并非进程内存峰值。',
        '每10步抽检实际 Arnoldi 缺陷；该最大值不代表每一步均审计。',
        '全部实际检查点见 raw_history.csv；运行状态/计数/失败信息见 summary.csv；几何审计见 geometry_audit.csv。',
        '同迭代比较见 paired_checkpoint_metrics.csv；同精度时间见 paired_time_to_target.csv。',
        'TT-round 次数图把实际输出检查点放在当时累计调用数处，不代表监测了每次局部截断的零空间分量；相同调用次数也不等于相同迭代步。',
        '本次对比不能预设锚定版本获胜，也不能仅凭谱污染下降判定加速。']
    (root/'analysis/中文压力测试报告.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--screen-dir',type=Path,nargs='*',default=[])
    p.add_argument('--sensitivity-dir',type=Path,nargs='*',default=[])
    p.add_argument('--qa-scripts',type=Path,default=base.DEFAULT_QA)
    p.add_argument('--tables-only',action='store_true')
    args=p.parse_args(); root=args.run_dir.resolve(); cfg=base.read_json(root/'protocol.json')
    out=root/'analysis'; out.mkdir(exist_ok=True)
    runs,raw,summaries,missing=load_runs(root,cfg)
    times,paired=base.target_tables(runs,cfg)
    checkpoints=base.paired_checkpoints(runs,cfg)
    audits,geometry=inspect_geometry(root,cfg,runs)
    for filename,rows in [('raw_history.csv',raw),('summary.csv',summaries),
                         ('time_to_target.csv',times),('paired_time_to_target.csv',paired),
                         ('paired_checkpoint_metrics.csv',checkpoints),('geometry_audit.csv',geometry)]:
        base.write_csv(out/filename,rows)
    report(root,cfg,runs,paired,geometry,audits,args.screen_dir,args.sensitivity_dir)
    source=Path(__file__).read_bytes()
    (out/'executed_analyze_stress.py').write_bytes(source)
    rendered=[]; validation=None
    if not args.tables_only:
        v=subprocess.run([sys.executable,'-X','utf8',str(args.qa_scripts/'validate_figure.py'),__file__,'--json'],capture_output=True,text=True,encoding='utf-8',errors='replace')
        (out/'source_validation.json').write_text(v.stdout+v.stderr,encoding='utf-8')
        validation=v.returncode
        rendered=figures(root,cfg,runs,audits,args.qa_scripts)
    result=dict(raw_rows=len(raw),completed_runs=len(runs)-len(missing),missing_runs=missing,
        excluded_runs=0,interpolation='none',source_validation_returncode=validation,
        figures=rendered,executed_source_sha256=hashlib.sha256(source).hexdigest(),
        visual_inspection='Required after rendering; automatic audit is not scientific validation',
        main_inference='Report spectral pollution alongside total error and oblique projector geometry; all outcomes preserved')
    (out/'analysis_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
