"""Render a transparent report from the paired experiment records."""
import csv, html, json, statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/experiments/guarded_orth_20261019'
records=[json.loads(x) for x in (OUT/'confirmation.jsonl').read_text(encoding='utf-8').splitlines()]
rows=[]
for r in records:
    s=r['summary']; rec=r['reconstructions'][0]; ds=rec.get('diagnostics',{})
    steps=r['orth_steps']
    groups=[x['correction_terms'] for x in steps]
    row=dict(case=r['case']['name'],mode=r['mode'],seed=r['sketch_seed'],
             iterations=s['iterations'],iteration_status=s['iteration_status'],
             reconstruction=rec['reconstruction_status'],total_seconds=r['total_seconds'],
             iteration_seconds=s['iteration_seconds'],reconstruction_seconds=rec['reconstruction_seconds'],
             sketch_residual=s['sketched_relative_residual'],
             transformed_residual=ds.get('transformed_rel_residual'),forward_error=ds.get('drazin_forward_error'),
             nullleak=ds.get('nullleak'),peak_tt_rank=s['peak_basis_rank'],
             basis_condition=r.get('offline_basis_condition',r.get('final_gram_condition')),
             condition_measure='offline dense SVD' if 'offline_basis_condition' in r else 'TT Gram',
             coefficient_norm=r['history'][-1]['coefficient_norm'],
             coefficient_l1=r['history'][-1]['coefficient_l1'],
             extensions=len(steps),
             full_fallback_steps=sum(x['global_fallbacks']>0 for x in steps),
             multi_round_steps=sum(len(x['correction_terms'])>1 for x in steps),
             median_selected_terms=statistics.median([x[0] for x in groups]) if groups else None,
             max_postround_condition=max((x.get('accepted_condition',0) for x in steps),default=None),
             guard_inner_seconds=s['timings'].get('guard_inner',0),
             guard_small_seconds=s['timings'].get('guard_small',0))
    rows.append(row)
with (OUT/'all_runs.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

groups=[]
for case in ['N8x4','N12x5','J2_10x4','J3_8x4']:
    base=[r for r in rows if r['case']==case and r['mode']=='ell1']
    new=[r for r in rows if r['case']==case and r['mode']=='joint']
    if not base or not new:continue
    group=dict(case=case,baseline_n=len(base),new_n=len(new),
        baseline_steps=statistics.median(r['iterations'] for r in base),
        new_steps=statistics.median(r['iterations'] for r in new),
        baseline_time=statistics.median(r['total_seconds'] for r in base),
        new_time=statistics.median(r['total_seconds'] for r in new),
        baseline_reconstruction_ok=sum(r['reconstruction']=='ok' for r in base),
        new_reconstruction_ok=sum(r['reconstruction']=='ok' for r in new),
        condition_range=[min(r['basis_condition'] for r in new),max(r['basis_condition'] for r in new)],
        forward_error_range=[min(r['forward_error'] for r in new),max(r['forward_error'] for r in new)],
        true_residual_range=[min(r['transformed_residual'] for r in new),max(r['transformed_residual'] for r in new)],
        full_fallback_steps=sum(r['full_fallback_steps'] for r in new),
        extensions=sum(r['extensions'] for r in new),
        median_selected_terms=statistics.median(r['median_selected_terms'] for r in new),
        multi_round_steps=sum(r['multi_round_steps'] for r in new))
    group['time_ratio']=group['new_time']/group['baseline_time']
    groups.append(group)
(OUT/'summary.json').write_text(json.dumps(groups,ensure_ascii=False,indent=2),encoding='utf-8')

def f(x):return f'{x:.2f}'
def er(values):return '–'.join(f'{x:.2e}' for x in values)
table=''.join(f"<tr><td>{g['case']}</td><td>{g['baseline_steps']:.0f} → {g['new_steps']:.0f}</td>"
    f"<td>{g['baseline_time']:.2f} → {g['new_time']:.2f}</td><td>{g['time_ratio']:.2f}×</td>"
    f"<td>{g['baseline_reconstruction_ok']}/{g['baseline_n']} → {g['new_reconstruction_ok']}/{g['new_n']}</td>"
    f"<td>{er(g['condition_range'])}</td><td>{er(g['forward_error_range'])}</td></tr>" for g in groups)
detail=''.join(f"<tr><td>{g['case']}</td><td>{g['median_selected_terms']:.0f}</td>"
    f"<td>{g['full_fallback_steps']}/{g['extensions']}</td><td>{g['multi_round_steps']}</td>"
    f"<td>{er(g['true_residual_range'])}</td></tr>" for g in groups)
doc=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>TT-DGMRES 自适应选择性正交化研究</title>
<style>body{{font:16px/1.8 'Microsoft YaHei',sans-serif;max-width:1180px;margin:45px auto;padding:0 25px;color:#172b3a}}
h1{{font-size:30px}}h2{{font-size:22px;margin-top:36px}}table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{padding:10px 12px;border-bottom:1px solid #d8e2eb;text-align:left}}th{{background:#eaf2f8}}
.box{{background:#eef5fa;border-left:4px solid #2675a0;padding:14px 20px}}code,pre{{font:15px/1.6 Consolas,monospace}}
pre{{white-space:pre-wrap;background:#f4f6f8;padding:16px}}a{{color:#14648d}}small{{color:#566673}}</style>
<h1>带条件数保护的自适应选择性正交化</h1><small>TT-Drazin GMRES · 2026-10-19 · 24次配对试验 · 研究实现</small>
<p class="box">目标是控制实际存储的 TT 基的线性相关性，同时把多方向修正合为一次随机自适应截断。
本实验支持“基稳定性和最终重构可靠性改善”；不支持“所有算例达到高精度 Drazin 解”或“普遍加速”的结论。</p>
<h2>方案与参数</h2>
<p>缓存真实 TT 内积得到的 Gram 矩阵 G=VᵀV。对未截断 z=Avₖ 归一化得 u，计算 g=Vᵀu。
总重复比例 p²=gᵀG⁻¹g 表示 u 在整个旧子空间中的投影能量，可以识别两两相关性筛选遗漏的组合相关。</p>
<pre>1. J 从最新基方向开始。
2. 在小 Gram 矩阵中贪心补选方向：
   Δᵢ = (gᵢ − Gᵢⱼ Gⱼⱼ⁻¹ gⱼ)² / (Gᵢᵢ − Gᵢⱼ Gⱼⱼ⁻¹ Gⱼᵢ)。
3. h = Gⱼⱼ⁻¹gⱼ，eⱼ = gⱼᵀh；预测投影后重复比例：
   p_new² = (p²−eⱼ)/(1−eⱼ)。
4. 若预测 p_new ≤0.63 且增广基条件数&lt;30，就停止补选。
   选至8个仍不足时，明确回退到全基联合投影。
5. w = ARound(u − Vⱼh, 10⁻¹¹)，随后归一化。
6. 重新计算实际截断后向量与旧基的内积。
   接受条件：p≤0.7，sqrt(cond(G_aug))≤30。
   若不满足，至多执行两次全基联合修正；仍不满足则拒收。
7. 接收后扩充缓存 G；继续原来的直接草图最小二乘迭代。</pre>
<p>这些阈值是试验参数，不是通用最优常数。普通步骤只有一次 ARound；一次调用包含多个 TT 加权项，费用不等于单项减法。
前后两轮全基内积仍需 O(k) 次 TT 收缩，累计具有二次增长。当前小矩阵代码包含反复特征值计算，不能只按三角求解估算其成本。
外层仍使用 OTTS 与未截断的融合 S Aᵃ⁺¹v 收缩，内部仍使用原 KR 随机自适应截断，没有 STTA 或确定性截断兜底。</p>
<h2>为什么更可靠</h2>
<p>若 G 是精确 Gram 矩阵，p≤0.7 意味着接收向量至少 sqrt(1−0.7²)≈0.714 的范数来自旧子空间之外。
同时检查增广 Gram 的整个谱，避免逐步累积的全局相关性。精确算术下 κ₂(V)=sqrt(κ₂(G))。
实际程序使用浮点 TT 收缩，因此条件数保护首先是计算所得 Gram 上的检查；小规模算例还在运行结束后展开基并用独立 SVD 核验。</p>
<p>已有基归一化且 κ₂(V)≤K 时，σmax(V)≥1，故 σmin(V)≥1/K，
从而 ||y||₂≤K||Vy||₂、||y||₁≤sqrt(k)K||Vy||₂。这有助于压制最终重构中的巨大系数抵消。
它不控制 S Aᵃ⁺¹V 的条件数，也不保证小变换残差对应小 Drazin 前向误差。</p>
<h2>固定参数配对试验</h2>
<p>4类算例，每类3组相同的草图/截断初始随机种子；单线程双精度。
外层 OTTS 480行、块秩8；最多200步；草图容差10⁻⁹，截断容差10⁻¹¹。
两组最终都用一次全基 KR sum-round。基准为纯RR的 ℓ=1；新方案额外对 Av 归一化后做联合投影，因此这是完整方案比较。
迭代仅按直接草图残差停止；下表的真实残差、解误差和独立基条件数均在运行结束后计算，不参与迭代。</p>
<table><tr><th>算例</th><th>迭代步数中位数</th><th>耗时中位数/秒</th><th>耗时比</th><th>重构成功数</th><th>新方案 κ(V)</th><th>新方案解相对误差</th></tr>{table}</table>
<p><b>耗时比不是同等精度成功求解的速度比：</b>基准运行到草图停止后，最终随机截断全部拒绝返回结果。
这些失败仍完整保留并计时。新方案各组均返回了结果，但 Jordan 三阶算例仍有约6%的解相对误差。</p>
<table><tr><th>算例</th><th>每步所选方向数中位数</th><th>全基回退步数/扩基步数</th><th>额外重截断步数</th><th>实际变换相对残差范围</th></tr>{detail}</table>
<p>Neumann 规模分别为8⁴=4096及12⁵=248832；Jordan二阶为2×10³=2000，三阶为3×8³=1536。
Jordan低秩非正规结构和 A 的幂使误差解释不同于一般非奇异 GMRES。三阶问题的前向误差不能被“基条件数已受控”掩盖。</p>
<h2>适用范围与证据边界</h2>
<p>适合此前出现大基系数、近线性相关或最终加权重构抵消的 TT-DGMRES。
若更关注极低单步费用且原 ℓ=1 已足够稳定，额外全基内积可能不划算。
非正规问题中全基回退并不罕见，应称为“带全局保护的自适应选择性正交化”，不能声称每一步都只处理固定少数方向。</p>
<p>本轮先在独立的 n=6 Jordan 与 n=10 Neumann 试算上比较了阈值与两段/联合实现，再固定 p=0.7、K=30、8方向上限。
所有试算记录保留在 pilot*.jsonl。正式试验未按结果调整参数；4类算例仍来自既有合成问题族，尚不能推出任意张量系统上的可靠性。</p>
<h2>文献联系</h2><ul>
<li><a href="https://elib.dlr.de/208115/1/faster_tt_linear_solvers.pdf">Röhrig-Zöllner等，Performance of linear solvers in tensor-train format on current multicore architectures，§3.1.2</a>：TT-SIMGS利用内积筛选需要修正的方向，以减少昂贵的截断加法。原方法假设已有基正交。</li>
<li><a href="https://arxiv.org/html/2211.08770v3">Coulaud、Giraud、Iannacito，On some orthogonalization schemes in Tensor Train format</a>：讨论TT截断引入的正交性损失及重正交改善。</li>
<li><a href="https://epubs.siam.org/doi/10.1137/20M138870X">Balabanov、Grigori，Randomized Gram–Schmidt Process with Application to GMRES</a>：良态基可以替代严格欧氏正交的思路。这里的控制量来自真实TT内积，并非直接套用RGS。</li></ul>
<p>当前组合是针对现有 TT-DGMRES 实现的研究适配。选择性正交、Gram投影、融合截断和条件数保护都有相关先例，尚未作足以支持方法新颖性声明的系统检索。</p>
<p><a href="all_runs.csv">逐次原始汇总 CSV</a> · <a href="summary.json">分组结果 JSON</a> · <a href="protocol.json">固定实验协议</a> · <a href="confirmation.jsonl">完整迭代记录</a></p>
</html>'''
offline_path=OUT/'ell1_unrounded_diagnostics.jsonl'
if offline_path.exists():
    offline=[json.loads(x) for x in offline_path.read_text(encoding='utf-8').splitlines()]
    extra_rows=[]
    for case in ['N8x4','N12x5','J2_10x4','J3_8x4']:
        rr=[r for r in offline if r['case']['name']==case]
        if not rr:continue
        residuals=[r['primary']['transformed_relative_residual'] for r in rr]
        errors=[r['primary']['forward_relative_error'] for r in rr]
        extra_rows.append(f'<tr><td>{case}</td><td>{er([min(residuals),max(residuals)])}</td>'
                          f'<td>{er([min(errors),max(errors)])}</td></tr>')
    sensitivity=max(abs(r['primary']['transformed_relative_residual']-
                        r['alternative_core_contraction']['transformed_relative_residual'])/
                    r['primary']['transformed_relative_residual'] for r in offline)
    extra=f'''<h2>补测：ℓ=1 未截断候选解的实际残差</h2>
    <p>最终TT截断失败并不妨碍离线评估已形成的候选组合 x*=Vₖyₖ。
    对原12次 ℓ=1 运行逐一重放，所有迭代步的草图残差、系数范数与最小二乘数值秩均与原始记录完全一致。
    仅在迭代和失败的最终截断结束后展开已存储的TT基，用补偿求和形成 x*，通过逐模算子作用计算
    ||Aᵃ(b−Ax*)||₂/||Aᵃb||₂。未组装全局稠密A，也未改变任何迭代停止条件。</p>
    <table><tr><th>算例</th><th>未截断候选的实际变换相对残差</th><th>未截断候选的解相对误差</th></tr>
    {''.join(extra_rows)}</table>
    <p>以上不是成功返回的低秩TT解精度；候选组合尚未经过最终TT截断。
    数值表明 ℓ=1 的候选也达到约10⁻⁹的实际变换残差量级，其中部分略高于10⁻⁹。
    因此，原先的最终压缩失败不能被解释为实际变换残差未降下来，也不能据此推出新正交化的解精度普遍更高。</p>
    <p>通过从左/从右两种TT收缩顺序及普通/补偿求和检查数值敏感性。
    改变TT收缩顺序后，残差数值的相对变化最大为{sensitivity:.2%}；这属于双精度重结合检查，不是高精度误差证书。
    <a href="ell1_unrounded_diagnostics.csv">12次候选解诊断数据</a> ·
    <a href="ell1_unrounded_protocol.json">补测方法记录</a></p>'''
    doc=doc.replace('<h2>适用范围与证据边界</h2>',extra+'<h2>适用范围与证据边界</h2>')
(OUT/'自适应选择性正交化研究.html').write_text(doc,encoding='utf-8')
print(json.dumps(groups,ensure_ascii=False,indent=2))
