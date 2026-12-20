"""Cross-stage report, preserving failed budget attempts separately."""
import json,csv,statistics,html
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/experiments/tt_m7_comparison_20261114'
names={'plain':'随机化 TT-DGMRES','m7_every10':'随机化 TT-DGMRES + 每10步 M7'}
rows=[]
for tag in ('pilot_20','formal','formal_extended','small_tt_control'):
    file=OUT/tag/'all_summaries.json'
    if not file.exists():continue
    values=json.loads(file.read_text(encoding='utf-8'))
    protocol=json.loads((OUT/tag/'protocol.json').read_text(encoding='utf-8'))
    for arm in ('plain','m7_every10'):
        group=[x for x in values if x['arm']==arm]
        if not group:continue
        rows.append(dict(stage=tag,N=protocol['N'],method=names[arm],runs=len(group),
            completed=sum(x['status']=='converged_transformed_residual' for x in group),
            median_online_seconds=statistics.median(x['online_seconds'] for x in group),
            median_projection_seconds=statistics.median(x['projection_seconds'] for x in group),
            median_drazin_error=statistics.median(x['last_metrics']['drazin_relative_error'] for x in group),
            max_null_error=max(x['last_metrics']['null_relative_error'] for x in group),
            statuses='/'.join(x['status'] for x in group)))
with (OUT/'all_stages.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
main=[x for x in rows if x['stage']=='formal_extended']
headline='；'.join(f"{x['method']} {x['completed']}/{x['runs']} 次达到停止条件" for x in main)
paired=[]
pfile=OUT/'formal_extended/paired_time_to_targets.csv'
if pfile.exists():
    with pfile.open(encoding='utf-8-sig') as f: paired=list(csv.DictReader(f))
valid=[r for r in paired if r['metric']=='drazin_relative_error' and float(r['target'])==.01 and r['both_reached']=='True']
early=''
if valid:
    ratios=[float(r['m7_seconds'])/float(r['plain_seconds']) for r in valid]
    early=f'在两组均达到 Drazin 相对误差 1e-2 的 {len(valid)} 个配对中，M7 耗时/基线耗时的中位数为 {statistics.median(ratios):.2f}。这是中间精度目标的比较，不是最终收敛加速比。'
fields=['stage','N','method','runs','completed','median_online_seconds','median_projection_seconds','median_drazin_error','max_null_error','statuses']
table='<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in fields)+'</tr>'
for row in rows:
    table+='<tr>'+''.join('<td>'+html.escape(f'{row[k]:.6g}' if isinstance(row[k],float) else str(row[k]))+'</td>' for k in fields)+'</tr>'
table+='</table>'
links=''.join(f'<li><a href="{tag}/实验报告.html">{label}</a></li>' for tag,label in [
 ('formal_extended','12^7 主补充对比'),('formal','12^7 首轮资源限制记录'),('small_tt_control','6^4 真 TT 小规模对照')]
 if (OUT/tag/'实验报告.html').exists())
doc=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>随机化 TT-DGMRES 周期 M7 实验总报告</title>
<style>body{{font:16px/1.8 "Microsoft YaHei",sans-serif;max-width:1250px;margin:35px auto;padding:0 25px}}table{{border-collapse:collapse;font-size:12px;display:block;overflow:auto}}td,th{{padding:7px;border:1px solid #ddd}}img{{max-width:100%}}</style>
<h1>随机化 TT-DGMRES：每十次迭代 M7 修正</h1>
<p><strong>{headline}。</strong></p><p>{early}</p>
<p>目标算例 12^7=35,831,808 维，采用已有 Neumann 问题、零初值、正交 TTStack 和 q=4 不完全正交化。全部高维求解和离线误差核验都使用 TT 核，没有展开全维向量或矩阵。</p>
<p>本次 M7 为符号函数投影的 24 维 TT-Arnoldi 近似。固定 Krylov 预算没有函数误差证书；完成的各次作用需结合 m7_actions_raw.csv 中的 small_filter_identity、负 Ritz 值数量以及离线 oracle 误差判断。输入污染本已很小时，恒等作用也会给出很小的整体投影误差，不能据此宣称识别并消除了零空间。</p>
<img src="formal_extended/figures/comparison.png" alt="12的7次方全部配对运行">
<h2>各阶段结果与失败保留</h2>{table}
<p>completed 仅表示满足共同的草图与真实变换残差 ≤1e-8。未达到共同目标的运行没有最终加速比。表中的中位终止时间包含失败运行，不能把较早失败解释成加速。各阶段参数不同，分别分析，不跨阶段拼接为一次运行。</p>
<p>主补充轮将外层基预算从256 MiB提高到512 MiB，秩上限从160提高到256，内层容差从1e-11改为与外层相同的1e-8。所有变化在运行前冻结，旧记录未覆盖。三次重复使用三个配对随机种子，算子、右端项与初值相同，执行顺序交替。</p>
<p>若高维 M7 运行未能完成，小规模对照单独采用 6^4=1296 维的真实 TT 核运算。它仅验证实现流程与小问题行为，不作为 12^7 维成功结果。</p>
<h2>详细报告与复现</h2><ul>{links}<li><a href="reproducible_code.zip">可复现代码</a></li><li><a href="all_stages.csv">全部阶段汇总 CSV</a></li><li><a href="formal_extended/history_raw.csv">高维主试验全部历史 CSV</a></li><li><a href="formal_extended/summary.csv">高维主试验逐次结果 CSV</a></li><li><a href="formal_extended/m7_actions_raw.csv">每次 M7 作用与失败记录</a></li></ul>
<p>硬件：AMD Ryzen 5 6600H，16GB RAM；CPU float64，单线程。软件版本见 environment.json。在线时间包含设置、迭代、重构、M7与真实残差核验；离线 oracle/Arnoldi 审计计入单独的 wall 时间。原始 TT 核、冻结源码和哈希保存在各运行目录。</p></html>'''
(OUT/'总报告.html').write_text(doc,encoding='utf-8')
print(headline);print(early);print(json.dumps(rows,ensure_ascii=False,indent=2))
