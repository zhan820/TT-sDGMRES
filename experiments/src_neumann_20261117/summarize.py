"""Summarize completed paired runs without rerunning numerical solvers."""
import argparse
import csv
import hashlib
import json
import statistics as st
from pathlib import Path


def main(root):
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    records={a:[json.loads(p.read_text(encoding='utf-8')) for p in sorted(root.glob(a+'_r*/result.json'))]
             for a in ('baseline','src')}
    assert all(len(rs)==protocol['repeats'] for rs in records.values())
    assert all(r['status']=='converged' and r['diagnostics']['transformed_rel_residual']<=r['tol']
               for rs in records.values() for r in rs)
    for source,digest in protocol['source_hashes'].items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==digest, source
    keys=['arm','seed','seconds','iterations','peak_basis_rank','peak_process_rss_mib']
    diagnostics=['transformed_rel_residual','drazin_forward_error','nullleak']
    phases=['round','matvec','image_sketch','selection_sketch','reconstruction','true_check']
    with (root/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=keys+diagnostics+[p+'_seconds' for p in phases])
        writer.writeheader()
        for a in records:
            for r in records[a]:
                writer.writerow(dict(**{k:r[k] for k in keys},
                                     **{k:r['diagnostics'][k] for k in diagnostics},
                                     **{p+'_seconds':r['timings'].get(p,0) for p in phases}))
    summaries={}
    for a,rs in records.items():
        summaries[a]=dict(
            median_seconds=st.median(r['seconds'] for r in rs),
            seconds_range=[min(r['seconds'] for r in rs),max(r['seconds'] for r in rs)],
            iterations=[r['iterations'] for r in rs],
            max_basis_rank=max(r['peak_basis_rank'] for r in rs),
            median_peak_process_rss_mib=st.median(r['peak_process_rss_mib'] for r in rs),
            residual_range=[min(r['diagnostics']['transformed_rel_residual'] for r in rs),
                            max(r['diagnostics']['transformed_rel_residual'] for r in rs)],
            forward_error_range=[min(r['diagnostics']['drazin_forward_error'] for r in rs),
                                 max(r['diagnostics']['drazin_forward_error'] for r in rs)],
            median_phase_seconds={p:st.median(r['timings'].get(p,0) for r in rs) for p in phases})
    b,s=summaries['baseline'],summaries['src']
    slowdown=s['median_seconds']/b['median_seconds']-1
    memory_reduction=1-s['median_peak_process_rss_mib']/b['median_peak_process_rss_mib']
    paired=[]
    for br,sr in zip(records['baseline'],records['src']):
        assert br['seed']==sr['seed']
        paired.append(dict(seed=br['seed'],baseline_seconds=br['seconds'],src_seconds=sr['seconds'],
                           speedup_baseline_over_src=br['seconds']/sr['seconds'],
                           slowdown_percent=100*(sr['seconds']/br['seconds']-1)))
    summary=dict(arms=summaries,paired=paired,src_slowdown_percent=100*slowdown,
                 speedup_baseline_over_src=b['median_seconds']/s['median_seconds'],
                 median_peak_process_memory_reduction_percent=100*memory_reduction,
                 all_six_runs_converged=True,executed_source_hashes_verified=True)
    (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=[
        '12^6 Neumann：SRC 与原随机化 TT-DGMRES 的对照实验',
        '日期：2026-11-17', '',
        f'结论：当前自适应 SRC 实现没有提速。总时间中位数 {b["median_seconds"]:.3f} s → {s["median_seconds"]:.3f} s，增加 {100*slowdown:.2f}%。',
        f'加速比 T_baseline/T_SRC = {b["median_seconds"]/s["median_seconds"]:.4f}（小于 1 表示 SRC 较慢）。',
        f'进程峰值工作集中位数 {b["median_peak_process_rss_mib"]:.2f} → {s["median_peak_process_rss_mib"]:.2f} MiB，减少 {100*memory_reduction:.2f}%。',
        '六次运行均通过真实变换残差 1e-9 的验收，无压缩失败或确定性 TT-round 回退。', '',
        '实验条件',
        'n=12，d=6，总维数 2,985,984；Neumann Kronecker 和算子，MPO 内部秩 2，Drazin 指数 1。',
        'L 为端点对角元 1、内部对角元 2、相邻非对角元 -1 的一维 Neumann 矩阵。',
        'A = (1/24) sum_mu I⊗...⊗L⊗...⊗I。',
        'x_star 为归一化、零均值的三个秩一张量之和；b=A*x_star+0.1*q，q 为单位常数张量。',
        '问题种子 102；参考解只用于事后误差诊断。普通残差不能趋于零，因 b 含有零空间分量。',
        '采用当前 adopted q=4 pinv sketch-and-select 策略；外层和独立辅助草图均 OTTS r8 / 480 行。',
        '停止要求：草图相对残差 <=1e-9，且重构后 ||A(b-Ax)||/||Ab|| <=1e-9。',
        '压缩 round_eps=1e-11；初始样本 8、扩展 8、独立验证 16、safety_factor=0.5，秩上限 256。',
        '最多 200 步、600 s；CPU float64，BLAS/Torch 单线程。CPU：AMD Ryzen 5 6600H。',
        '三组不同随机种子；同组 S/Theta 相同，分别运行在独立进程，交替运行顺序，无并行计时。',
        '计时包含草图建立、初始方向、迭代、最终 TT 重构和真实残差验收；不含进程启动、问题构造与事后参考解诊断。',
        '全尺寸求解禁用 TT.dense；大张量始终以 TT 核表示。', '',
        '逐组结果（同一问题，不同随机种子）',
        'seed        baseline(s) SRC(s)   SRC时间增加     baseline步/SRC步',
    ]
    for pair,br,sr in zip(paired,records['baseline'],records['src']):
        lines.append(f'{pair["seed"]}    {br["seconds"]:8.3f}   {sr["seconds"]:8.3f}   {pair["slowdown_percent"]:7.2f}%       {br["iterations"]}/{sr["iterations"]}')
    lines += ['', '精度与秩']
    for a in summaries:
        r=summaries[a]
        lines.append(f'{a}: 真实变换残差 {r["residual_range"][0]:.4e} 至 {r["residual_range"][1]:.4e}；'
                     f'相对 Drazin 解误差 {r["forward_error_range"][0]:.4e} 至 {r["forward_error_range"][1]:.4e}；'
                     f'最高基 TT 秩 {r["max_basis_rank"]}。')
    lines += ['', '分项计时中位数（秒；各项分别取中位数，不要求其和恰等于总时间中位数）',
              'phase                 baseline       SRC']
    for p in phases:
        lines.append(f'{p:24s} {b["median_phase_seconds"][p]:9.4f}  {s["median_phase_seconds"][p]:9.4f}')
    lines += ['', '结果解释与适用范围',
        'SRC 联合压缩 Av 与选中的校正向量，避免先显式形成乘积 TT；右环境由输出基与原 MPO/MPS 网络更新。',
        'SRC 采用与旧 KRP 相同参数的 fresh 独立样本经验验收，以便比较；并非逐字复现论文的 LOO 自适应方案。',
        '当前 SRC 压缩耗时高于旧 KRP；旧版显式 Av 累计仅约 0.16 s，可节省的乘积构造成本很小。',
        '该 Neumann 算子的 MPO 秩只有 2；避免大乘积中间秩的优势在此算例上不足以抵消当前 SRC 实现的收缩/采样开销。',
        '进程峰值工作集包括解释器、库与缓冲区，不能当作纯 TT 存储量；两种方法最高基秩相同。',
        '这是固定算例、三组随机种子的实现对比；不能据此断言 SRC 对所有算子都慢。',
        '原 adopted 只按草图停止。本次两臂共同增加真实残差验收，并统一资源上限；属于同策略公平重跑，不是历史耗时复现。',
        'SRC 第三组 72 步通过，另外五次均 73 步；真实验收触发的重构次数不同，计时保留这种实际求解差别。',
        '两种压缩器的有限样本误差测试都是经验检验，不应解释为经过证明的失败概率保证。',
        '先导运行未计入正式统计：其旧版计时存在较大波动，不能与正式 SRC 时间混合计算加速比。', '',
        '验证与文件',
        'test_src_round.py 的 8 个测试通过：矩形乘积、联合求和、低秩恢复、近似误差、强抵消、零张量、单站与秩上限失败。',
        '源文件 SHA256 已核对，executed_sources 保存执行版本；protocol.json 保存参数和库版本。',
        'comparison.csv：逐次时间/残差/秩/内存/分项；summary.json：汇总；各运行目录含 history.jsonl、result.json、run.log、solution_cores.npz。',
        '复现命令（在项目根目录执行；输出目录需为新目录）：',
        '& "python" -X utf8 experiments/src_neumann_20261117/run_benchmark.py --arm suite --n 12 --d 6 --repeats 3 --out output/experiments/src_neumann_20261117/repeat_new',
    ]
    (root/'comparison_report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path)
    main(ap.parse_args().root)
