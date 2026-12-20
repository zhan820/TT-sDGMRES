import argparse,csv,hashlib,json,statistics as st
from pathlib import Path


def main(root):
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    records={a:[json.loads(p.read_text(encoding='utf-8')) for p in sorted(root.glob(a+'_r*/result.json'))]
             for a in ('baseline','src')}
    assert all(len(rs)==protocol['repeats'] for rs in records.values())
    for path,digest in protocol['source_hashes'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    for rs in records.values():
        for r in rs:
            assert r['status']=='converged',r.get('failure')
            assert r['diagnostics']['transformed_rel_residual']<=r['tol']
    keys=['arm','seed','iterations','seconds','preparation_seconds','peak_basis_rank','peak_process_rss_mib']
    phases=['initial','matvec','round','image_sketch','selection_sketch','reconstruction','true_check']
    diagnostics=['transformed_rel_residual','drazin_forward_error','nullleak']
    with (root/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=keys+diagnostics+[p+'_seconds' for p in phases])
        writer.writeheader()
        for rs in records.values():
            for r in rs:
                writer.writerow(dict(**{k:r[k] for k in keys},**{k:r['diagnostics'][k] for k in diagnostics},
                    **{p+'_seconds':r['timings'].get(p,0) for p in phases}))
    summary={}
    for a,rs in records.items():
        summary[a]=dict(median_seconds=st.median(r['seconds'] for r in rs),
            median_preparation_seconds=st.median(r['preparation_seconds'] for r in rs),
            iterations=[r['iterations'] for r in rs],
            maximum_basis_rank=max(r['peak_basis_rank'] for r in rs),
            median_peak_process_mib=st.median(r['peak_process_rss_mib'] for r in rs),
            median_product_compression_seconds=st.median(r['timings'].get('matvec',0)+r['timings']['round'] for r in rs),
            true_residuals=[r['diagnostics']['transformed_rel_residual'] for r in rs],
            forward_errors=[r['diagnostics']['drazin_forward_error'] for r in rs],
            median_phase_seconds={p:st.median(r['timings'].get(p,0) for r in rs) for p in phases})
    b,s=summary['baseline'],summary['src']
    summary['speedup']=b['median_seconds']/s['median_seconds']
    summary['time_reduction_percent']=100*(1-s['median_seconds']/b['median_seconds'])
    summary['paired_speedups']=[br['seconds']/sr['seconds'] for br,sr in zip(records['baseline'],records['src'])]
    summary['product_compression_speedup']=b['median_product_compression_seconds']/s['median_product_compression_seconds']
    summary['source_hashes_verified']=True
    (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['高 MPO 秩奇异算例：随机 TT-DGMRES 与 SRC 完整求解对照','日期：2026-11-18','',
      f'规模 {protocol["n"]}^{protocol["d"]}={protocol["N"]}，Kronecker 乘积项数 {protocol["terms"]}。',
      'A = I - (1/K) sum_k P_{k,1} tensor ... tensor P_{k,d}。',
      '各 P 对称正定、保持单位常数向量；其常数正交补特征值位于 [0.8,0.98]。',
      'A 半正定且只有常数零模，Drazin 指数 1；参考解为三个零均值秩一项之和，b=A*x_star+0.1*q。',
      '算子实际展开秩用小接口 QR/SVD 核验；完整元数据见 protocol.json。',
      f'实际算子 TT 秩：{protocol["problem"]["rank_audit"]["numerical_operator_ranks"]}。',
      '两个分支沿用上次压缩内核，SRC 尚未加入局部缓存优化。CPU float64 单线程；相同问题、同组草图、q=4。',
      '外层/辅助草图均 OTTS r8、480行；tol=1e-9，round_eps=1e-11；三组随机种子，交替顺序、逐进程计时。',
      '计时包含草图创建、初始方向、迭代、重构及实际残差验收；问题构造及验收分母准备另列，事后诊断排除。',
      '初始 Ab 的双向 reduced QR 不按奇异值截断，仅减少物理维度冗余；两个分支一致。',
      '求解方向和算子运算使用 TT/MPO；验收展开短向量并通过独立 Kronecker 逐模乘法核验，不构造全局 N×N 矩阵。','',
      f'总求解时间中位数：旧版 {b["median_seconds"]:.4f} s，SRC {s["median_seconds"]:.4f} s。',
      f'加速比 T_old/T_SRC={summary["speedup"]:.4f}；SRC 时间减少 {summary["time_reduction_percent"]:.2f}%（负值表示变慢）。','',
      f'乘积+压缩合计中位数：旧版 {b["median_product_compression_seconds"]:.4f} s，SRC {s["median_product_compression_seconds"]:.4f} s；该部分加速 {summary["product_compression_speedup"]:.4f} 倍。',
      '逐组结果：seed | old seconds | SRC seconds | old/SRC | steps old/SRC']
    for br,sr in zip(records['baseline'],records['src']):
        assert br['seed']==sr['seed']
        lines.append(f'{br["seed"]} | {br["seconds"]:.4f} | {sr["seconds"]:.4f} | {br["seconds"]/sr["seconds"]:.4f} | {br["iterations"]}/{sr["iterations"]}')
    lines+=['','各分项中位数（不可简单相加作为总中位数）：phase | old | SRC']
    for p in phases:lines.append(f'{p} | {b["median_phase_seconds"][p]:.5f} | {s["median_phase_seconds"][p]:.5f}')
    lines+=['','准确性与资源']
    for a in ('baseline','src'):
        r=summary[a]
        lines.append(f'{a}: 真实残差 {min(r["true_residuals"]):.5e}–{max(r["true_residuals"]):.5e}；解误差 {min(r["forward_errors"]):.5e}–{max(r["forward_errors"]):.5e}；基峰秩 {r["maximum_basis_rank"]}；进程峰值工作集中位数 {r["median_peak_process_mib"]:.2f} MiB。')
    lines+=['','解释范围',
      '这是较小规模的合成高 MPO 秩验证，不是原 12^6 Neumann 规模的复现，不能把不同问题的绝对秒数直接比较。',
      '6^5 向量的最大可能 TT 秩为 36；本例基向量达到这一上限，不能当作巨大维数下低秩扩展性能的证明。',
      '该实验验证高秩算例中两个实现的相对表现；没有保持不同算例之间的谱、维数与压缩率不变，不能将变化完全归因于 MPO 秩单一因素。',
      '随机压缩的局部独立样本验收是经验检验；最终按实际变换残差 ||A(b-Ax)||/||Ab|| <=1e-9 验收。',
      '进程峰值工作集包含解释器、问题构造、初始Ab与计算缓冲区，不代表纯TT存储。',
      'source_hashes 已核验，executed_sources 保存执行版本；各运行目录保留完整历史、时间分解和解TT核。','',
      '复现（在项目根目录，指定新的输出目录）：',
      '& "python" -X utf8 experiments/src_high_mpo_20261118/run_benchmark.py --arm suite --out output/experiments/src_high_mpo_20261118/repeat_new']
    (root/'comparison_report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path)
    main(ap.parse_args().root)
