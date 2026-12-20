"""Create a compact evidence report from complete, retained experiment records."""
import hashlib
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'output/experiments/preventive_stability_20261021'
LABELS = dict(rescue='原补救方案', early_select='提前 pinv-4', early_omp='提前 OMP-4',
              select4='从头 pinv-4', omp4='从头 OMP-4')


def main():
    stages = {}
    for stage in ('pilot', 'fresh_confirmation'):
        stages[stage] = [json.loads(line) for line in (OUT/(stage+'.jsonl')).read_text(encoding='utf-8').splitlines()]
    assert len(stages['pilot']) == 15
    assert len(stages['fresh_confirmation']) == 36
    audits = []
    for stage, records in stages.items():
        protocol = json.loads((OUT/(stage+'_protocol.json')).read_text(encoding='utf-8'))
        assert len({(r['case']['name'], r['sketch_seed'], r['method']) for r in records}) == len(records)
        for path, expected in protocol['source_hashes'].items():
            archived = OUT/(stage+'_sources')/path
            assert hashlib.sha256(archived.read_bytes()).hexdigest() == expected
        assert all(r['summary']['physical_residual_checks_in_solver'] == 0 for r in records)
        assert all(r['summary']['local_round_stats']['deterministic_rounding_fallbacks'] == 0 for r in records)
        audits.append(dict(stage=stage, runs=len(records), frozen_sources_match=True,
                           physical_stopping_checks=0, deterministic_fallbacks=0))
    (OUT/'integrity_audit.json').write_text(json.dumps(audits, indent=2), encoding='utf-8')
    lines = ['# TT-DGMRES 优化对比：算子链、局部采样与不完全正交化', '',
             '日期：2026-10-21。原正式求解器和原随机截断器均未覆盖；所有修改位于独立实验目录。', '',
             '本轮优先推荐进一步采用两项改动：对具有 Kronecker 和结构的算子，预构造精确小秩幂以加快外层草图；在局部小秩上限处复用已生成的采样列以改善随机截断的数值稳定性。两者均可保留先用 ell=1 的正交化策略。OMP 没有全面优于 pinv，Jordan 前向精度也仍未完全解决。', '',
             '## 设计与计量', '',
             '- 15 次探索：三个问题、种子 107，每题比较五种策略。',
             '- 36 次复测：同三个问题，使用未参与本轮探索的种子 271、307、347，每题比较四种策略。',
             '- 全部方法使用物理 TT 范数归一化、480 行外层及独立辅助 TTStack、原 KRP 随机截断；tol=1e-9，截断容差=1e-11，总步数上限 240。',
             '- 原补救方案先用 ell=1，辅助条件数达到 1e4 时隐式白化，达到 1e6 时重启，第二次重启后才永久切换 pinv-4。',
             '- 提前策略在辅助条件数达到 100 时直接切换方向生成方式，保留已有基及算子像；后续仍保留相同的白化、紧急重启条件。100 是实验阈值。',
             '- 从头选向策略用于判断保留 ell=1 初期是否划算；不能把它们称为始终 ell=1。',
             '- 单线程、顺序运行，方法次序打乱；时间含草图初始化、迭代、最终解重构，不含事后诊断。每个种子只作一次计时，桌面环境下的小幅差异不应解释为显著加速。',
             '- “达标并返回”只表示直接草图停止条件满足且成功构造 TT 解。实际残差与 Drazin 解误差在计时后计算，不参与停止。', '',
             '## 新种子复测', '',
             '|问题|方法|达标并返回|时间中位数/s|步数中位数|重启中位数|物理基峰值条件数中位数|实际变换残差范围|解相对误差范围|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    compact = []
    for case in ('N8x4','J2_10x4','J3_8x4'):
        for method in ('rescue','early_omp','select4','omp4'):
            rows = [r for r in stages['fresh_confirmation'] if r['case']['name']==case and r['method']==method]
            success = sum(r['summary']['iteration_status']=='sketch_tolerance_met' and
                          r['reconstructions'][0]['reconstruction_status']=='ok' for r in rows)
            diagnostics = [r['reconstructions'][0].get('diagnostics') for r in rows]
            diagnostics = [d for d in diagnostics if d]
            residuals = [d['transformed_rel_residual'] for d in diagnostics]
            errors = [d['drazin_forward_error'] for d in diagnostics]
            seconds = st.median(r['total_seconds'] for r in rows)
            steps = st.median(r['summary']['iterations'] for r in rows)
            restarts = st.median(r['summary']['completed_restarts'] for r in rows)
            peak = st.median(r['max_physical_basis_condition'] for r in rows)
            interval = lambda vals: f'{min(vals):.2e}–{max(vals):.2e}' if vals else '无返回解'
            lines.append(f'|{case}|{LABELS[method]}|{success}/3|{seconds:.3f}|{steps:g}|{restarts:g}|{peak:.2e}|{interval(residuals)}|{interval(errors)}|')
            compact.append(dict(case=case, method=method, success=success, seconds=seconds,
                                iterations=steps,restarts=restarts,peak_condition=peak,
                                actual_range=interval(residuals),forward_range=interval(errors)))
    lines += ['', '计时包含所有运行。存在未达标运行时，时间比不能解释为达到同样精度的加速比。', '',
              '## 每条运行记录及未达标情况', '',
              '完整记录见 fresh_confirmation.csv / .jsonl，失败或达到步数上限的运行均保留。']
    for r in stages['fresh_confirmation']:
        s, rec = r['summary'], r['reconstructions'][0]
        if s['iteration_status']!='sketch_tolerance_met' or rec['reconstruction_status']!='ok':
            lines += ['', f"- {r['case']['name']} / {LABELS[r['method']]} / seed={r['sketch_seed']}: "
                      f"{s['iteration_status']}; 重构={rec['reconstruction_status']}; "
                      f"迭代错误={s.get('iteration_error')}; 重构错误={rec.get('reconstruction_error')}。"]
    lines += ['', '## OMP 与原 pinv 选向的区别', '',
              r'记 $B=\Theta V_k$，$t=\Theta Av_k$。原 pinv 先解全小问题 $c=B^\dagger t$，再只保留绝对值最大的四个系数。OMP 则在小草图中逐次选列并重拟合：', '',
              r'$$j=\arg\max_{i\notin J}\frac{|B_i^T r|}{\|B_i\|_2},\qquad J\leftarrow J\cup\{j\},\qquad c_J=\arg\min_c\|t-B_Jc\|_2,\quad r=t-B_Jc_J.$$', '',
              r'选择至多四列后，仅执行一次 $w=\operatorname{RandRound}(Av_k-V_Jc_J)$，随后按物理范数归一化，并重新计算实际截断后向量的辅助草图。', '',
              'OMP 内循环全部发生在小矩阵中；它不是执行四次 TT 截断。本文实验的 TTStack、物理归一化和提前切换是对文献方法的适配，不直接继承其全部理论结论。', '',
              '## 其他可优化处及局限', '',
              '1. 不应只减少小矩阵监测频率。当前 Jordan-3 的主要耗时在直接计算外层算子链草图，减少总迭代数比省掉小矩阵条件数检测更有意义。',
              '2. 可以进一步研究在小草图内自适应选择 1–4 个方向，然后只截断一次；本轮没有验证该策略，不能宣称更快。',
              '3. 隐式白化只更换小问题坐标，不改变实际存储的 TT 基；增加较好的新列也不能消除旧列已有的近线性相关。',
              '4. 较小的变换残差仍不能保证 Drazin 解误差小。表中 Jordan 算例的前向误差必须单独考虑，不能把条件数缓解当作完整精度保证。', '',
              '## 文献与验证', '',
              '- Güttel–Simunec, A Sketch-and-Select Arnoldi Process, SISC (2024), [DOI](https://doi.org/10.1137/23M1588007)：pinv、OMP 等有限方向选取。',
              '- Burke–Carson–Ma, On the Numerical Stability of Sketched GMRES, SIMAX 47(3), 1657–1678 (2026), [DOI](https://doi.org/10.1137/25M1744629)：系数/基相关稳定性指标和自适应不完全正交。其普通非奇异线性系统结论不直接成为本 TT-DGMRES 的定理。',
              '- 13 项测试通过，包括原 ell=1 回归、隐式白化独立最小二乘核对、重启残差恒等式、OMP 缩放选列、一次 TT 截断及实际辅助草图刷新。',
              '- integrity_audit.json 验证每阶段冻结源代码哈希、唯一运行键、零实际残差停止复核和零确定性截断后备。', '']
    replay_path = OUT/'replay_N211/result.json'
    if replay_path.exists():
        replay = json.loads(replay_path.read_text(encoding='utf-8'))
        assert replay['historical_failure_reproduced']
        assert replay['original_exception_exactly_reproduced']
        assert replay['same_replay_starting_rng']
        modified = replay['oversampled_replay']
        lines += ['## 单独验证：复用现有采样减少局部截断失败', '',
                  '此项实验不包含在上面的 51 次正交化对比中，也没有覆盖原截断器。原 N211 算例在第 64 步方向生成时的 KRP rank-cap 异常已精确复现。捕获同一组五个 TT 输入、权重、截断容差及失败调用开始前的随机数状态，再重放该调用。', '',
                  '原版虽已为范数估计算出 16 列初始 KRP 采样，但只使用前 8 列构造初始范围基。试验版在局部秩上限不超过 8 时，改用同批已算好的 16 列；仍使用原随机截断、原自然秩上限、原容差和 fresh 独立验证。', '',
                  f"原版重放再次失败，试验版成功。与独立 dense 加权和比较，相对误差为 {modified['dense_relative_error']:.4e}。本次两者采样列计数均为 368、验证均为 10 次、扩展均为 7 次，结束随机状态也相同。修改同时作用于第 0 与第 2 个核心，不能将成功完全归因于末核的一步。", '',
                  '这证明该局部数值改动能修复这一捕获实例；不能据此断言对全部问题都无失败，或用一次毫秒计时宣称加速。四项专项测试已通过。原始输入、独立误差、协议与源码快照保存在 replay_N211 子目录。', '']
        full_path = OUT/'oversampled_rescue_N211/record.jsonl'
        if full_path.exists():
            full = json.loads(full_path.read_text(encoding='utf-8'))
            d = full['reconstructions'][0]['diagnostics']
            lines += [f"随后仅对 N211 做一次完整复跑：{full['summary']['iterations']} 步成功草图停机并返回 TT 解，实际变换相对残差 {d['transformed_rel_residual']:.4e}，Drazin 前向误差 {d['drazin_forward_error']:.4e}。先 ell=1、白化与重启规则不变。其他种子尚未验证该采样修改，不能把这一结果补入旧版本的九次成功率。", '']
    power_dir = OUT/'exact_power_full_solver'
    if (power_dir/'preparation_metadata.json').exists():
        protocol = json.loads((power_dir/'protocol.json').read_text(encoding='utf-8'))
        for path, expected in protocol['source_hashes'].items():
            assert hashlib.sha256((power_dir/'sources'/path).read_bytes()).hexdigest() == expected
        section = ['## 优先方案：利用 Kronecker 和构造精确算子幂', '',
                   r'当前三类算例均可写为 $A=\sum_\mu I\otimes M_\mu\otimes I$。不同模式的局部项彼此可交换，因此有精确恒等式', '',
                   r'$$A^p=\sum_{\alpha_1+\cdots+\alpha_d=p}\frac{p!}{\alpha_1!\cdots\alpha_d!}\,M_1^{\alpha_1}\otimes\cdots\otimes M_d^{\alpha_d},\qquad p=a+1.$$', '',
                   r'用累计次数 $0,\ldots,p$ 作为 TT 连接状态，可将这个和表示为连接秩至多 $p+1$ 的 MPO。局部转移 $\alpha\to\beta$ 使用 $M_\mu^{\beta-\alpha}/(\beta-\alpha)!$，边界次数从 0 到 p，整体乘 p!；沿任一状态路径，各局部次数之和恰为 p，系数恰为上式的多项式系数。', '',
                   'Jordan-3 中 p=4，现有四层链的组合连接维数为 2^4=16，精确幂 MPO 只需至多 5。预构造后仍与相同 TTStack 和当前 TT 向量收缩，不引入 SVD 截断或全局稠密算子。实现会检查规范 rank-2 Kronecker 和结构，其他算子不能直接启用。', '',
                   '完整求解配对测试：每题一组相同随机种子，保持原 rescue（先 ell=1）及原随机截断；只改变外层算子链收缩。一次性准备计入总时间，实际残差仍仅事后诊断。', '',
                   '|问题|原总时间/s|优化后/s|观测加速比|原/新步数|原/新实际变换残差|原/新解相对误差|',
                   '|---|---:|---:|---:|---:|---:|---:|']
        for case in ('N8x4','J2_10x4','J3_8x4'):
            pair = [json.loads((power_dir/(case+'_'+mode+'.jsonl')).read_text(encoding='utf-8'))
                    for mode in ('layered','prepared')]
            old, new = pair
            for r in pair:
                assert r['summary']['iteration_status']=='sketch_tolerance_met'
                assert r['reconstructions'][0]['reconstruction_status']=='ok'
                assert r['summary']['physical_residual_checks_in_solver']==0
                assert r['summary']['local_round_stats']['deterministic_rounding_fallbacks']==0
            d0,d1 = [r['reconstructions'][0]['diagnostics'] for r in pair]
            section += [f"|{case}|{old['total_seconds']:.3f}|{new['total_seconds']:.3f}|{old['total_seconds']/new['total_seconds']:.2f}×|{old['summary']['iterations']}/{new['summary']['iterations']}|{d0['transformed_rel_residual']:.2e}/{d1['transformed_rel_residual']:.2e}|{d0['drazin_forward_error']:.2e}/{d1['drazin_forward_error']:.2e}|"]
        section += ['', '六次运行均达到草图容差并返回解。浮点收缩顺序改变会影响后续迭代，故不声称两条计算轨迹或前向误差逐位一致。每题仅一对完整计时，是初步结果；不能推广为任意 TT 算子的统一加速。Jordan 优化后前向误差仍约 0.65% 和 1.23%，精度问题未因此消失。', '',
                    '独立固定输入微基准（TT 秩 8，各五次）得到内核中位数加速 2.73、4.82、10.31 倍；三类独立稠密局部作用核对误差均低于 7.5e-16。具体时间、工作区预测和预处理开销见 exact_power_microbenchmark.json。', '']
        index = lines.index('## 设计与计量')
        lines[index:index] = section
        audits.append(dict(stage='exact_power_full_solver', runs=6, frozen_sources_match=True,
                           physical_stopping_checks=0, deterministic_fallbacks=0))
        (OUT/'integrity_audit.json').write_text(json.dumps(audits, indent=2), encoding='utf-8')
    (OUT/'优化策略对比报告.md').write_text('\n'.join(lines), encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__=='__main__':
    main()
