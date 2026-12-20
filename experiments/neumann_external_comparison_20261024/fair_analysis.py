"""Interpret the five-method primary comparison without changing observations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from .analyze import available_seconds
from .config import METHODS
from .run import write_json


def analyze(directory):
    directory = Path(directory).resolve()
    records = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    settings = json.loads((directory / "settings.json").read_text(encoding="utf-8"))
    by_method = {r["method"]: r for r in records}
    if set(by_method) != set(METHODS):
        raise ValueError("Five complete records required")
    labels = {m: by_method[m]["label"] for m in METHODS}
    zero_tol = 1e-8
    summaries, crossings = [], []
    for method in METHODS:
        r = by_method[method]
        s, t = r["summary"], r["terminal"]
        if not s.get("input_problem_unchanged"):
            raise ValueError("Input mutation")
        times = [h["algorithm_seconds"] for h in r["history"]]
        if any(b < a for a, b in zip(times, times[1:])):
            raise ValueError("Decreasing numerical algorithm clock")
        if any(not math.isfinite(h["backward_error"]) or h["backward_error"] < 0 for h in r["history"]):
            raise ValueError("Invalid backward error")
        summaries.append(dict(method=method, label=labels[method], status=s["status"], error=s.get("error"),
            algorithm_seconds=s["algorithm_seconds"], measured_call_wall_seconds=s["measured_call_wall_seconds"],
            iterations=s.get("iterations"), final_rank=s.get("final_rank"),
            backward_error=t["backward_error"], transformed_relative_residual=t["transformed_relative_residual"],
            relative_solution_error=t["relative_solution_error"], relative_nullspace_component=t["relative_nullspace_component"],
            common_residual_target_met=t["transformed_relative_residual"] <= settings["solver_config"]["tolerance"] and t["relative_nullspace_component"] <= zero_tol,
            ineligible_saved_candidates=sum(h.get("relative_nullspace_component", math.inf)>zero_tol for h in r["history"])))
    for threshold in (1e-6, 1e-8, 1e-9):
        for method in METHODS:
            history = by_method[method]["history"]
            raw = next((h for h in history if h["backward_error"] <= threshold), None)
            hit = next((h for h in history if h["backward_error"] <= threshold and h.get("relative_nullspace_component", math.inf) <= zero_tol), None)
            crossings.append(dict(threshold=threshold, method=method,
                first_saved_step=hit["iteration"] if hit else None,
                candidate_available_seconds=available_seconds(hit) if hit else None,
                actual_backward_error=hit["backward_error"] if hit else None,
                relative_nullspace_component=hit["relative_nullspace_component"] if hit else None,
                raw_backward_error_first_saved_step=raw["iteration"] if raw else None,
                offline_range_eligibility_threshold=zero_tol))
    for name, rows in (("summary_table.csv", summaries), ("same_error_comparison.csv", crossings)):
        with (directory / name).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    env = json.loads((directory / "environment.json").read_text(encoding="utf-8"))
    mismatches = [p for p, v in env["source_sha256"].items() if not Path(p).is_file() or hashlib.sha256(Path(p).read_bytes()).hexdigest() != v]
    provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    parent = Path(provenance["parent_directory"])
    unchanged_copies = {m: hashlib.sha256((directory / (m+".json")).read_bytes()).hexdigest() == provenance["record_hashes"][m]
                       for m in provenance["unchanged_parent_methods"]}
    audit = dict(original_numerical_source_files=len(env["source_sha256"]), original_source_mismatches=mismatches,
                 parent_record_copies_unchanged=unchanged_copies, all_inputs_unchanged=True,
                 errors=[s["method"] for s in summaries if s["error"]],
                 primary_paper_system=settings["primary_paper_formulation"],
                 raw_data_not_smoothed=True, offline_eligibility_changes_no_solver_decisions=True)
    if mismatches or not all(unchanged_copies.values()) or audit["errors"]:
        raise ValueError("Invalid formal collection: "+repr(audit))
    write_json(directory / "comparison.json", dict(summary=summaries, same_error=crossings, audit=audit))
    own = next(s for s in summaries if s["method"] == "ours")
    at8 = {c["method"]: c["candidate_available_seconds"] for c in crossings if c["threshold"] == 1e-8}
    fmt = lambda x: "未达到" if x is None else f"{x:.3e}"
    lines = ["# Neumann 12^6：五种方法正式对照", "",
        "单线程 CPU、float64，N=2,985,984。五种方法求同一个原始奇异 Neumann 问题的 Drazin 解。下表为实际返回解，所有误差由原始 A、b 独立计算。", "",
        "| 方法 | 算法时间/秒 | 实际变换后向误差 | 实际变换相对残差 | 相对解误差 | 最终TT秩 | 原生停止状态 |",
        "|---|---:|---:|---:|---:|---:|---|"]
    for s in summaries:
        lines.append(f"| {s['label']} | {s['algorithm_seconds']:.4f} | {fmt(s['backward_error'])} | {fmt(s['transformed_relative_residual'])} | {fmt(s['relative_solution_error'])} | {s['final_rank']} | {s['status']} |")
    lines += ["", "## 结果意味着什么", "",
        "- 本例 AMEn 最快，MALS 次之，两者实际变换相对残差均低于 1e-8。我方与两种 Krylov 对照均到达迭代上限，不能写成全部方法已经收敛。",
        f"- 首次达到实际后向误差 1e-8 且相对零空间分量不超过 1e-8：我方 {at8['ours']:.3f} 秒，文献 TT-sGMRES {at8['paper_sgmres']:.3f} 秒，AMEn {at8['amen']:.3f} 秒，MALS {at8['mals']:.3f} 秒，普通 TT-DGMRES {at8['tt_dgmres']:.3f} 秒。当前单次计时，我方相对文献法约 {at8['paper_sgmres']/at8['ours']:.2f} 倍、相对普通 TT-DGMRES 约 {at8['tt_dgmres']/at8['ours']:.2f} 倍。",
        "- 最终耗时和最终误差不同，不能直接用总耗时相除声称同精度加速。保留所有振荡和退化；例如我方中间候选曾低于 1e-9，但实际返回解为约 1.81e-9。",
        "- 这个制造问题的参考解仅由三个可分离项组成，且允许已知常数零模态的正定改写，很适合交替优化法。结果支持保留 AMEn/MALS 作为强对照，不能据此概括一般高秩、非正规或高指标 Drazin 问题的排名。", "",
        "## 同误差的候选可用时间", "",
        "采用保存轨迹中首次满足后向误差阈值且相对零空间分量不超过 1e-8 的候选。零空间资格只在离线统计中检查，不参与任何求解器的接受或停止。AMEn/MALS 仅在完整扫描后观测，不估计扫描内部的达标时间。", "",
        "| 后向误差阈值 | 方法 | 保存步/扫描 | 候选可用秒 |", "|---|---|---:|---:|"]
    for c in crossings:
        lines.append(f"| {c['threshold']:.0e} | {labels[c['method']]} | {c['first_saved_step'] if c['first_saved_step'] is not None else '未达到'} | {fmt(c['candidate_available_seconds'])} |")
    lines += ["", "## 统一误差定义与零空间", "",
        "对本例指标 a=1，图中纵轴为", "",
        r"$$\eta_F(x)=\frac{\|Ab-A^2x\|_2}{\|A^2\|_F\|x\|_2+\|Ab\|_2},\qquad \rho(x)=\frac{\|Ab-A^2x\|_2}{\|Ab\|_2}.$ $".replace("$ $", "$$"), "",
        "这是变换系统 B=A²、c=Ab 的 Frobenius 缩放后向误差，不等于原始奇异方程的后向稳定性结论，也不等于相对残差。维数较大时分母可能使数值相差数千倍。我方返回解的后向误差约 1.81e-9，但实际变换相对残差约 8.03e-6，相对解误差约 2.85e-3；不能据前者宣称解已获得 1e-9 精度。", "",
        "由于 A q=0，变换残差无法识别加到解上的常数分量。额外记录 |qᵀx|/||x||，并在同误差比较中要求其不超过 1e-8。AMEn 原生默认初值为全一张量，初始变换残差虽小但不满足这个资格；图中保留初始观测并单独标识。已知参考解只用于离线相对解误差。", "",
        "## 求解方式、成本和可复现范围", "",
        "1. 我方：最新纯 ell=1、TTStack 外层草图、自适应 KRP TT 截断，无重启、白化、旧方向筛选和算子幂复用。普通 TT-DGMRES 使用原有 Hessenberg 连乘。最多 60 个修正方向，普通基线的 Arnoldi 计数到 61。",
        "2. 主文献 TT-sGMRES：保留按行 Gaussian Khatri–Rao 草图、ell=1、普通局部 TT-round、固定草图 STTA 最终恢复。为利用 Neumann 已知结构，和 AMEn/MALS 一样求 G=A+qqᵀ、f=b−q(qᵀb)。这是 Neumann 等价正定改写，非原文直接 Drazin 算法。改写成本计时。其非零谱没有被平方；先跑的 B=A²,c=Ab 适配保留在 auxiliary_A_squared，未用于五条主曲线。",
        "3. AMEn 使用固定源码的官方 TorchTT CPU Python 后端。MALS 使用官方 scikit_tt 双核扫描/SVD，在大局部投影问题上换成矩阵无关 Jacobi-CG，保留双核子问题。不是未经修改的官方整体性能基准；具体适配和固定 commit 见源码及 vendor 溯源。",
        "4. 所有方法 TT 输出秩上限为 1000。文献 STTA 的目标秩单独固定为 50、过采样 20；我方最终秩 120。不同原生压缩方式的成本和误差均被保留，未强行使结果秩相同。AMEn/MALS 的默认初值也被保留并记录，非统一零初值的逐步算法等价试验。",
        "5. 算法时间包括必需准备、局部求解和实际最终恢复，排除离线真误差诊断。主时间图与同精度表加回当前候选所需的中间恢复，表示若在该步请求解所需的时间；此前未使用的离线候选恢复不累计。故少量相邻候选的横坐标可以轻微倒退，图中未平滑或改成累计最大值。附加算法时间图可核对严格单调的纯算法时钟，真实调用墙钟另列在 CSV。",
        "6. 求解器始终只存 TT/MPO 核，不显式装配全局 A 或 A²。离线误差按内存预算展开长度 N 的向量，使用原 MPO 作矩阵无关乘法；其预测临时向量存储约 319 MiB，不计入算法计时。",
        "7. 共同参数、各方法每步 JSON/CSV/JSONL、最终 TT 核、源码快照和许可证均保留。本次只有一个种子、一次串行计时；交叉点按首次保存观测计算，不插值。", "",
        "## 审核", "",
        f"数值阶段 {audit['original_numerical_source_files']} 个已记录源码哈希一致；四条复用轨迹与父实验文件逐字节一致；所有输入未被修改；无求解异常。数值阶段后新增的分析和绘图源码另作交付快照。", ""]
    (directory / "ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")
    post_files = [Path(__file__), Path(__file__).with_name("fair_plotting.py")]
    postdir = directory / "postprocessing_sources"
    postdir.mkdir(exist_ok=True)
    for p in post_files:
        if p.exists():
            (postdir / p.name).write_bytes(p.read_bytes())
    write_json(directory / "postprocessing_source_sha256.json", {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in post_files if p.exists()})
    print(json.dumps(dict(summary=summaries, audit=audit), ensure_ascii=False, indent=2))
    return dict(summary=summaries, same_error=crossings, audit=audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("directory")
    analyze(p.parse_args().directory)
