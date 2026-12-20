"""Audit saved results and compare first recorded equal-error candidates."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from .config import METHODS, LABELS


def available_seconds(row):
    return float(row["algorithm_seconds"]) + (0. if row.get("reconstruction_charged_to_algorithm", True)
                                               else float(row.get("reconstruction_seconds", 0.)))


def analyze(directory):
    directory = Path(directory)
    records = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    by_method = {r["method"]: r for r in records}
    settings = json.loads((directory / "settings.json").read_text(encoding="utf-8"))
    expected = set(settings["methods"])
    if set(by_method) != expected:
        raise ValueError("Incomplete result collection")
    cfg = settings["solver_config"]
    range_tol = 1e-8
    summaries = []
    for method in METHODS:
        if method not in by_method:
            continue
        r = by_method[method]
        s, t, history = r["summary"], r["terminal"], r["history"]
        if not s.get("input_problem_unchanged", False):
            raise AssertionError(f"Input mutation detected for {method}")
        for row in history:
            if row.get("backward_error") is not None and (not math.isfinite(row["backward_error"]) or row["backward_error"] < 0):
                raise AssertionError("Invalid actual backward error")
        finite_times = [h["algorithm_seconds"] for h in history if h.get("algorithm_seconds") is not None]
        if any(b < a for a, b in zip(finite_times, finite_times[1:])):
            raise AssertionError("Nonmonotone algorithm clock")
        actual_met = (t.get("transformed_relative_residual", math.inf) <= cfg["tolerance"]
                      and t.get("relative_nullspace_component", math.inf) <= range_tol)
        summaries.append(dict(method=method, label=LABELS[method], status=s.get("status"), error=s.get("error"),
            algorithm_seconds=s.get("algorithm_seconds"), wall_seconds=s.get("wall_seconds"),
            iterations=s.get("iterations"), final_backward_error=t.get("backward_error"),
            actual_transformed_relative_residual=t.get("transformed_relative_residual"),
            relative_solution_error=t.get("relative_solution_error"),
            relative_nullspace_component=t.get("relative_nullspace_component"),
            actual_common_target_met=actual_met, final_rank=s.get("final_rank"),
            peak_recorded_candidate_rank=max((h.get("rank", 0) for h in history), default=0)))
    comparison = []
    for threshold in (1e-6, 1e-8, 1e-9):
        for method in METHODS:
            if method not in by_method:
                continue
            history = by_method[method]["history"]
            raw_hit = next((h for h in history if h.get("backward_error") is not None
                            and h["backward_error"] <= threshold), None)
            hit = next((h for h in history if h.get("backward_error") is not None
                        and h["backward_error"] <= threshold
                        and h.get("relative_nullspace_component", math.inf) <= range_tol), None)
            comparison.append(dict(threshold=threshold, method=method,
                first_step=hit["iteration"] if hit else None,
                candidate_available_seconds=available_seconds(hit) if hit else None,
                actual_backward_error=hit["backward_error"] if hit else None,
                relative_nullspace_component=hit["relative_nullspace_component"] if hit else None,
                raw_backward_error_first_step=raw_hit["iteration"] if raw_hit else None,
                range_eligibility_threshold=range_tol))
    with (directory / "same_error_comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(comparison[0]));writer.writeheader();writer.writerows(comparison)
    env = json.loads((directory / "environment.json").read_text(encoding="utf-8"))
    source_checks = {p: Path(p).is_file() and hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest
                     for p,digest in env["source_sha256"].items()}
    audit = dict(expected_methods=sorted(expected), recorded_methods=sorted(by_method),
                 all_original_inputs_unchanged=all(s["input_problem_unchanged"] for s in (r["summary"] for r in records)),
                 all_source_hashes_match=all(source_checks.values()), source_file_count=len(source_checks),
                 source_mismatches=[p for p,ok in source_checks.items() if not ok],
                 methods_with_errors=[s["method"] for s in summaries if s["error"]],
                 range_eligibility=range_tol,
                 timing="Algorithm preparation and real final updates included; observer and nonterminal diagnostic reconstructions excluded; first-candidate table adds back reconstruction",
                 same_error_rules="First saved crossing, no interpolation or smoothing; zero-mean eligibility checked offline only, never changes a solver decision")
    result = dict(summary=summaries, same_error=comparison, audit=audit)
    (directory / "comparison.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    lines=["# Neumann 12^6：我方方法与四种对照", "",
           "共同目标是原始奇异Neumann系统的 Drazin 解。所有误差都由原始A、b独立评价，不以各适配器自己的小残差代替实际误差。", "",
           "| 方法 | 算法秒 | 最终实际后向误差 | 实际变换相对残差 | 相对解误差 | 相对零空间分量 | 最终秩 | 原生状态 |",
           "|---|---:|---:|---:|---:|---:|---:|---|"]
    def fmt(v): return "—" if v is None else f"{v:.3e}"
    for s in summaries:
        lines.append(f"| {s['label']} | {fmt(s['algorithm_seconds'])} | {fmt(s['final_backward_error'])} | {fmt(s['actual_transformed_relative_residual'])} | {fmt(s['relative_solution_error'])} | {fmt(s['relative_nullspace_component'])} | {s['final_rank']} | {s['status']} |")
    lines += ["", "## 首次达到相同实际后向误差", "",
              "以下统计保存轨迹中首次取得候选解的时间，包含该候选所需的组装。为保证比较的是零均值Drazin解，另要求该候选相对零空间分量不超过1e-8；这个资格检查仅用于离线比较，不用于求解器停止。原始后向误差首次达标步数也保留在CSV中。AMEn/MALS只在每次扫描结束保存，因此不推断扫描内部何时达标。", "",
              "| 后向误差阈值 | 方法 | 保存步/扫描 | 候选可用秒 |", "|---|---|---:|---:|"]
    for c in comparison:
        lines.append(f"| {c['threshold']:.0e} | {LABELS[c['method']]} | {c['first_step'] if c['first_step'] is not None else '未达到'} | {fmt(c['candidate_available_seconds'])} |")
    lines += ["", "## 实现与公平性说明", "",
              "- 我方方法沿用最新纯ell=1、自适应KRP截断和TTStack外层草图，不重启、白化、筛选旧方向或复用算子幂。",
              "- 文献增强TT-sGMRES采用按行Gaussian Khatri–Rao草图、局部普通TT-round、STTA统一恢复；为求Drazin解应用于B=A^2,c=Ab，每次B作用由两次原始MPO行动实现。这是明确的变换系统适配，未经宣称的原文直接Drazin算法。",
              "- AMEn和MALS求解G=A+qq^T、f=b-q(q^Tb)，q是已知归一化常数零模态。G正定且唯一解恰为A^D b；构造不使用参考解，其成本计入求解器。",
              "- 四种对照保留各自合理的原生停止规则，实际公共目标是否达到另列记录，不把局部收敛或迭代变化小直接当作公共误差达标。",
              "- 只存TT向量和MPO算子；离线误差可按预算展开向量作矩阵无关乘法，不显式装配全局A。",
              "- 主图按时间比较全部五法；Krylov迭代与ALS扫描分开画，不将它们视为同等计算工作。",
              "- 单个问题种子和单次计时，不能视为重复试验的统计提速结论；没有为了得到更好曲线而删除振荡。", "",
              f"源码一致性：{audit['all_source_hashes_match']}；代码文件数：{audit['source_file_count']}；求解错误：{audit['methods_with_errors']}。", ""]
    (directory / "ANALYSIS.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument("directory")
    analyze(parser.parse_args().directory)
