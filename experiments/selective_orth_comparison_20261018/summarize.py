"""Verify all attempted runs and report paired timing without hiding failures."""
from __future__ import annotations

import csv
import hashlib
import html
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/experiments/selective_orth_comparison_20261018"


def read(name):
    return [json.loads(line) for line in (OUT / name).read_text(encoding="utf-8").splitlines()]


def eligible(r):
    return (r["status"] == "completed" and r["summary"]["status"] == "sketch_tolerance_met"
            and r["accuracy_met"])


def med(values):
    return st.median(values) if values else None


def table(headers, rows):
    return "<table><thead><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in headers) + \
           "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>" for row in rows) + "</tbody></table>"


def fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def main():
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    runs, fixed = read("solver.jsonl"), read("fixed_work.jsonl")
    expected = {f"{c['name']}_{s}_{r}_{mode}" for c in protocol["cases"]
                for s, r in protocol["seed_pairs"] for mode in ("ell1", "selective")}
    for data in (runs, fixed):
        assert len(data) == len(expected) == 18
        assert {r["key"] for r in data} == expected
        for r in data:
            if r["status"] == "completed":
                assert r["invariants_passed"]
                assert r["summary"]["physical_residual_checks_in_solver"] == 0
                assert len(r["history"]) == r["summary"]["iterations"]
                assert len(r["orth_steps"]) == r["summary"]["iterations"] - 1
    for path, digest in protocol["source_hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    assert all(r["status"] == "completed" and len(r["orth_steps"]) == 20 for r in fixed)
    groups, full_pairs, prefix_pairs = [], [], []
    for case in protocol["cases"]:
        name = case["name"]
        rr = [r for r in runs if r["case"]["name"] == name]
        ff = [r for r in fixed if r["case"]["name"] == name]
        pairs, fp = [], []
        for sketch_seed, round_seed in protocol["seed_pairs"]:
            a, b = [next(r for r in rr if r["sketch_seed"] == sketch_seed and r["mode"] == mode)
                    for mode in ("ell1", "selective")]
            pair = dict(case=name, sketch_seed=sketch_seed, round_seed=round_seed,
                        ell1_status=a.get("summary", {}).get("status", a["status"]),
                        selective_status=b.get("summary", {}).get("status", b["status"]),
                        comparable=eligible(a) and eligible(b))
            if pair["comparable"]:
                pair.update(ell1_seconds=a["total_seconds"], selective_seconds=b["total_seconds"],
                            ratio=b["total_seconds"] / a["total_seconds"],
                            ell1_iterations=a["summary"]["iterations"], selective_iterations=b["summary"]["iterations"],
                            ell1_orth_seconds=a["basis_generation_seconds"], selective_orth_seconds=b["basis_generation_seconds"],
                            orth_ratio=b["basis_generation_seconds"] / a["basis_generation_seconds"])
                pairs.append(pair)
            full_pairs.append(pair)
            a, b = [next(r for r in ff if r["sketch_seed"] == sketch_seed and r["mode"] == mode)
                    for mode in ("ell1", "selective")]
            aa, bb = a["history"][20]["elapsed_seconds"], b["history"][20]["elapsed_seconds"]
            fpair = dict(case=name, sketch_seed=sketch_seed, round_seed=round_seed,
                         ell1_prefix_seconds=aa, selective_prefix_seconds=bb, prefix_ratio=bb / aa,
                         ell1_orth_seconds=a["basis_generation_seconds"], selective_orth_seconds=b["basis_generation_seconds"],
                         orth_ratio=b["basis_generation_seconds"] / a["basis_generation_seconds"],
                         ell1_inner_seconds=sum(t["timings"].get("inner", 0) for t in a["orth_steps"]),
                         selective_inner_seconds=sum(t["timings"].get("inner", 0) for t in b["orth_steps"]),
                         selective_screen_seconds=b["screening_seconds"],
                         ell1_round_seconds=sum(t["timings"].get("round", 0) for t in a["orth_steps"]),
                         selective_round_seconds=sum(t["timings"].get("round", 0) for t in b["orth_steps"]))
            fp.append(fpair)
            prefix_pairs.append(fpair)
        group = dict(case=name, N=next(r["problem_metadata"]["N"] for r in rr if r["status"] == "completed"),
                     comparable_pairs=len(pairs),
                     median_ell1_seconds=med([p["ell1_seconds"] for p in pairs]),
                     median_selective_seconds=med([p["selective_seconds"] for p in pairs]),
                     paired_ratio=med([p["ratio"] for p in pairs]),
                     paired_orth_ratio=med([p["orth_ratio"] for p in pairs]),
                     ell1_iterations=[p["ell1_iterations"] for p in pairs],
                     selective_iterations=[p["selective_iterations"] for p in pairs],
                     fixed_prefix_ratio=med([p["prefix_ratio"] for p in fp]),
                     fixed_orth_ratio=med([p["orth_ratio"] for p in fp]),
                     fixed_ell1_seconds=med([p["ell1_prefix_seconds"] for p in fp]),
                     fixed_selective_seconds=med([p["selective_prefix_seconds"] for p in fp]),
                     fixed_ell1_orth_seconds=med([p["ell1_orth_seconds"] for p in fp]),
                     fixed_selective_orth_seconds=med([p["selective_orth_seconds"] for p in fp]))
        for mode in ("ell1", "selective"):
            arm = [r for r in rr if r["mode"] == mode]
            group[mode + "_status"] = dict(attempted=3, errors=sum(r["status"] != "completed" for r in arm),
                                             sketch_converged=sum(r.get("summary", {}).get("status") == "sketch_tolerance_met" for r in arm),
                                             accuracy_eligible=sum(eligible(r) for r in arm))
            group[mode + "_corrections_per_step"] = med([r["corrections_per_step"] for r in arm if r["status"] == "completed"])
        groups.append(group)
    summary = dict(groups=groups, paired_full=full_pairs, paired_fixed=prefix_pairs,
                   errors=[dict(key=r["key"], error=r["error"], wall_to_error=r["wall_to_error"], traceback=r["traceback"])
                           for r in runs if r["status"] != "completed"],
                   verification=dict(expected_full=18, observed_full=len(runs), expected_fixed=18,
                                     observed_fixed=len(fixed), source_hashes_match=True,
                                     no_solver_physical_residual_checks=True, correction_cap=4),
                   aggregation="medians of paired ratios; full only matched converged and accuracy-eligible pairs; all failures retained")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    allrows = []
    for stage, data in (("full", runs), ("fixed20", fixed)):
        for r in data:
            s, d = r.get("summary", {}), r.get("diagnostics", {})
            allrows.append(dict(stage=stage, case=r["case"]["name"], sketch_seed=r["sketch_seed"], round_seed=r["round_seed"],
                                method=r["mode"], status=s.get("status", r["status"]), seconds=r.get("total_seconds"),
                                iterations=s.get("iterations"), basis_generation_seconds=r.get("basis_generation_seconds"),
                                screening_seconds=r.get("screening_seconds"), corrections_per_step=r.get("corrections_per_step"),
                                peak_basis_rank=s.get("peak_basis_rank"), sketch_residual=s.get("sketched_relative_residual"),
                                transformed_residual=d.get("transformed_rel_residual"), forward_error=d.get("drazin_forward_error"),
                                accuracy_met=r.get("accuracy_met"), error=r.get("error")))
    with (OUT / "all_runs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(allrows[0]))
        writer.writeheader()
        writer.writerows(allrows)
    content = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>TT-DGMRES正交化对比实验</title>
    <style>body{font-family:system-ui,'Microsoft YaHei',sans-serif;color:#172c40;background:#f4f6f8;margin:0;line-height:1.7}
    main{max-width:1100px;margin:36px auto;background:white;padding:36px 44px;border-radius:12px}h1{font-size:28px}h2{font-size:20px;margin-top:30px}
    table{border-collapse:collapse;width:100%;font-size:14px;margin:16px 0}th{background:#eaf0f5;text-align:left}th,td{border-bottom:1px solid #dce3e9;padding:9px}
    .note{padding:16px;background:#fff5df;border-left:4px solid #b98928}code{font-size:13px}a{color:#215b8d}</style><main>
    <h1>TT-DGMRES：ℓ=1与选择性不完全正交化</h1>
    <p>2026-10-18。本轮保持外层正交TTStack及直接算子链收缩、内部KR随机自适应截断不变，比较正交化策略。</p>
    <p>选择性版本：先修正最新方向；扫描所有旧基的真实TT内积；从相关性超过0.1的旧方向中选至多两个，逐次刷新系数后修正；最后对已修正方向最多补一次。每步最多4次减法与截断，另有一次初始Av截断。阈值固定，没有根据本轮结果调参。</p>
    <h2>达到同一精度要求的总耗时</h2><p>总时间包括草图构造、求解及最终解重构。仅将同种子两组均成功返回、满足草图阈值且通过事后精度评价的配对用于耗时比；未成功的运行全部保留。比值为配对比值的中位数，不是分别取中位数后相除。</p>"""
    content += table(["算例", "N", "可比配对/3", "ℓ=1秒", "选择性秒", "总耗时倍数", "ℓ=1步数", "选择性步数"],
                     [[g["case"],g["N"],g["comparable_pairs"],fmt(g["median_ell1_seconds"]),fmt(g["median_selective_seconds"]),
                       fmt(g["paired_ratio"],2),str(g["ell1_iterations"]),str(g["selective_iterations"])] for g in groups])
    content += "<h2>固定工作量：20次基扩展＋21次小最小二乘</h2><p>三组算例各3对种子全部完成。表中时间截止第21次最小二乘结束，不含最终重构；这组实验故意不要求收敛。基生成时间包括初始Av截断、内积筛选、修正截断、范数及归一化。</p>"
    content += table(["算例", "ℓ=1前缀秒", "选择性前缀秒", "前缀倍数", "ℓ=1基生成秒", "选择性基生成秒", "基生成倍数"],
                     [[g["case"],fmt(g["fixed_ell1_seconds"]),fmt(g["fixed_selective_seconds"]),fmt(g["fixed_prefix_ratio"],2),
                       fmt(g["fixed_ell1_orth_seconds"]),fmt(g["fixed_selective_orth_seconds"]),fmt(g["fixed_orth_ratio"],2)] for g in groups])
    content += "<h2>全部正式运行及异常</h2><p class='note'>最终重构失败属于现有随机自适应截断程序的误差估计检查失败，不能把失败前耗时当作成功求解时间。达到迭代上限也不能与已收敛运行声称同精度速度比。Jordan算例中，即便草图判据满足，解误差仍可能较大，见下表。</p>"
    content += table(["算例/种子", "方法", "状态", "秒", "步数", "真实变换残差", "Drazin解相对误差"],
                     [[r["case"]+"/"+str(r["sketch_seed"]),r["method"],r["status"],fmt(r["seconds"]),r["iterations"],
                       "—" if r["transformed_residual"] is None else f"{r['transformed_residual']:.2e}",
                       "—" if r["forward_error"] is None else f"{r['forward_error']:.2e}"] for r in allrows if r["stage"] == "full"])
    content += "<h2>设置与适用范围</h2><ul><li>CPU双精度，PyTorch及BLAS均为单线程；每次运行串行执行，配对及方法顺序打乱。</li><li>草图384行，TTStack块秩8、48块；Drazin指数：Neumann为1，Jordan–Neumann为2。</li><li>草图停止阈值10⁻⁹，截断精度10⁻¹¹，最多160步。KR自适应截断：初始块8、增量8、验证样本16、安全系数0.5。</li><li>每对使用相同的外层草图种子和截断初始种子；新增截断会消耗更多随机数，后续随机流并不逐调用相同。</li><li>事后精度评价：变换残差≤10⁻⁵、已知Drazin解误差≤10⁻³；这些评价不参与迭代停止或参数选择，也不计入求解时间。</li><li>本轮不计算完整基的条件数，不能凭迭代数减少就断言V的病态问题已解决。结果限于这组测试问题和当前实现。</li></ul>"
    content += "<p><a href='all_runs.csv'>全部运行CSV</a> · <a href='summary.json'>汇总与配对明细</a> · <a href='protocol.json'>完整实验协议</a> · <a href='solver.jsonl'>正式运行原始记录</a> · <a href='fixed_work.jsonl'>固定工作量记录</a></p></main></html>"
    (OUT / "对比报告.html").write_text(content, encoding="utf-8")
    print(json.dumps(groups, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
