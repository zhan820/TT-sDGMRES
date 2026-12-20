"""Summarize the recorded 2x2 benchmark; standard-library-only, no solver runs.

Usage: python summarize.py [--out OUTPUT_DIRECTORY]
Incomplete JSONL snapshots are supported and prominently marked incomplete.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import html
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "output/experiments/ttstack_paper_sync_20261018"
BASELINE = "gaussian_assembled"
LABELS = {
    BASELINE: "原版：高斯 TTStack＋组装算子像",
    "orthogonal_assembled": "仅改①：正交 TTStack＋组装算子像",
    "gaussian_fused": "仅改②：高斯 TTStack＋直接收缩",
    "orthogonal_fused": "同时改①②：正交 TTStack＋直接收缩",
}


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def median(values):
    values = [v for v in values if finite(v)]
    return statistics.median(values) if values else None


def value_range(values):
    values = [v for v in values if finite(v)]
    return [min(values), max(values)] if values else None


def completed(record):
    return record.get("status") == "completed"


def eligible(record):
    return (completed(record)
            and record.get("summary", {}).get("status") == "sketch_tolerance_met"
            and record.get("accuracy_met") is True
            and finite(record.get("total_seconds")) and record["total_seconds"] > 0)


def load_records(path):
    """Keep the last recorded attempt per key, and report duplicates/errors."""
    records, warnings, duplicate_keys = {}, [], []
    if not path.exists():
        return records, ["solver.jsonl 尚未生成。"], duplicate_keys
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            key = record["key"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            warnings.append(f"第 {number} 行尚不完整或格式异常，未纳入统计：{type(exc).__name__}")
            continue
        if key in records:
            duplicate_keys.append(key)
        records[key] = record
    if duplicate_keys:
        warnings.append("存在重复记录；每个 key 采用最后一次记录，不按最快结果择优。")
    return records, warnings, duplicate_keys


def summarize(out):
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    records, warnings, duplicates = load_records(out / "solver.jsonl")
    expected = [f"{case['name']}_{seed}_{arm}" for case in protocol["cases"]
                for seed in protocol["seeds"][case["name"]]
                for arm in protocol["case_arms"][case["name"]]]
    missing = [key for key in expected if key not in records]
    unexpected = [key for key in records if key not in set(expected)]
    if unexpected:
        warnings.append("发现协议之外的记录，未计入本次正式对比。")
    selected = [records[key] for key in expected if key in records]
    solver_checks = sum(r.get("summary", {}).get("physical_residual_checks_in_solver", 0)
                        for r in selected)
    if solver_checks:
        warnings.append("日志显示求解器内存在物理残差检查；请核对其与协议的差异。")
    rows = []
    for case in protocol["cases"]:
        name = case["name"]
        seeds = protocol["seeds"][name]
        for arm in protocol["case_arms"][name]:
            group = [records[f"{name}_{seed}_{arm}"] for seed in seeds
                     if f"{name}_{seed}_{arm}" in records]
            done = [r for r in group if completed(r)]
            valid = [r for r in group if eligible(r)]
            statuses = Counter(f"{r.get('status', 'unknown')}/{r.get('summary', {}).get('status', '-') }"
                               for r in group)
            pairs = []
            for seed in seeds:
                a = records.get(f"{name}_{seed}_{arm}", {})
                b = records.get(f"{name}_{seed}_{BASELINE}", {})
                if eligible(a) and eligible(b):
                    ratio = a["total_seconds"] / b["total_seconds"]
                    pairs.append(dict(seed=seed, arm_total_seconds=a["total_seconds"],
                                      baseline_total_seconds=b["total_seconds"],
                                      arm_over_baseline=ratio, speedup=b["total_seconds"] / a["total_seconds"],
                                      time_reduction_percent=100 * (1 - ratio)))
            phase = lambda r: r.get("summary", {}).get("timings", {})
            summary = lambda r: r.get("summary", {})
            diag = lambda r: r.get("diagnostics", {})
            actual_rank = value_range(summary(r).get("peak_unrounded_image_rank") for r in valid)
            equivalent_rank = value_range(summary(r).get("peak_equivalent_image_rank") for r in valid)
            row = dict(
                case=name, n=case["n"], d=case["d"], N=case["n"] ** case["d"],
                arm=arm, label=LABELS.get(arm, arm), exploratory=len(seeds) == 1,
                expected=len(seeds), recorded=len(group), completed=len(done), eligible=len(valid),
                pending=len(seeds) - len(group), failures=len(group) - len(valid),
                statuses=dict(statuses),
                median_total_seconds=median(r.get("total_seconds") for r in valid),
                median_setup_seconds=median(r.get("setup_seconds") for r in valid),
                median_solver_seconds=median(summary(r).get("total_seconds") for r in valid),
                median_iterations=median(summary(r).get("iterations") for r in valid),
                median_sketch_matvec_seconds=median(phase(r).get("sketch", 0) + phase(r).get("matvec", 0)
                                                    for r in valid),
                median_round_seconds=median(phase(r).get("round") for r in valid),
                median_reconstruction_seconds=median(phase(r).get("reconstruction") for r in valid),
                peak_materialized_image_rank=actual_rank[1] if actual_rank else None,
                peak_equivalent_image_rank=equivalent_rank[1] if equivalent_rank else None,
                transformed_rel_residual_range=value_range(diag(r).get("transformed_rel_residual") for r in done),
                drazin_forward_error_range=value_range(diag(r).get("drazin_forward_error") for r in done),
                sketched_relative_residual_range=value_range(summary(r).get("sketched_relative_residual") for r in done),
                ordinary_rel_residual_range=value_range(diag(r).get("ordinary_rel_residual") for r in done),
                paired_count=len(pairs), paired_arm_over_baseline=median(p["arm_over_baseline"] for p in pairs),
                paired_speedup=median(p["speedup"] for p in pairs),
                paired_time_reduction_percent=median(p["time_reduction_percent"] for p in pairs), pairs=pairs,
            )
            rows.append(row)
    failures = [dict(key=r.get("key"), status=r.get("status"),
                     solver_status=r.get("summary", {}).get("status"), accuracy_met=r.get("accuracy_met"),
                     error=r.get("error"), diagnostics=r.get("diagnostics", {}))
                for r in selected if not eligible(r)]
    result = dict(
        generated_at=datetime.now().isoformat(timespec="seconds"), complete=not missing and not warnings,
        expected_runs=len(expected), recorded_runs=len(selected), completed_runs=sum(completed(r) for r in selected),
        eligible_runs=sum(eligible(r) for r in selected), missing_keys=missing, unexpected_keys=unexpected,
        duplicate_keys=duplicates, warnings=warnings, failures=failures,
        physical_residual_checks_in_solver=solver_checks,
        aggregation="time medians use eligible completed runs; each speed ratio is paired by case and seed before its median",
        eligibility="completed; solver status sketch_tolerance_met; accuracy_met true; positive finite total_seconds",
        accuracy_ranges="all completed runs, including any run ineligible for timing comparison",
        protocol=protocol, rows=rows,
    )
    return result


def esc(value):
    return html.escape(str(value))


def fmt(value, decimals=3):
    return "—" if value is None else f"{value:.{decimals}f}"


def scientific_range(values):
    if values is None:
        return "—"
    return f"{values[0]:.2e}" if values[0] == values[1] else f"{values[0]:.2e} ～ {values[1]:.2e}"


def reduction(value):
    if value is None:
        return "—"
    return f"缩短 {value:.1f}%" if value >= 0 else f"增加 {-value:.1f}%"


def write_html(out, result):
    p = result["protocol"]
    complete = result["complete"]
    status = "正式记录已齐全" if complete else "实验尚未完整 / 数据待核对"
    status_class = "success" if complete and not result["failures"] else "notice"
    sections = []
    for case in p["cases"]:
        rows = [row for row in result["rows"] if row["case"] == case["name"]]
        timing_rows, quality_rows = [], []
        for row in rows:
            highlight = ' class="highlight"' if row["arm"] == "orthogonal_fused" else ""
            actual = row["peak_materialized_image_rank"]
            rank_label = "未组装（0）" if actual == 0 else esc(actual) if actual is not None else "—"
            timing_rows.append(f"""<tr{highlight}><td>{esc(row['label'])}</td>
<td>{row['eligible']}/{row['expected']}</td><td>{fmt(row['median_total_seconds'])}</td>
<td>{fmt(row['median_setup_seconds'], 4)}</td><td>{fmt(row['median_iterations'], 0)}</td>
<td>{reduction(row['paired_time_reduction_percent'])}<small>{row['paired_count']} 对，{fmt(row['paired_speedup'], 2)}×</small></td>
<td>{fmt(row['median_sketch_matvec_seconds'])}</td><td>{fmt(row['median_round_seconds'])}</td>
<td>{rank_label} / {esc(row['peak_equivalent_image_rank']) if row['peak_equivalent_image_rank'] is not None else '—'}</td></tr>""")
            quality_rows.append(f"""<tr><td>{esc(row['label'])}</td>
<td>{scientific_range(row['transformed_rel_residual_range'])}</td>
<td>{scientific_range(row['drazin_forward_error_range'])}</td>
<td>{esc('; '.join(f'{key}: {count}' for key, count in row['statuses'].items()) or '等待记录')}</td></tr>""")
        note = "只有 1 对种子，属于探索性结果，不估计稳定提速幅度。" if rows[0]["exploratory"] else "3 个配对种子；先逐种子计算相对原版的比值，再取中位数。"
        sections.append(f"""<section><h2>{esc(case['name'])} <span>N = {case['n'] ** case['d']:,}，d = {case['d']}</span></h2>
<p class="muted">{note}</p><div class="table-wrap"><table><thead><tr><th>方案</th><th>有效/计划</th>
<th>总耗时 / s</th><th>构造 / s</th><th>迭代</th><th>相对原版</th><th>草图＋算子 / s</th>
<th>自适应截断 / s</th><th>算子像峰值秩<br>实际 / 等效</th></tr></thead><tbody>{''.join(timing_rows)}</tbody></table></div>
<details><summary>精度与运行状态</summary><div class="table-wrap"><table><thead><tr><th>方案</th>
<th>变换相对残差范围</th><th>Drazin 解前向误差范围</th><th>记录状态</th></tr></thead>
<tbody>{''.join(quality_rows)}</tbody></table></div></details></section>""")
    warning_html = ""
    if result["warnings"] or result["missing_keys"] or result["failures"]:
        warning_html = '<section><h2>未完成或异常记录</h2>'
        if result["warnings"]:
            warning_html += '<ul>' + ''.join(f'<li>{esc(w)}</li>' for w in result["warnings"]) + '</ul>'
        if result["missing_keys"]:
            warning_html += '<p>尚缺记录：</p><pre>' + esc('\n'.join(result["missing_keys"])) + '</pre>'
        if result["failures"]:
            warning_html += '<p>以下记录未纳入有效耗时对比：</p><pre>' + esc(json.dumps(result["failures"], ensure_ascii=False, indent=2)) + '</pre>'
        warning_html += '</section>'
    hashes = ''.join(f'<tr><td>{esc(path)}</td><td><code>{esc(digest)}</code></td></tr>'
                     for path, digest in p.get("source_hashes", {}).items())
    document = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>TTStack 原文同步对比</title>
<style>body{{margin:0;background:#f2f5fa;color:#182338;font:15px/1.65 'Microsoft YaHei','Segoe UI',sans-serif}}
main{{max-width:1320px;margin:auto;padding:34px 24px 56px}}h1{{font-size:29px;line-height:1.3;margin:0 0 12px}}h2{{font-size:20px;margin:0 0 8px}}h2 span{{font-size:14px;font-weight:400;color:#5e6c82;margin-left:12px}}
section{{background:white;border:1px solid #dce3ed;border-radius:12px;padding:22px;margin:18px 0;box-shadow:0 2px 7px #13213a05}}
.muted,small{{color:#617087}}small{{display:block;font-size:12px}}.status{{border-left:4px solid;padding:12px 16px;background:white;margin:20px 0}}.success{{border-color:#30835c}}.notice{{border-color:#c2802d;background:#fff8e8}}
.table-wrap{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{padding:11px 10px;text-align:right;border-bottom:1px solid #e5eaf1;vertical-align:middle;white-space:nowrap}}th{{color:#52627b;background:#f5f7fb;font-weight:600}}th:first-child,td:first-child{{text-align:left}}.highlight{{background:#edf5ff}}
details{{margin-top:16px}}summary{{cursor:pointer;color:#315c92}}a{{color:#255c9b}}code,pre{{font-family:Consolas,monospace;font-size:12px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:14px}}.protocol p{{margin:7px 0}}footer{{color:#657287;font-size:12px;margin-top:24px}}</style></head>
<body><main><p class="muted">TT-DGMRES · 与 TTSTAK.pdf 方法同步</p><h1>正交 TTStack 与直接算子收缩的对比</h1>
<p>① 用原文的正交 TTStack 替换普通高斯 TTStack；② 将 S A<sup>a+1</sup>v 作为张量网络直接收缩，避免组装算子像 TT 核。</p>
<div class="status {status_class}"><strong>{status}</strong><br>计划 {result['expected_runs']} 次，已记录 {result['recorded_runs']} 次，完成 {result['completed_runs']} 次，满足比较条件 {result['eligible_runs']} 次。</div>
{''.join(sections)}{warning_html}
<section class="protocol"><h2>统计口径与保持不变的设置</h2>
<p>总耗时 = 草图构造＋完整求解（含最终解重构）；不包含问题生成、预热和运行结束后的诊断。表中耗时、迭代数取有效完成记录的中位数；有效记录需达到草图停止阈值、满足协议精度要求且具有有限正耗时。</p>
<p>直接收缩把部分算子工作计入草图阶段，因此统一比较“草图＋算子”耗时。实际算子像秩 0 表示没有组装该 TT，不表示数学上的算子像为零；等效秩是若组装乘积时的秩。两者均不是进程峰值内存。</p>
<p>精度范围使用全部完成记录，包含可能未通过质量条件的运行。运行结束后计算变换相对残差与已知 Drazin 解误差，仅用于实验评估；求解器停止准则仍为草图最小二乘残差，没有加入残差复核控制。日志中的求解器内物理残差检查次数：{result['physical_residual_checks_in_solver']}。</p>
<p>草图维数 s={p.get('rows')}，R={p.get('block_rank')}，P={p.get('blocks')}；CPU {p.get('dtype')}，{p.get('torch_threads')} 线程；工作区预算 {p.get('workspace_bytes', 0) / 1024**2:.0f} MiB。</p>
<p>内部截断仍用原 Khatri–Rao 随机化自适应方法：初始/增量/验证样本 8/8/16，安全系数 0.5，独立随机数流不变。仍用真实 TT 内积的窗口 MGS，窗口 {p['settings'].get('window')}；maxit={p['settings'].get('maxit')}，tol={p['settings'].get('tol')}，截断阈值 {p['settings'].get('round_eps')}。</p>
<p>实验精度条件：变换相对残差 ≤ 10<sup>−5</sup>，Drazin 解前向误差 ≤ 10<sup>−3</sup>。这些是实验评价阈值，不构成 OSE 概率保证。最大规模只有一个配对种子，结论仅作探索。</p>
<p>依据：TTSTAK.pdf 第 5 页 Definition 3.4、式 (5)，第 16 页 §5.2.2 / Figure 4；连续算子幂的直接收缩是本实现对该收缩思路的推广。</p></section>
<section><h2>可复现记录</h2><p><a href="protocol.json">实验协议及源码哈希</a> · <a href="solver.jsonl">原始逐次结果</a> · <a href="summary.json">汇总 JSON</a> · <a href="summary.csv">汇总 CSV</a></p>
<p class="muted">输出目录：{esc(str(out.resolve()))}</p><details><summary>运行协议保存的 SHA-256</summary><div class="table-wrap"><table><thead><tr><th>源码相对路径</th><th>SHA-256</th></tr></thead><tbody>{hashes}</tbody></table></div></details></section>
<footer>生成于 {esc(result['generated_at'])}。配对比值的中位数通常不同于两个耗时中位数之比；正值“缩短”表示更快，负值表示耗时增加。</footer></main></body></html>"""
    (out / "TTStack原文同步对比报告.html").write_text(document, encoding="utf-8")


def write_outputs(out, result):
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    flat = []
    for row in result["rows"]:
        item = {key: value for key, value in row.items() if key != "pairs"}
        for key, value in list(item.items()):
            if key.endswith("_range"):
                del item[key]
                item[key + "_min"] = value[0] if value else None
                item[key + "_max"] = value[1] if value else None
            elif isinstance(value, dict):
                item[key] = json.dumps(value, ensure_ascii=False)
        flat.append(item)
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]) if flat else ["case", "arm"])
        writer.writeheader()
        writer.writerows(flat)
    write_html(out, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = summarize(args.out)
    write_outputs(args.out, result)
    print(json.dumps({key: result[key] for key in ["complete", "expected_runs", "recorded_runs", "eligible_runs"]}, ensure_ascii=False))
    print(args.out / "TTStack原文同步对比报告.html")


if __name__ == "__main__":
    main()
