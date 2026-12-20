"""Report all outcomes, freeze imported sources, and append saved figures."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.restart_reuse_comparison_20261029.run import write_json


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source(cell):
    value = cell.get("source", "")
    return "".join(value) if isinstance(value, list) else value


def main(runroot, notebook=None):
    runroot = Path(runroot).resolve()
    cfg = read(runroot/"config.json")
    results = {(m, seed): read(runroot/f"{m}_seed{seed}"/"result.json")
               for seed in cfg["seeds"] for m in cfg["methods"]}
    labels = dict(plain="ℓ=1，不重启不复用", reuse_only="仅复用", restart_only="仅重启",
                  restart_reuse="重启＋复用")
    rows = []
    for m in cfg["methods"]:
        summaries = [results[m, seed]["summary"] for seed in cfg["seeds"]]
        rows.append(dict(method=m, median_seconds=statistics.median(s["algorithm_seconds"] for s in summaries),
                         successes=sum(s["actual_accuracy_target_met"] for s in summaries),
                         iterations=[s["iterations"] for s in summaries],
                         errors=[s["final_metrics"]["backward_error"] for s in summaries],
                         relative_nullspace_drift=[s["final_metrics"]["relative_generalized_nullspace_component"] for s in summaries]))
    pairs = []
    for seed in cfg["seeds"]:
        first, second = (results[m, seed]["summary"] for m in ("plain", "restart_reuse"))
        pairs.append(dict(seed=seed, plain_seconds=first["algorithm_seconds"],
                          restart_reuse_seconds=second["algorithm_seconds"],
                          speedup=first["algorithm_seconds"]/second["algorithm_seconds"],
                          time_reduction_percent=100*(1-second["algorithm_seconds"]/first["algorithm_seconds"]),
                          both_successful=first["actual_accuracy_target_met"] and second["actual_accuracy_target_met"]))
    # Validate all imported numerical sources, including the external TT core,
    # against every completed worker before copying them into the final bundle.
    hashes = {}
    for m, seed in results:
        provenance = read(runroot/f"{m}_seed{seed}"/"provenance.json")
        for name, digest in provenance["sources"].items():
            if name in hashes and hashes[name] != digest:
                raise RuntimeError(f"Source changed between workers: {name}")
            hashes[name] = digest
    initial = read(runroot/"initial_source_hashes.json")
    for name, digest in hashes.items():
        path = Path(name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Imported numerical source changed after execution: {name}")
        if name in initial and initial[name] != digest:
            raise RuntimeError(f"Imported numerical source changed after snapshot: {name}")
        relative = path.relative_to(ROOT) if path.is_relative_to(ROOT) else Path("external")/path.name
        target = runroot/"source_snapshot"/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    write_json(runroot/"source_consistency.json", dict(status="passed", imported_source_files=len(hashes), hashes=hashes))
    scale = []
    parent = runroot.parent
    for folder in ("scale_check_j2_20261029_123040", "scale_check_rank128_j2_20261029_124218"):
        root = parent/folder
        config = read(root/"config.json")
        for m in ("plain", "restart_reuse"):
            s = read(root/f"{m}_seed0/result.json")["summary"]
            scale.append(dict(stage=folder, rank_cap=config["solver"]["max_tt_rank"],
                              restart_threshold=config["solver"]["restart_threshold"],
                              cycle_length=config["solver"]["cycle_length"], method=m,
                              status=s["status"], seconds=s["algorithm_seconds"], iterations=s["iterations"],
                              error=s["final_metrics"]["backward_error"], success=s["actual_accuracy_target_met"]))
    analysis = dict(per_method=rows, paired=pairs,
                    paired_median_time_reduction_percent=statistics.median(p["time_reduction_percent"] for p in pairs),
                    paired_median_speedup=statistics.median(p["speedup"] for p in pairs),
                    large_scale_checks=scale,
                    conclusions=["Small-scale combined method is faster in all three paired held-out seeds.",
                                 "Operator reuse drives the timing benefit; restarting alone is slower.",
                                 "Large-scale checks failed the accuracy target; no large-scale superiority claim is supported."])
    write_json(runroot/"analysis.json", analysis)
    text = ["# 重启与算子幂复用：实际对比结果", "",
            "8⁴、Jordan–Neumann、Drazin 指数 a=2；三个预先固定的新草图种子 3、4、5。",
            "四组均使用 ℓ=1、普通确定性 TT-round(每次1e-12)、相同400行/R=8草图和64秩上限，无白化、无额外选向。",
            "实际 η_D≤1e-8 在统一全局检查点验收，验收及所需解组装全部计时。", "",
            "| 方法 | 达标 | 中位算法时间/s | 各种子迭代步数 | 实际η_D范围 |",
            "|---|---:|---:|---|---| "]
    for r in rows:
        text.append(f"| {labels[r['method']]} | {r['successes']}/3 | {r['median_seconds']:.3f} | "
                    f"{','.join(map(str,r['iterations']))} | {min(r['errors']):.3e}–{max(r['errors']):.3e} |")
    text += ["", "| 配对种子 | 不重启/s | 重启＋复用/s | 节省时间 |", "|---|---:|---:|---:|"]
    for p in pairs:
        text.append(f"| {p['seed']} | {p['plain_seconds']:.3f} | {p['restart_reuse_seconds']:.3f} | {p['time_reduction_percent']:.1f}% |")
    text += ["", f"配对时间节省的中位数为 {analysis['paired_median_time_reduction_percent']:.1f}%，配对加速比中位数为 {analysis['paired_median_speedup']:.3f}。",
             "这与两组各自中位耗时之比不是同一种统计量，正文采用配对统计。",
             "重启＋复用组的相对广义零空间漂移约1e-13–2e-12，不重启组约2e-10–3e-10；这只是本组实验的诊断，不能替代误差定理。",
             "仅复用更快，仅重启更慢。因此本例支持的是组合方案的净耗时收益，主要来自精确幂复用，不支持重启本身普遍加快收敛。", "",
             "## 必须同时保留的12⁶反例", "",
             "| 秩上限 | 方法 | 状态 | 步数 | 时间/s | 实际η_D |", "|---|---|---|---:|---:|---:|"]
    for r in scale:
        text.append(f"| {r['rank_cap']} | {labels[r['method']]} | {r['status']} | {r['iterations']} | {r['seconds']:.3f} | {r['error']:.3e} |")
    text += ["", "这些运行均未达到实际精度目标，结束耗时不能作为同精度提速证据。",
             "两轮同时改变了秩上限、重启阈值和周期长度，因此不能把差异单独归因于提高秩上限。",
             "秩64重启版在新周期反复把真实残差方向从表示秩540压到64，产生明显的截断容差缺口与零空间漂移。",
             "小问题残差和实际组装解残差也出现明显分离，进一步说明重启需要控制残差压缩及解组装误差。",
             "更详细的日志分析见代码目录SCALE_CHECK_DIAGNOSIS.md。", "",
             "## 证据边界", "",
             "该精确幂缓存利用Kronecker和的特殊结构，不代表一般TT算子都能得到同样紧凑的幂。",
             "8⁴的自然最大TT秩为64，故本组不存在用户秩上限导致的强制丢秩。",
             "这些数据只能作为小规模机制验证；现有实现还不能据此宣称在12⁶上更有效或普遍更稳定。",
             "所有预试和失败均保留于同级输出目录。源码一致性检查已通过；没有装配全局稠密A。"]
    (runroot/"RESULTS.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    if notebook:
        import nbformat
        from experiments.restart_reuse_comparison_20261029.plot import build_notebook_cells
        notebook = Path(notebook).resolve()
        backup = ROOT/"tmp/restart_reuse_notebook_20261029"/datetime.now().strftime("%H%M%S")
        backup.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(notebook, backup/notebook.name)
        book = read(notebook)
        before_sources = [source(c) for c in book["cells"]]
        cells = build_notebook_cells(runroot)
        caveat = ("\n\n**结论边界：**本组8⁴配对实验的时间节省为20%–33%，主要收益来自复用；"
                  "单独重启更慢。12⁶的秩64与128测试均未达标，不能用本图声称大规模优势。"
                  "两轮负面结果和配置均保留在完整报告中。\n\n"
                  "| 12⁶秩上限 | 方法 | 实际η_D | 达标 |\n|---|---|---:|---|\n")
        for r in scale:
            caveat += f"| {r['rank_cap']} | {labels[r['method']]} | {r['error']:.2e} | 否 |\n"
        cells[0]["source"] += caveat
        cells[0]["metadata"]["analysis"] = analysis
        for c in cells:
            c["id"] = hashlib.sha256(source(c).encode("utf-8")).hexdigest()[:8]
        if any("saved-restart-reuse-summary" in c.get("metadata", {}).get("tags", []) for c in book["cells"]):
            raise RuntimeError("Experiment already present; do not silently duplicate the gallery")
        book["cells"].extend(cells)
        nbformat.validate(nbformat.from_dict(book))
        write_json(notebook, book)
        after = read(notebook)
        if [source(c) for c in after["cells"][:len(before_sources)]] != before_sources:
            raise RuntimeError("An existing notebook cell source changed")
        last_code = max(i for i,c in enumerate(after["cells"]) if c["cell_type"] == "code")
        first_image = min(i for i,c in enumerate(after["cells"]) if c.get("attachments"))
        assert last_code < first_image
        write_json(backup/"integration.json", dict(notebook=notebook, old_cells=len(before_sources),
                    added_cells=len(cells), existing_sources_unchanged=True,
                    last_code_index=last_code, first_image_index=first_image))
    print(json.dumps(analysis, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runroot")
    parser.add_argument("--notebook")
    args = parser.parse_args()
    main(args.runroot, args.notebook)
