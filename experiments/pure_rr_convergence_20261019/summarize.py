"""Report every pure-RR attempt, keeping stopping and solution accuracy distinct."""
import csv
import hashlib
import html
import json
import math
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"output/experiments/pure_rr_convergence_20261019"


def read(name):
    return [json.loads(line) for line in (OUT/name).read_text(encoding="utf-8").splitlines()]


def median(items):
    return statistics.median(items) if items else None


def fmt(v):
    return "—" if v is None else f"{v:.2e}"


def span(items):
    return "—" if not items else fmt(min(items))+" ～ "+fmt(max(items))


def tab(headers,rows):
    return "<table><tr>"+"".join(f"<th>{html.escape(str(h))}</th>" for h in headers)+"</tr>"+"".join(
        "<tr>"+"".join(f"<td>{html.escape(str(v))}</td>" for v in row)+"</tr>" for row in rows)+"</table>"


def main():
    p=json.loads((OUT/"protocol.json").read_text(encoding="utf-8"))
    broad,abl=read("broad.jsonl"),read("ablation.jsonl")
    expected_b={f"{c['name']}_{r}_{s}_{t}_pure_rr" for c in p["cases"] for s,t in p["seed_pairs"] for r in p["regimes"]}
    expected_a={f"J2_10x4_strict_{s}_{t}_{style}" for s,t in p["seed_pairs"] for style in p["ablation"]["basis_styles"]}
    assert len(broad)==len(expected_b)==42 and {r["key"] for r in broad}==expected_b
    assert len(abl)==len(expected_a)==6 and {r["key"] for r in abl}==expected_a
    for path,digest in p["source_hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    for r in broad+abl:
        if r["status"]=="recorded":
            assert r["invariants_passed"]
            assert r["summary"]["physical_residual_checks_in_solver"]==0
    flat=[]
    for stage,data in (("broad",broad),("ablation",abl)):
        for r in data:
            s=r.get("summary",{})
            for rec in r.get("reconstructions",[{}]):
                d=rec.get("diagnostics",{})
                flat.append(dict(stage=stage,key=r["key"],case=r["case"]["name"],regime=r["regime"],
                                 sketch_seed=r["sketch_seed"],round_seed=r["round_seed"],basis_style=r["settings"]["basis_style"],
                                 final_mode=rec.get("final_mode"),N=r.get("problem_metadata",{}).get("N"),
                                 index=r.get("problem_metadata",{}).get("index"),runner_status=r["status"],
                                 iteration_status=s.get("iteration_status"),iterations=s.get("iterations"),
                                 sketch_residual=s.get("sketched_relative_residual"),
                                 reconstruction_status=rec.get("reconstruction_status"),
                                 true_transformed_residual=d.get("transformed_rel_residual"),
                                 forward_error=d.get("drazin_forward_error"),nullleak=d.get("nullleak"),
                                 total_seconds=rec.get("total_seconds"),peak_basis_rank=s.get("peak_basis_rank"),
                                 coefficient_norm=r.get("history",[{}])[-1].get("coefficient_norm") if r.get("history") else None,
                                 iteration_error=s.get("iteration_error"),reconstruction_error=rec.get("reconstruction_error"),
                                 runner_error=r.get("error")))
    groups=[]
    for case in p["cases"]:
        for regime in p["regimes"]:
            rows=[r for r in flat if r["stage"]=="broad" and r["case"]==case["name"] and r["regime"]==regime]
            assert len(rows)==3
            sketch=[r for r in rows if r["iteration_status"]=="sketch_tolerance_met"]
            reconstructed=[r for r in rows if r["reconstruction_status"]=="ok"]
            both=[r for r in sketch if r["reconstruction_status"]=="ok"]
            residuals=[r["true_transformed_residual"] for r in reconstructed if r["true_transformed_residual"] is not None]
            errors=[r["forward_error"] for r in reconstructed if r["forward_error"] is not None]
            leaks=[r["nullleak"] for r in reconstructed if r["nullleak"] is not None]
            groups.append(dict(case=case["name"],regime=regime,N=next((r["N"] for r in rows if r["N"]),None),
                               index=next((r["index"] for r in rows if r["index"]),None),attempted=3,
                               sketch_met=len(sketch),reconstructed=len(reconstructed),sketch_and_reconstructed=len(both),
                               median_iterations=median([r["iterations"] for r in sketch]),
                               all_attempt_iterations=[r["iterations"] for r in rows],
                               true_residual_range=[min(residuals),max(residuals)] if residuals else None,
                               forward_error_range=[min(errors),max(errors)] if errors else None,
                               max_nullleak=max(leaks) if leaks else None,
                               diagnostic_true_residual_within10tol=sum(x<=10*p["regimes"][regime]["tol"] for x in residuals),
                               diagnostic_forward_within1e3=sum(x<=1e-3 for x in errors),
                               median_total_seconds_of_sketch_and_reconstructed=median([r["total_seconds"] for r in both]),
                               statuses=[dict(seed=r["sketch_seed"],iteration=r["iteration_status"],reconstruction=r["reconstruction_status"]) for r in rows]))
    comparison=[]
    for r in abl:
        s=r.get("summary",{})
        item=dict(seed=r["sketch_seed"],basis_style=r["settings"]["basis_style"],
                  iteration_status=s.get("iteration_status"),iterations=s.get("iterations"),
                  sketch_residual=s.get("sketched_relative_residual"),reconstructions=[])
        for rec in r.get("reconstructions",[]):
            item["reconstructions"].append(dict(mode=rec["final_mode"],status=rec["reconstruction_status"],
                                                 error=rec["reconstruction_error"],diagnostics=rec.get("diagnostics"),
                                                 reconstruction_seconds=rec["reconstruction_seconds"]))
        comparison.append(item)
    summary=dict(groups=groups,ablation=comparison,
                 counts=dict(broad_runs=len(broad),ablation_basis_runs=len(abl),
                             ablation_final_attempts=sum(len(r.get("reconstructions",[])) for r in abl),
                             broad_sketch_met=sum(g["sketch_met"] for g in groups),
                             broad_reconstructed=sum(g["reconstructed"] for g in groups),
                             broad_both=sum(g["sketch_and_reconstructed"] for g in groups)),
                 verification=dict(source_hashes_match=True,all_expected_records_present=True,
                                   no_in_solver_physical_checks=True,no_deterministic_rounding_fallback=True),
                 interpretation="Sketch stop, successful reconstruction, true transformed residual and Drazin forward error are distinct outcomes")
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    with (OUT/"all_runs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    doc="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>纯RR跨算例收敛试验</title>
    <style>body{font-family:system-ui,'Microsoft YaHei',sans-serif;color:#173047;background:#f2f5f8;line-height:1.7;margin:0}
    main{max-width:1250px;margin:30px auto;background:white;padding:32px;border-radius:12px}h1{font-size:27px}h2{font-size:20px;margin-top:28px}
    table{border-collapse:collapse;width:100%;font-size:13px;margin:16px 0}th,td{padding:8px;border-bottom:1px solid #dae2eb;text-align:left}th{background:#edf2f7}
    .note{background:#fff4de;padding:14px;border-left:4px solid #b58c32}a{color:#225d97}</style><main>
    <h1>纯RR：跨算例收敛与重构方式试验</h1><p>2026-10-19。覆盖Neumann及指数2、3的Jordan–Neumann系统。所有实际求解均使用TT核，不展开完整张量或系统矩阵。</p>
    <p>本轮纯RR：真实TT内积、ℓ=1，直接压缩Av−hv；最终全部基的加权和只调用一次KR随机自适应sum_round。无需STTA，未加入确定性截断回退。</p>
    <p class="note">这是将旧RR的局部与整体求和压缩策略放进当前TT-DGMRES框架的试验。旧版的每步零均值投影、初始确定性压缩和物理残差验收未搬入本轮；外层继续使用当前OTTS和融合算子链收缩。旧版的“成功”与本轮草图停止的含义需区分。</p>
    <h2>跨算例结果：每项3个种子</h2><p>标准档：草图阈值10⁻⁶、截断10⁻⁸；严格档：草图阈值10⁻⁹、截断10⁻¹¹。最多240步，草图480行。实际残差与解误差仅在运行结束后测量，不参与停止、重试或调参。</p>"""
    rows=[]
    for g in groups:
        rows.append([g["case"],g["N"],g["index"],g["regime"],f"{g['sketch_met']}/3",f"{g['reconstructed']}/3",
                     g["median_iterations"] if g["median_iterations"] is not None else "—",
                     "—" if g["true_residual_range"] is None else span(g["true_residual_range"]),
                     "—" if g["forward_error_range"] is None else span(g["forward_error_range"]),fmt(g["max_nullleak"])])
    doc+=tab(["算例","实际N","指数a","精度档","达到草图阈值","重构成功","达阈值步数中位","实际变换残差范围","Drazin解误差范围","最大零空间泄漏"],rows)
    doc+="<p>误差范围覆盖该组所有重构成功的尝试，包括未达到草图停止阈值的运行；详见逐次数据，不能将整组误差范围误读为均收敛。</p><h2>Jordan2同基重构对照</h2><p>复用此前Jordan2的384行草图、严格精度、160步上限。每个局部基路径只生成一次基和系数，随后用重置到相同初始状态的独立随机数分别做整体/逐项重构。因此最终重构方式不会改变该次迭代历史。</p>"
    rows=[]
    for r in comparison:
        for rec in r["reconstructions"]:
            d=rec.get("diagnostics") or {}
            rows.append([r["seed"],r["basis_style"],r["iteration_status"],r["iterations"],fmt(r["sketch_residual"]),
                         rec["mode"],rec["status"],fmt(d.get("transformed_rel_residual")),fmt(d.get("drazin_forward_error"))])
    doc+=tab(["种子","局部路径","迭代状态","步数","草图残差","最终重构","重构状态","实际变换残差","解误差"],rows)
    doc+="<h2>设置、解释与限制</h2><ul><li>所有实验串行，CPU float64，PyTorch及BLAS单线程；配对初始种子(107,20261018)、(131,20261019)、(163,20261020)。</li><li>KR截断初始块8、增量8、独立验证样本16、安全系数0.5。自然秩上限处的验证失败原样保留。</li><li>纯RR以投影后的新分量作为压缩对象，最终整体求和减少反复截断；这两点可能改善误差累积，但不保证基条件良好或所有问题收敛。</li><li>变换残差不能直接认证Drazin解误差，也不能检测所有广义零空间分量；因此同时报告已知解误差和零空间泄漏。</li><li>重构成功只表示随机截断没有报错；达到草图阈值只表示小最小二乘满足停止要求。二者与实际解误差分别报告。</li><li>本轮没有优化参数、扩大秩上限、放宽失败运行的精度或进行未披露的重试。</li></ul>"
    errors=[r for r in flat if r["runner_error"] or r["iteration_error"] or r["reconstruction_error"]]
    doc+="<h2>全部异常记录</h2>"+tab(["阶段/算例","种子","局部/重构","异常"],
              [[r["stage"]+"/"+r["case"],r["sketch_seed"],str(r["basis_style"])+"/"+str(r["final_mode"]),
                r["runner_error"] or r["iteration_error"] or r["reconstruction_error"]] for r in errors])
    doc+="<p><a href='all_runs.csv'>全部逐次数据</a> · <a href='summary.json'>汇总及对照明细</a> · <a href='protocol.json'>预先固定的实验设置</a> · <a href='broad.jsonl'>跨算例原始记录</a> · <a href='ablation.jsonl'>同基对照原始记录</a></p></main></html>"
    (OUT/"纯RR跨算例试验报告.html").write_text(doc,encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
