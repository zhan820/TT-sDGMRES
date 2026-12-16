# -*- coding: utf-8 -*-
"""Report the 50 paired L4 solves of Algorithm 3.2, using measured records only.

Run: python -B experiments/tt_m7_comparison_20261114/table_history_width.py
Requires the existing history_width/records.json, XeLaTeX and PyMuPDF.
The script never starts a solve. Blank CSV entries denote unavailable statistics.
"""
import csv
import io
import json
import math
from pathlib import Path
from statistics import median, quantiles
import subprocess
from tempfile import TemporaryDirectory

import fitz

from history_width import ARMS, OUT, validate_batch


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_records():
    records = json.loads((OUT / "records.json").read_bytes())
    groups = {name: [] for name in ARMS}
    require(len(records) == 50, "Expected ten complete paired batches")
    require(len({r["source_hash"] for r in records}) == 1, "Mixed notebook sources")
    require(len({json.dumps(r["env"], sort_keys=True) for r in records}) == 1,
            "All batches must use the same environment")
    hashes = set()
    for key in ["operator_hash", "rhs_hash"]:
        require(len({r["problem"][key] for r in records}) == 1, "Different problems")
    for i in range(10):
        batch = [r for r in records if r["repeat"] == i]
        validate_batch(batch)
        hashes.add(tuple(batch[0]["map_hashes"]))
        for r in batch:
            require(r["env"]["gpu"] == "NVIDIA L4" and r["case"] == "poisson" and
                    r["config"]["d"] == 7 and r["config"]["n"] == 12,
                    "Unexpected hardware or problem")
            require(r["points"][-1]["seconds"] == r["online"], "Inconsistent solver time")
            require(r["stats"]["online_seconds"] == r["online"], "Inconsistent solver time")
            require(0 < r["online"] and math.isfinite(r["rel_error"]), "Invalid result")
            for role, src in (("basis", "local_round_stats"), ("solution", "final_round_stats")):
                events = r["split_log"][role]
                stats = r["stats"][src]
                require(len(events) == 6 * (stats["calls"] - stats["zero_returns"]),
                        "Incomplete split log")
                require(stats["qr_calls"] == len(events) + sum(e[5] for e in events),
                        "QR accounting mismatch")
            groups[r["variant"]].append(r)
    require(len(hashes) == 10, "Paired batches must use distinct sketches")
    for group in groups.values():
        require(sorted(r["position"] for r in group) == sorted([1, 2, 3, 4, 5] * 2),
                "Unbalanced run order")
    return groups


def med(values):
    vals = [v for v in values if v is not None]
    return median(vals) if vals else None


def first_pass(log):
    return 100 * sum(e[5] == 0 and e[8] == 0 for e in log) / len(log) if log else None


def summary(group, history):
    name = group[0]["variant"]
    ok = [r for r in group if r["status"] == "converged"]
    ratios = [r["online"] / h["online"] for r, h in zip(group, history)
              if name != "History" and r["status"] == h["status"] == "converged"]
    times = [r["online"] for r in ok]
    q = quantiles(times, n=4, method="inclusive") if len(times) > 1 else [None]*3
    row = {
        "strategy": name, "runs": len(group), "successes": len(ok),
        "median_steps": med(r["steps"] for r in ok), "median_online_s": med(times),
        "online_q25_s": q[0], "online_q75_s": q[2],
        "median_true_residual": med(r["dense_check"] for r in ok),
        "median_rel_error": med(r["rel_error"] for r in ok),
        "median_peak_basis_MiB": med(r["peak_basis_bytes"] / 2**20 for r in ok),
        "median_peak_alloc_MiB": med(r["peak_allocated_bytes"] / 2**20 for r in ok),
        "median_peak_rank": med(r["peak_rank"] for r in ok),
        "median_expansions": med(sum(e[6] for log in r["split_log"].values() for e in log)
                                  for r in ok),
        "runs_with_forced_splits": sum(any(e[8] for log in r["split_log"].values() for e in log)
                                       for r in group),
    }
    for role, src in (("basis", "local_round_stats"), ("solution", "final_round_stats")):
        logs = [r["split_log"][role] for r in ok]
        row["median_" + role + "_expansions"] = med(sum(e[6] for e in log) for log in logs)
        row["median_" + role + "_first_pass_pct"] = med(first_pass(log) for log in logs)
        row["median_" + role + "_qr_calls"] = med(r["stats"][src]["qr_calls"] for r in ok)
        row["median_" + role + "_sampled_cols"] = med(sum(e[3] for e in log) for log in logs)
        row[role + "_forced_splits_all_runs"] = sum(r["stats"][src]["forced_splits"] for r in group)

    early = [(item["seconds"], [e for e in r["split_log"]["basis"] if e[0] < 60])
             for r in group for item in r["trace"] if item["step"] == 60]
    require(len(early) == sum(r["steps"] >= 60 for r in group), "Missing checkpoint at step 60")
    require(all(len(log) == 59*6 for _, log in early), "Missing basis calls through step 60")
    row.update(
        reached60=len(early), median_time60_s=med(t for t, _ in early),
        median_basis_exp_to60=med(sum(e[6] for e in log) for _, log in early),
        median_basis_cols_to60=med(sum(e[3] for e in log) for _, log in early),
        paired_successes=len(ratios) if name != "History" else None,
        history_faster_pairs=sum(t > 1 for t in ratios) if name != "History" else None,
        median_fixed_over_history=med(ratios),
    )
    return row


def joint_checkpoint(rows, groups):
    """Last multiple of ten available in every run, selected by coverage only."""
    common = set.intersection(*[{item["step"] for item in r["trace"] if item["step"] % 10 == 0}
                                for group in groups.values() for r in group])
    require(max(common, default=0) == 50, "Revisit the common checkpoint for a new data set")
    times = {}
    for r in rows:
        arm = r["strategy"]
        times[arm] = [next(p["seconds"] for p in x["trace"] if p["step"] == 50) for x in groups[arm]]
        logs = [[e for e in x["split_log"]["basis"] if e[0] < 50] for x in groups[arm]]
        require(all(len(log) == 49*6 for log in logs), "Incomplete basis through step 50")
        r.update(reached50=len(logs), median_time50_s=med(times[arm]),
                 median_basis_exp_to50=med(sum(e[6] for e in log) for log in logs),
                 median_basis_cols_to50=med(sum(e[3] for e in log) for log in logs))
    for r in rows:
        r["fastest_to50"] = sum(t == min(x[i] for x in times.values())
                                for i, t in enumerate(times[r["strategy"]]))
    require(sum(r["fastest_to50"] for r in rows) == 10, "Tie in first place at step 50")


def check_export(rows):
    """Compare independently reduced medians with the experiment's own export."""
    source = OUT / "summary.csv"
    if not source.exists():
        return
    with source.open(encoding="utf-8-sig", newline="") as fh:
        exported = {x["strategy"]: x for x in csv.DictReader(fh)}
    require(set(exported) == set(ARMS), "Unexpected summary groups")
    for row in rows:
        other = exported[row["strategy"]]
        for k in row.keys() & other.keys():
            if k == "strategy" or (row["strategy"] == "History" and k in
                                   ("paired_successes", "median_fixed_over_history")):
                continue
            if row[k] is None:
                require(other[k] == "", "Missing-value mismatch for " + k)
            else:
                require(math.isclose(float(other[k]), row[k], rel_tol=1e-12),
                        "Mismatch in " + row["strategy"] + " for " + k)


def num(x, digits=None):
    if x is None:
        return r"\textemdash"
    if digits is None:
        digits = 0 if float(x).is_integer() else 1
    return f"{x:.{digits}f}"


def sci(x):
    if x is None:
        return num(None)
    if x == 0:
        return "$0$"
    coeff, power = f"{x:.2e}".split("e")
    return rf"\({coeff}\times10^{{{int(power)}}}\)"


def label(row):
    name = row["strategy"]
    return "历史预测" if name == "History" else "固定 " + name[1:]


def solve(row):
    times = num(row["median_online_s"], 3)
    if row["online_q25_s"] is not None:
        times += r"\enspace[" + num(row["online_q25_s"], 3) + r",\," + num(row["online_q75_s"], 3) + "]"
    return [label(row), f"{row['successes']}/{row['runs']}", num(row["median_steps"]),
            times, sci(row["median_true_residual"]), sci(row["median_rel_error"]),
            num(row["median_peak_basis_MiB"], 1), num(row["median_peak_alloc_MiB"], 1)]


def workload(row):
    cells = [label(row)]
    for role in ("basis", "solution"):
        prefix = "median_" + role + "_"
        cells.extend([num(row[prefix + "expansions"]), num(row[prefix + "first_pass_pct"], 2),
                      num(row[prefix + "qr_calls"]), num(row[prefix + "sampled_cols"])])
    return cells


def pair(row):
    wins = (f"{row['history_faster_pairs']}/{row['paired_successes']}"
            if row["paired_successes"] else num(None))
    return [label(row), f"{row['reached60']}/{row['runs']}", num(row["median_time60_s"], 3),
            num(row["median_basis_exp_to60"]), num(row["median_basis_cols_to60"]),
            num(row["median_fixed_over_history"], 3), wins]


def body(rows, cells):
    return "\n".join(" & ".join(cells(r)) + r" \\" for r in rows)


def joint_table(rows):
    fields = (("构基扩列次数", "median_basis_exp_to50", None),
              ("构基实际采样列数", "median_basis_cols_to50", None),
              ("累计净时间（s）", "median_time50_s", 4),
              ("同轮耗时最短的次数", "fastest_to50", None))
    return "\n".join(name + " & " + " & ".join(num(row[key], digits) for row in rows) + r" \\"
                     for name, key, digits in fields)


TEX = r"""\documentclass[UTF8,zihao=5,fontset=windows,a4paper]{ctexart}
\usepackage[margin=24mm,top=15mm,bottom=15mm]{geometry}
\usepackage{amsmath,booktabs,array}
\pagestyle{empty}
\begin{document}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0pt}
\begin{center}
{\large\bfseries 历史秩预测对 TT-sDGMRES 求解效率的影响\par}
\vspace{4pt}
$12^7$ Neumann--Poisson 算例\quad NVIDIA L4\quad 双精度\quad 10 轮配对试验
\end{center}
\vspace{2pt}
% Table body. When inserting this block into a paper, keep the group local.
\begingroup
\small
\setlength{\tabcolsep}{2.5pt}
\renewcommand{\arraystretch}{1.14}
\textbf{（a）收敛精度、求解时间与峰值存储}\par\smallskip
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}
\toprule
 & & & 净求解时间（s） & & & \multicolumn{2}{c}{峰值存储（MiB）} \\
\cmidrule(lr){7-8}
初始列数 & 达标 & 修正步数 & 中位数 $[Q_1,Q_3]$ & 真实残差 & 相对解误差 & 基向量 & 显存 \\
\midrule
@@SOLVE@@
\bottomrule
\end{tabular*}
\par\smallskip
{\footnotesize
真实残差 $\|A(b-Ax_k)\|_2/\|Ab\|_2$ 和相对解误差 $\|x_k-A^{\mathrm D}b\|_2/\|A^{\mathrm D}b\|_2$ 均由全向量复核。
草图残差与真实残差均不超过 $10^{-8}$ 时判为达标。@@OUTCOME@@除达标次数及四分位数外，（a）和（b）均取达标轮次的中位数。\par
净时间含草图构造、构基、最小二乘求解、在线重构和残差检验，不计预热、逐步补算及终值复核。显存取 PyTorch 峰值分配量。\par}
\vspace{10pt}
\textbf{（b）构造基向量与重构近似解时的 TT 截断开销}\par\smallskip
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}
\toprule
 & \multicolumn{4}{c}{构造基向量} & \multicolumn{4}{c}{重构近似解} \\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
初始列数 & 扩列 & 首次通过（\%） & QR & 采样列数 & 扩列 & 首次通过（\%） & QR & 采样列数 \\
\midrule
@@WORK@@
\bottomrule
\end{tabular*}
\par\smallskip
{\footnotesize
扩列和 QR 分别为追加采样列和 QR 分解的次数。首次通过率是首次检验即达标的分割占比。
采样列数为各分割最终用于生成采样基的列数之和，不含选秩与检验样本。每次最多追加 32 列。
@@FORCED@@\par}
\vspace{10pt}
\textbf{（c）第 60 步的累计开销与收敛时的配对时间比}\par\smallskip
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
 & \multicolumn{4}{c}{到第 60 步为止} & \multicolumn{2}{c}{同轮配对至收敛} \\
\cmidrule(lr){2-5}\cmidrule(l){6-7}
初始列数 & 到达轮数 & 净时间（s） & 构基扩列 & 构基采样列数 & 时间比 & 预测较快轮数 \\
\midrule
@@PAIR@@
\bottomrule
\end{tabular*}
\par\smallskip
{\footnotesize
第 60 步的净时间和构基开销取到达该步的各轮中位数。此时已生成 $q_2,\ldots,q_{60}$，共做 59 次构基截断。
@@EARLY@@\par
仅在同轮两组均达标时配对。时间比取各对 $T_{\mathrm{fixed}}/T_{\mathrm{history}}$ 的中位数，大于 1 表示历史预测更快。
末列的分母为有效配对数。\par}
\vspace{10pt}
\textbf{（d）第 50 步的累计开销（全部 50 次求解，补充比较）}\par\smallskip
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}
\toprule
指标 & 固定 32 & 固定 64 & 固定 96 & 固定 128 & 历史预测 \\
\midrule
@@JOINT@@
\bottomrule
\end{tabular*}
\par\smallskip
{\footnotesize
第 50 步是所有求解均到达的最后一个整十步检查点。前三行取各策略 10 轮的中位数，构基统计包括生成 $q_2,\ldots,q_{50}$ 的 49 次截断。末行按同轮五组在第 50 步的累计净时间比较。\par}
\endgroup
% End table body.
\end{document}
"""


def typeset(rows, groups):
    all_runs = [r for group in groups.values() for r in group]
    stopped = sum(r["status"] == "iteration_limit" for r in all_runs)
    outcome = f"有 {stopped} 次求解在第 300 步仍未达标。" if stopped else ""
    early = {}
    for r in sorted(all_runs, key=lambda r:r["repeat"]):
        if r["steps"] < 60 and r["status"] == "converged":
            arm = "历史预测" if r["variant"] == "History" else "固定 " + r["variant"][1:] + " 列"
            early.setdefault(r["steps"], []).append(f"第 {r['repeat']+1} 轮的{arm}组")
    early_note = "".join("、".join(names) + ("均" if len(names) > 1 else "") +
                         f"在第 {k} 步达标，不计入第 60 步统计。" for k, names in early.items())
    n_forced = sum(r["runs_with_forced_splits"] for r in rows)
    forced_note = (f"50 次求解中有 {n_forced} 次在达到秩上限后仍未通过检验，按上限保留了对应的秩。"
                   if n_forced else "50 次求解均未发生检验失败后按秩上限强制保留的情形。")
    return (TEX.replace("@@SOLVE@@", body(rows, solve))
               .replace("@@OUTCOME@@", outcome)
               .replace("@@EARLY@@", early_note)
               .replace("@@WORK@@", body(rows, workload))
               .replace("@@PAIR@@", body(rows, pair))
               .replace("@@JOINT@@", joint_table(rows))
               .replace("@@FORCED@@", forced_note))


def render(source):
    # Compile and verify in isolation. Do not leave partial tables after a TeX error.
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "table.tex").write_text(source, encoding="utf-8")
        proc = subprocess.run(
            ["xelatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
             "-file-line-error", "table.tex"], cwd=root, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT)
        log = proc.stdout.decode("utf-8", errors="replace")
        if proc.returncode:
            raise RuntimeError(log[-1800:])
        errors = [s for s in log.splitlines() if "Overfull" in s or "Missing character" in s]
        require(not errors, "\n".join(errors))
        pdf = (root / "table.pdf").read_bytes()
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        require(len(doc) == 1, "Tables must fit on one page")
        page = doc[0]
        require(page.get_text().count("固定") >= 12, "Missing rows in the PDF")
        png = page.get_pixmap(matrix=fitz.Matrix(3, 3), alpha=False).tobytes("png")
    return pdf, png


def main():
    groups = read_records()
    rows = [summary(groups[v], groups["History"]) for v in ARMS]
    joint_checkpoint(rows, groups)
    check_export(rows)
    source = typeset(rows, groups)
    csvtext = io.StringIO(newline="")
    writer = csv.DictWriter(csvtext, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    pdf, png = render(source)
    for ext, data in [("tex", source.encode("utf-8")), ("csv", csvtext.getvalue().encode("utf-8-sig")),
                      ("pdf", pdf), ("png", png)]:
        path = OUT / ("history_table." + ext)
        path.write_bytes(data)
    print("Validated 10 paired L4 batches. Tables in", OUT)
    for row in rows:
        print(*solve(row), "|", *workload(row)[1:], "|", *pair(row)[1:])


if __name__ == "__main__":
    main()
