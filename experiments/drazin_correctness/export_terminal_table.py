"""Export terminal accuracy and cumulative Arnoldi steps from saved results.

No solver is called. The complete CSV retains all 80 observations at N=1024;
the manuscript table selects right-hand-side amplitude 1 and retains all three
TT-sDGMRES seeds. Numerical source files are never changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
METHODS = ("dgmres", "tt_dgmres", "tt_sdgmres")
LABELS = {"dgmres": "DGMRES", "tt_dgmres": "TT-DGMRES", "tt_sdgmres": "TT-sDGMRES"}
FIELDS = ("run_key", "N", "index_a", "zero_amplitude", "method", "seed",
          "true_relative_residual", "relative_solution_error", "total_arnoldi_steps",
          "restart_cycles", "residual_success", "solution_success")
MAPPING = {"index_a": "index", "total_arnoldi_steps": "iterations", "restart_cycles": "cycles"}


def selected_row(row):
    return {field: row[MAPPING.get(field, field)] for field in FIELDS}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def scientific_tex(text):
    mantissa, exponent = f"{float(text):.3e}".split("e")
    return rf"${mantissa}\times 10^{{{int(exponent)}}}$"


def scientific_pdf(text):
    mantissa, exponent = f"{float(text):.3e}".split("e")
    return f"{mantissa} \u00d7 10<super>{int(exponent)}</super>"


def tex_table(rows):
    lines = [
        r"% Requires \usepackage{booktabs}. Values have four significant digits.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Terminal accuracy and cumulative Arnoldi steps for $N=1024$ and generalized-nullspace amplitude $1$.}",
        r"\label{tab:drazin-correctness-n1024}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{clcrrrr}",
        r"\toprule",
        r"$a$ & Method & Seed & Rel. residual & Rel. error & Arnoldi steps & Cycles \\",
        r"\midrule",
    ]
    previous = None
    for row in rows:
        a = row["index_a"]
        if previous is not None and a != previous:
            lines.append(r"\addlinespace[4pt]")
        seed = row["seed"] if row["method"] == "tt_sdgmres" else "--"
        cells = [a if a != previous else "", LABELS[row["method"]], seed,
                 scientific_tex(row["true_relative_residual"]),
                 scientific_tex(row["relative_solution_error"]),
                 row["total_arnoldi_steps"], row["restart_cycles"]]
        lines.append(" & ".join(cells) + r" \\")
        previous = a
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{0.98\linewidth}",
        r"\footnotesize",
        r"The relative transformed residual is $\|A^a(b-Ax)\|_2/\|A^ab\|_2$, and the relative solution error is $\|x-x_{\mathrm D}\|_2/\|x_{\mathrm D}\|_2$.",
        r"The amplitude refers to the generalized-nullspace component of $b$.",
        r"Arnoldi steps are accumulated over all restart cycles. The seed refers to the TT-sDGMRES sketch; a dash denotes a deterministic solver.",
        r"The stopping tolerance is $10^{-8}$; the separate solution-accuracy threshold is $10^{-6}$. All seed results are listed separately.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def pdf_table(path, rows):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer

    doc = SimpleDocTemplate(str(path), pagesize=letter, rightMargin=42, leftMargin=42,
                            topMargin=36, bottomMargin=36,
                            title="Terminal accuracy and Arnoldi iterations, N=1024",
                            author="", pageCompression=0)
    normal = ParagraphStyle("normal", fontName="Times-Roman", fontSize=10, leading=13)
    center = ParagraphStyle("center", parent=normal, alignment=TA_CENTER)
    right = ParagraphStyle("right", parent=normal, alignment=TA_RIGHT)
    heading = ParagraphStyle("heading", parent=center, fontName="Times-Bold", fontSize=12, leading=15)
    note = ParagraphStyle("note", parent=normal, fontSize=9.5, leading=12)

    story = [Paragraph("Terminal accuracy and Arnoldi iterations", heading), Spacer(1, 7),
             Paragraph("N = 1024; generalized-nullspace amplitude = 1; Tesla T4; float64.", center),
             Spacer(1, 15)]
    table_rows = [[Paragraph(x, center) for x in
                   ["<i>a</i>", "Method", "Seed", "Rel. residual", "Rel. error", "Arnoldi steps", "Cycles"]]]
    previous = None
    group_starts = []
    for row in rows:
        a = row["index_a"]
        if previous is not None and a != previous:
            group_starts.append(len(table_rows))
        seed = row["seed"] if row["method"] == "tt_sdgmres" else "-"
        table_rows.append([
            Paragraph(a if a != previous else "", center),
            Paragraph(LABELS[row["method"]], normal),
            Paragraph(seed, center),
            Paragraph(scientific_pdf(row["true_relative_residual"]), right),
            Paragraph(scientific_pdf(row["relative_solution_error"]), right),
            Paragraph(row["total_arnoldi_steps"], center),
            Paragraph(row["restart_cycles"], center),
        ])
        previous = a
    table = Table(table_rows, colWidths=[22, 104, 35, 105, 105, 60, 42], repeatRows=1)
    styles = [("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
              ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
              ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
              ("LEFTPADDING", (0, 0), (-1, -1), 3),
              ("RIGHTPADDING", (0, 0), (-1, -1), 3),
              ("TOPPADDING", (0, 0), (-1, 0), 5),
              ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
              ("TOPPADDING", (0, 1), (-1, -1), 4),
              ("BOTTOMPADDING", (0, 1), (-1, -1), 4)]
    styles += [("TOPPADDING", (0, n), (-1, n), 9) for n in group_starts]
    table.setStyle(TableStyle(styles))
    story += [table, Spacer(1, 12)]
    notes = [
        "Rel. residual = ||A<super>a</super>(b - Ax)||<sub>2</sub> / ||A<super>a</super>b||<sub>2</sub>; "
        "rel. error = ||x - x<sub>D</sub>||<sub>2</sub> / ||x<sub>D</sub>||<sub>2</sub>.",
        "The amplitude refers to the generalized-nullspace component of b.",
        "Arnoldi steps are accumulated over all restart cycles.",
        "The seed refers to the TT-sDGMRES sketch; a dash denotes a deterministic solver.",
        "Stopping tolerance: 10<super>-8</super>. Separate solution-accuracy threshold: "
        "10<super>-6</super>.",
        "All three sketch seeds are retained. Values are printed with four significant digits.",
        "The complete CSV retains all 80 observations with generalized-nullspace amplitudes 0, 0.1, 1 and 10.",
    ]
    for text in notes:
        story += [Paragraph(text, note), Spacer(1, 5)]
    doc.build(story)


def export(output):
    source = output / "results.csv"
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    with source.open(encoding="utf-8-sig", newline="") as handle:
        original = list(csv.DictReader(handle))
    assert len(original) == 80, "Expected the 80-run N=1024 batch."
    assert all(row["N"] == "1024" and row["status"] == "completed" for row in original)
    expected = {(a, amp, method, seed) for a in range(1, 5)
                for amp in (0.0, 0.1, 1.0, 10.0) for method in METHODS
                for seed in ((0, 1, 2) if method == "tt_sdgmres" else (0,))}
    observed = {(int(row["index"]), float(row["zero_amplitude"]), row["method"], int(row["seed"]))
                for row in original}
    assert observed == expected and len(observed) == len(original)
    for row in original:
        assert all(math.isfinite(float(row[key])) and float(row[key]) > 0
                   for key in ("true_relative_residual", "relative_solution_error"))
    original.sort(key=lambda row: (float(row["zero_amplitude"]), int(row["index"]),
                                  METHODS.index(row["method"]), int(row["seed"])))
    all_rows = [selected_row(row) for row in original]
    main_rows = [row for row in all_rows if float(row["zero_amplitude"]) == 1.0]
    assert len(main_rows) == 20
    write_csv(output / "terminal_results.csv", all_rows)
    write_csv(output / "terminal_results_main.csv", main_rows)
    (output / "terminal_results.tex").write_text(tex_table(main_rows), encoding="utf-8")
    pdf_table(output / "terminal_results.pdf", main_rows)
    # Verify exact field preservation after the CSV round trip.
    for name, expected_rows in (("terminal_results.csv", all_rows), ("terminal_results_main.csv", main_rows)):
        with (output / name).open(encoding="utf-8", newline="") as handle:
            assert list(csv.DictReader(handle)) == expected_rows
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    metadata = {"source": "results.csv", "source_sha256": before, "source_rows": 80,
                "complete_csv_rows": 80, "main_table_rows": 20,
                "main_selection": {"N": 1024, "zero_amplitude": 1.0, "indices": [1, 2, 3, 4]},
                "sketch_seeds": [0, 1, 2], "aggregation": "none",
                "iteration_definition": "Cumulative Arnoldi steps over all restart cycles",
                "numeric_csv_precision": "Original strings retained without rounding",
                "display_precision": "Four significant digits",
                "source_unchanged": True, "csv_round_trip_verified": True}
    (output / "terminal_results.metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results_t4_n1024")
    export(parser.parse_args().output)
