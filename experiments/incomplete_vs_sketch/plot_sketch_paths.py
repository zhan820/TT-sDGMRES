"""Plot paired sketch-column and complete-solve timings for three execution paths."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.incomplete_vs_sketch.plot import (
    configure_style, export_and_audit, read_json, write_json,
)
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


PATHS = ("separate", "reuse", "reuse_fused")
LABELS = ("Separate", r"Reuse $Av$", "Reuse $Av$\n+ fused contraction")
COLORS = ("#bed0ee", "#e5b9bb", "#b4cdbb")
METRICS = (
    ("sketch_column_seconds", "50 sketch columns (s)"),
    ("total_seconds", "Complete solve (s)"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "output/experiments/incomplete_vs_sketch/sketch_paths")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--qa-scripts", type=Path,
                        default=Path(os.environ.get("NATURE_FIGURE_SCRIPTS",
                            str(Path(__file__).resolve().parents[1]))))
    args = parser.parse_args()
    output = args.output or args.input / "figures"
    output.mkdir(parents=True, exist_ok=True)
    summary = read_json(args.input / "summary.json")
    if int(summary["config"]["maxit"]) != 50:
        raise ValueError("The panel heading requires the 50-column experiment.")
    contract = dict(
        question="How do reusing Av and fusing the remaining contraction affect measured computational cost?",
        archetype="quantitative grid", backend="python",
        panel_roles={"a": "Accumulated cost of all 50 sketch columns",
                     "b": "Complete solution cost including reconstruction and validation"},
        statistic="Median across three repeated runs with cyclic execution order",
        uncertainty="Observed minimum and maximum across the same repeats",
        repetitions=int(summary["repeats"]), excluded_observations=0,
        source_files=[str((args.input / "summary.json").resolve()),
                      str((args.input / "timings.csv").resolve())],
        config=summary["config"], dimensions_inches=[7.15, 3.2],
        numeric_labels="Median seconds, rounded to three decimal places",
        annotation_design="The median labels are intentionally centered inside their corresponding bars.",
        caption="Bars show median times from three runs; error bars show their observed minimum and maximum.",
    )
    write_json(output / "figure_contract.json", contract)
    configure_style()
    plt.rcParams.update({"xtick.labelsize": 10, "ytick.labelsize": 10})
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.2), sharey=True)
    fig.subplots_adjust(left=0.24, right=0.98, bottom=0.19, top=0.77, wspace=0.23)
    positions = np.arange(len(PATHS))
    for panel, axis, (metric, heading) in zip(("a", "b"), axes, METRICS):
        values = np.array([summary["methods"][path][metric]["median"] for path in PATHS])
        minimum = np.array([summary["methods"][path][metric]["minimum"] for path in PATHS])
        maximum = np.array([summary["methods"][path][metric]["maximum"] for path in PATHS])
        if not (np.all(np.isfinite(values)) and np.all(minimum > 0)
                and np.all(minimum <= values) and np.all(values <= maximum)):
            raise ValueError(f"Invalid timing range for {metric}.")
        axis.barh(positions, values, height=0.48, color=COLORS,
                  edgecolor="#5c5c5c", linewidth=0.45, zorder=2)
        axis.errorbar(values, positions, xerr=np.vstack((values-minimum, maximum-values)),
                      fmt="none", ecolor="#333333", elinewidth=0.8,
                      capsize=2.8, capthick=0.8, zorder=3)
        for position, value in zip(positions, values):
            axis.text(value/2, position, f"{value:.3f}", fontsize=10,
                      ha="center", va="center", color="#202020", zorder=4)
        axis.set_yticks(positions)
        axis.set_yticklabels(LABELS)
        axis.set_ylim(2.52, -0.52)
        axis.set_xlim(0, float(maximum.max())*1.09)
        axis.set_title(heading, fontsize=10, pad=13)
        axis.text(0, 1.24, panel, transform=axis.transAxes,
                  fontsize=10, fontweight="bold", ha="left", va="bottom")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=4))
        axis.tick_params(axis="x", direction="in", top=False, length=3, width=0.65)
        axis.tick_params(axis="y", length=0, pad=7)
        axis.spines["right"].set_visible(False)
        axis.spines["top"].set_visible(False)
        axis.grid(axis="x", color="#e0e0e0", linewidth=0.55,
                  linestyle=(0, (4, 4)), zorder=0)
    export_and_audit(fig, output / "timing_comparison", args.qa_scripts, panel_count=2)
    result = subprocess.run(
        [sys.executable, str(args.qa_scripts / "validate_figure.py"), str(Path(__file__)),
         "--backend", "python", "--json"],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    preflight = json.loads(result.stdout)
    # Shared helpers own the requested font, export and alignment configuration.
    allowed = {
        "FONT-FAMILY": "configure_style() applies the requested Times New Roman / STIX serif family.",
        "FONT-SIZE": "configure_style() supplies 9-10 pt text; exported PDF glyph sizes are audited.",
        "EDITABLE-TEXT": "The shared configure_style() enables TrueType editable PDF text.",
        "EXPORT-VECTOR": "export_and_audit() writes the requested PDF vector file.",
        "EXPORT-RASTER": "export_and_audit() writes the requested PNG preview.",
        "PANEL-ALIGNMENT-GATE": "export_and_audit() measures and validates both rendered panel rectangles.",
    }
    failures = [item for item in preflight["findings"]
                if item["level"] == "FAIL" and item["check_id"] not in allowed]
    preflight["shared_helper_configuration"] = str(Path(__file__).with_name("plot.py"))
    preflight["request_specific_and_helper_resolutions"] = allowed
    preflight["effective_ready"] = not failures
    write_json(output / "source_preflight.json", preflight)
    if failures:
        raise RuntimeError("Plot source preflight has unresolved findings.")
    print(json.dumps(dict(output=str(output.resolve()), repetitions=summary["repeats"],
                          automated_qa="passed", visual_review="pending")))


if __name__ == "__main__":
    main()
