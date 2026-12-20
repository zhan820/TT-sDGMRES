# Finding the measurement behind a result

[Home](../README.md) · [Paper figures and tables](../EXPERIMENTS.md) · [Exploratory studies](../exploratory/README.md) · [Saved arrays](../exploratory/ARRAYS.md)

**Have a figure or table number?** Follow the [paper index](../EXPERIMENTS.md). The [main data folder](experiments/tt_m7_comparison_20261114/) contains both the reported runs and exploratory comparisons. A folder named `formal` records the name of an earlier run. It does not identify the paper selection.

## Which file should I open?

These examples use [Figure 5.4](../figures/neumann_sketches_12pow7.pdf) and Table 5.4. The summary and trace already combine the full-vector baseline and the three sketched methods.

| To check… | Open | Look for |
| --- | --- | --- |
| Final accuracy, time and storage | [summary.csv](experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/summary.csv) | One row per method. Compare `true_residual`, `relative_solution_error`, `solve_s` and `basis_MiB`. |
| One point on a curve | [trace.csv](experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/trace.csv) | Filter by `method` and `step`. The horizontal coordinate for the time plot is `seconds`. |
| The cost of a particular operation | [timing_breakdown.csv](experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/timing_breakdown.csv) | The three sketched methods have separate groups. `操作` is the operation and `累计耗时（s）` gives the total seconds for it. |
| Full run settings and diagnostics | [Baseline records](experiments/tt_m7_comparison_20261114/neumann_matched_12pow7/records.json) · [Sketch records](experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/records.json) | Select `dgmres` in the baseline file and `sdgmres16`, `krp16` or `two16` in the sketch file. |

For the BTTS curve, select `method=two16` in the trace. At step zero the relative residual is one. Use `residual` for the explicitly evaluated transformed residual and `sketch_residual` for the sketch estimate. The `kind` column distinguishes the initial point, a solver check and an offline reconstruction. Offline reconstructions supply extra plotted points outside the solver timer.

## Other questions

- **Which runs were compared?** Start with the [paper selection rules](../EXPERIMENTS.md#find-a-result-by-question). Some studies use repeats or medians. Check the stopping status before interpreting a terminal time.
- **How was the value computed?** The [solver guide](../solver/README.md) points to functions and settings. The [experiment guide](../experiments/README.md) lists notebooks and drivers.
- **Where are the pilot runs?** Use the [exploratory index](../exploratory/README.md) to find the study, then the [file inventory](../exploratory/inventory.csv) to identify its exact path. [Earlier results](../results/README.md) include the initial sketching and rounding tests.
