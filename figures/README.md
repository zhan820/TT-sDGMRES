# Figure gallery

[Home](../README.md) · [All figures and tables](../EXPERIMENTS.md) · [How to redraw a figure](../README.md#reproduce-the-figures)

Select a preview for the full PDF. The links beneath each plot open its measurements and the corresponding study in the [paper index](../EXPERIMENTS.md). To redraw a figure, substitute its number in `python reproduce.py --only 5.4`.

[Sketch diagrams](#sketch-diagrams) · [Construction and performance](#construction-and-performance) · [Error and high dimensions](#error-and-high-dimensions) · [AMEn and overflow networks](#amen-and-overflow-networks)

## Sketch diagrams

| 3.1 · Rowwise Khatri–Rao sketch | 3.2 · Block tensor-train sketch (BTTS) |
| :---: | :---: |
| [![Figure 3.1 Rowwise Khatri–Rao sketch](previews/row_kr_zh.png)](row_kr_zh.pdf) | [![Figure 3.2 Block tensor-train sketch (BTTS)](previews/ttstack_network_compact_zh.png)](ttstack_network_compact_zh.pdf) |
| [PDF](row_kr_zh.pdf) · [Drawing code](../plotting/draw_paper_figures.py) · [Study](../EXPERIMENTS.md#section-3-arnoldi-cost-and-sketch-diagrams) | [PDF](ttstack_network_compact_zh.pdf) · [Drawing code](../plotting/draw_paper_figures.py) · [Study](../EXPERIMENTS.md#section-3-arnoldi-cost-and-sketch-diagrams) |

## Construction and performance

| 5.1 · Direct and recursive construction | 5.2 · Distortion on a fixed subspace |
| :---: | :---: |
| [![Figure 5.1 Direct and recursive construction](previews/convection_columns.png)](convection_columns.pdf) | [![Figure 5.2 Distortion on a fixed subspace](previews/ttstack_distortion.png)](ttstack_distortion.pdf) |
| [PDF](convection_columns.pdf) · [Data](../output/experiments/tt_m7_comparison_20261114/paper_checks/local_cpu/checkpoints.csv) · [Study](../EXPERIMENTS.md#section-52-construction-and-sketch-quality) | [PDF](ttstack_distortion.pdf) · [Data](../output/experiments/tt_m7_comparison_20261114/ttstack_study/distortion_runs.csv) · [Study](../EXPERIMENTS.md#section-52-construction-and-sketch-quality) |

| 5.3 · Block rank and solve time | 5.4 · Four solvers on Neumann–Poisson |
| :---: | :---: |
| [![Figure 5.3 Block rank and solve time](previews/ttstack_rank_sweep.png)](ttstack_rank_sweep.pdf) | [![Figure 5.4 Four solvers on Neumann–Poisson](previews/neumann_sketches_12pow7.png)](neumann_sketches_12pow7.pdf) |
| [PDF](ttstack_rank_sweep.pdf) · [Data](../output/experiments/tt_m7_comparison_20261114/ttstack_study/rank_runs.csv) · [Study](../EXPERIMENTS.md#section-52-construction-and-sketch-quality) | [PDF](neumann_sketches_12pow7.pdf) · [Data](../output/experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/trace.csv) · [Study](../EXPERIMENTS.md#section-53-computational-cost-and-storage) |

| 5.5 · Storage by tensor order | 5.6 · History-based sample size |
| :---: | :---: |
| [![Figure 5.5 Storage by tensor order](previews/neumann_storage.png)](neumann_storage.pdf) | [![Figure 5.6 History-based sample size](previews/history_width.png)](history_width.pdf) |
| [PDF](neumann_storage.pdf) · [Data](../output/experiments/tt_m7_comparison_20261114/neumann_storage/storage.csv) · [Study](../EXPERIMENTS.md#section-53-computational-cost-and-storage) | [PDF](history_width.pdf) · [Data](../output/experiments/tt_m7_comparison_20261114/history_width/records.json) · [Study](../EXPERIMENTS.md#section-53-computational-cost-and-storage) |

## Error and high dimensions

| 5.7 · Truncation and the residual gap | 5.8 · Residual bound and observed residual |
| :---: | :---: |
| [![Figure 5.7 Truncation and the residual gap](previews/direct_gap.png)](direct_gap.pdf) | [![Figure 5.8 Residual bound and observed residual](previews/joint_bound.png)](joint_bound.pdf) |
| [PDF](direct_gap.pdf) · [Data](../output/experiments/tt_m7_comparison_20261114/direct_validation/measured/diagnostics.csv) · [Study](../EXPERIMENTS.md#section-54-residuals-solution-error-and-projection) | [PDF](joint_bound.pdf) · [Data](../output/experiments/tt_m7_comparison_20261114/direct_validation/measured/diagnostics.csv) · [Study](../EXPERIMENTS.md#section-54-residuals-solution-error-and-projection) |

| 5.9 · Four 20-dimensional problems | 5.10 · Preconditioned problems and TT ranks |
| :---: | :---: |
| [![Figure 5.9 Four 20-dimensional problems](previews/highdim_all_cases.png)](highdim_all_cases.pdf) | [![Figure 5.10 Preconditioned problems and TT ranks](previews/highdim_preconditioned.png)](highdim_preconditioned.pdf) |
| [PDF](highdim_all_cases.pdf) · [A100 curves](../output/experiments/tt_m7_comparison_20261114/highdim/a100/curves.csv) · [Preconditioned curves](../output/experiments/tt_m7_comparison_20261114/highdim/preconditioned/curves.csv) · [Study](../EXPERIMENTS.md#section-55-high-dimensional-problems-and-amen) | [PDF](highdim_preconditioned.pdf) · [A100 curves](../output/experiments/tt_m7_comparison_20261114/highdim/a100/curves.csv) · [Preconditioned curves](../output/experiments/tt_m7_comparison_20261114/highdim/preconditioned/curves.csv) · [Study](../EXPERIMENTS.md#section-55-high-dimensional-problems-and-amen) |

## AMEn and overflow networks

| 5.11 · Time to solution with AMEn and TT-sDGMRES | 5.12 · Strongly coupled overflow queues |
| :---: | :---: |
| [![Figure 5.11 Time to solution with AMEn and TT-sDGMRES](previews/amen_scaling.png)](amen_scaling.pdf) | [![Figure 5.12 Strongly coupled overflow queues](previews/overflow_comparison.png)](overflow_comparison.pdf) |
| [PDF](amen_scaling.pdf) · [Data](../output/experiments/tt_m7_comparison_20261114/highdim/amen_equal/) · [Study](../EXPERIMENTS.md#section-55-high-dimensional-problems-and-amen) | [PDF](overflow_comparison.pdf) · [Data](../output/experiments/tt_m7_comparison_20261114/overflow_comparison/trace.csv) · [Study](../EXPERIMENTS.md#section-56-overflow-queues) |

| 5.13 · Rank growth in the overflow network | 5.14 · Routing probability and network size |
| :---: | :---: |
| [![Figure 5.13 Rank growth in the overflow network](previews/overflow_rank_diagnostic.png)](overflow_rank_diagnostic.pdf) | [![Figure 5.14 Routing probability and network size](previews/overflow_sizes.png)](overflow_sizes.pdf) |
| [PDF](overflow_rank_diagnostic.pdf) · [Data](../output/experiments/tt_m7_comparison_20261114/overflow_comparison/rank_diagnostic.csv) · [Study](../EXPERIMENTS.md#section-56-overflow-queues) | [PDF](overflow_sizes.pdf) · [Data](../output/experiments/tt_m7_comparison_20261114/overflow_sizes/checkpoints.csv) · [Study](../EXPERIMENTS.md#section-56-overflow-queues) |
