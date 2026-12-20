# Running a paper experiment

[Home](../README.md) · [Solver functions](../solver/README.md) · [Paper data](../EXPERIMENTS.md) · [Exploratory studies](../exploratory/README.md)

Use these drivers to **measure a new run**. To redraw a published plot, follow the [CPU plotting instructions](../README.md#reproduce-the-figures). For a worked comparison, start with [Figure 5.4](../solver/README.md#how-do-i-rerun-a-comparison).

The paper inputs are available in the [compact ZIP](https://github.com/zhan820/TT-sDGMRES/archive/1f6e02b2ef40381dbafd22214f94b09234b55048.zip). Use a fresh working directory for new measurements. Some drivers resume runs from existing files or write to the same directories as the archived data. A directory date identifies its source tree. Use the current paper numbers below to choose a driver.

## GPU notebooks

The notebook links open the archived source cells. Four more notebooks can be exported locally with `python prepare_notebooks.py` from the repository root. The [exporter](../prepare_notebooks.py) writes the files shown in monospace to `generated/notebooks/` without running the experiments. The hardware column shows what was used in the paper. Some cells check the assigned device.

| Paper result | Notebook or generated filename | Hardware |
| --- | --- | --- |
| 5.2–5.3 · Embedding distortion and block rank | [Neumann sketch study](../output/experiments/tt_m7_comparison_20261114/ttstack_study/Neumann_TTStack_L4.ipynb) | L4 |
| 5.4 · Four methods on Neumann–Poisson | `neumann_benchmark.ipynb` · [which records to select](../solver/README.md#how-do-i-rerun-a-comparison) | L4 |
| 5.5 · Memory by tensor order | [Storage study](../output/experiments/tt_m7_comparison_20261114/neumann_storage/Neumann_storage.ipynb) plus order 7 from Figure 5.4 | L4 |
| Table 5.6 · TT-DGMRES and TT-sDGMRES | `tt_baseline.ipynb` | T4 |
| Figure 5.6 · Initial sample size | [Fixed and history-based sampling](../output/experiments/tt_m7_comparison_20261114/history_width/history_width.ipynb) | L4 |
| 5.7–5.8 · Residual gap and error bound | [Diagnostic experiments](../output/experiments/tt_m7_comparison_20261114/direct_validation/BTTS_validation.ipynb) | L4 |
| 5.9–5.10 · Four problems of order 20 | [Two sections of the same notebook](../output/experiments/tt_m7_comparison_20261114/highdim/TT_sDGMRES_20pow20.ipynb) | A100 |
| 5.12–5.13 · Overflow queue and rank control | [Seven-state network](../output/experiments/tt_m7_comparison_20261114/overflow_comparison/Overflow_Comparison.ipynb) plus `overflow_rank.ipynb` for 5.13(b) | L4 |
| 5.14 · Seven-state routing probabilities | Reuse 5.12 for 1. Use `overflow_005.ipynb` for 0.05 and [weak coupling](../output/experiments/tt_m7_comparison_20261114/overflow_weak/Overflow_Weak_L4.ipynb) for 0.01 and 0.001. | L4 |
| 5.14 · Twelve-state routing probabilities | [All four probabilities](../output/experiments/tt_m7_comparison_20261114/overflow_sizes/Overflow_Sizes_L4.ipynb) | L4 |

## CPU drivers

| Paper result | Where to start |
| --- | --- |
| Table 3.1 · Arnoldi cost | [Profile each operation](neumann_two_local_20261103/profile_arnoldi.py) |
| Figure 5.1 and Table 5.3 · Direct or recursive construction | [Paired-run driver](tt_m7_comparison_20261114/paper_checks/local.py) · [iteration code](tt_m7_comparison_20261114/paper_checks/worker.py) |
| Tables 5.9–5.10 · Projection and restart | [Final projection](tt_m7_comparison_20261114/paper_checks/final_projection.py) · [restart](tt_m7_comparison_20261114/paper_checks/restart_check.py) |
| Figure 5.11 · Comparison with AMEn | [Machine repair](tt_m7_comparison_20261114/amen_scale.py) · [PDEs](tt_m7_comparison_20261114/amen_scale_pc.py) · [bundled backend](neumann_external_comparison_20261024/vendor/amen/) |

For timing comparisons, match the device, thread count and stopping rule in the [paper index](../EXPERIMENTS.md#find-a-result-by-question). The local timing driver uses Windows PowerShell to record the processor. The [earlier study index](../exploratory/EARLIER.md) covers the other dated directories and parameter sweeps.
