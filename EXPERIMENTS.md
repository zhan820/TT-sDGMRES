# Paper experiments

[Repository home](README.md) · [Figure gallery](figures/README.md) · [Solver guide](solver/README.md) · [Exploratory experiments](exploratory/README.md) · [Archived method names](#reading-the-archived-names)

**Find a result by its number in the English paper.** Figure numbers open PDFs. Table numbers link to measurements. For Tables 5.1 and 5.2, use the [problem and hardware overview](#find-a-result-by-question).

**To redraw a figure**, follow the [CPU setup instructions](README.md#reproduce-the-figures) and run [reproduce.py](reproduce.py) from the repository root. The first command lists the figures. The second draws only Figure 5.4.

```sh
python reproduce.py --list
python reproduce.py --only 5.4
```

Open `generated/figures/neumann_sketches_12pow7.pdf` and the matching `.sources.json` in `generated/checks/` for the input hashes and panel selections. The [paper ZIP](README.md) contains everything needed to redraw all 16 figures with the [plotting dependencies](requirements-figures.txt). Use the experiment drivers below only for **new measurements**, in a separate checkout.

When reading a CSV with Python’s `csv` module, open it with `encoding="utf-8-sig"` to handle files with a byte order mark.

## Find a result by question

**Table 5.1** lists the test problems. **Table 5.2** gives the hardware and repetitions. The links below lead to the measurements for each study. CPU runs in Section 5 used one thread on an AMD Ryzen 5 6600H.

| Question | Paper results | Problem and equipment |
| --- | --- | --- |
| Where does Arnoldi spend time? How are the sketches built? | [Figures 3.1–3.2 and Table 3.1](#section-3-arnoldi-cost-and-sketch-diagrams) | Neumann–Poisson, 12⁶, CPU |
| How do column construction and sketch rank affect the solve? | [Figures 5.1–5.3 and Table 5.3](#section-52-construction-and-sketch-quality) | Singular convection–diffusion, 12⁷, CPU. Neumann–Poisson, 12ᵈ, L4 |
| How do TT storage, shorter orthogonalization windows and history-based sampling affect cost? | [Figures 5.4–5.6 and Tables 5.4–5.7](#section-53-computational-cost-and-storage) | Neumann–Poisson, 12ᵈ, L4 and T4 |
| How tight is the residual bound? How does projection affect solution error? | [Figures 5.7–5.8 and Tables 5.8–5.10](#section-54-residuals-solution-error-and-projection) | Neumann–Poisson and Jordan, 8⁴, L4. Mixed Jordan and coupled chain, 4⁴, CPU |
| Can the solver scale to order 20? How does it compare with AMEn? | [Figures 5.9–5.11 and Table 5.11](#section-55-high-dimensional-problems-and-amen) | Four 20²⁰ systems, A100-SXM4-40GB. AMEn comparison, 20ᵈ and n⁵, CPU |
| How does coupling affect convergence and rank growth? | [Figures 5.12–5.14 and Table 5.12](#section-56-overflow-queues) | Overflow queues, 7⁷ and 12⁷, L4 |

## Section 3. Arnoldi cost and sketch diagrams

- [Table 3.1](experiments/neumann_two_local_20261103/arnoldi_profile.json) gives the operation profile for the first 12 Arnoldi steps and the remaining work. Average each operation’s time over the three runs, then divide by the mean total time. [Profiling script](experiments/neumann_two_local_20261103/profile_arnoldi.py).
- [Figure 3.1](figures/row_kr_zh.pdf) shows the rowwise Khatri–Rao product (KRP). [Figure 3.2](figures/ttstack_network_compact_zh.pdf) shows the Block Tensor-Train Sketch (BTTS). The functions [fig31](plotting/draw_paper_figures.py#L162) and [fig32](plotting/draw_paper_figures.py#L198) draw the diagrams directly, without input data.

## Section 5.2. Construction and sketch quality

| Result | Measurements | Experiment code |
| --- | --- | --- |
| [Figure 5.1](figures/convection_columns.pdf) and [Table 5.3](output/experiments/tt_m7_comparison_20261114/paper_checks/local_cpu/runs.csv) · Direct vs. recursive construction | [Checkpoints](output/experiments/tt_m7_comparison_20261114/paper_checks/local_cpu/checkpoints.csv) · [Per-run JSON](output/experiments/tt_m7_comparison_20261114/paper_checks/local_cpu/) | [Driver](experiments/tt_m7_comparison_20261114/paper_checks/local.py) · [Worker](experiments/tt_m7_comparison_20261114/paper_checks/worker.py) · [Report](experiments/tt_m7_comparison_20261114/paper_checks/report.py) |
| [Figure 5.2](figures/ttstack_distortion.pdf) · Fixed-subspace distortion | [Individual draws](output/experiments/tt_m7_comparison_20261114/ttstack_study/distortion_runs.csv) · [Subspaces](output/experiments/tt_m7_comparison_20261114/ttstack_study/space.json) | [Distortion test](experiments/tt_m7_comparison_20261114/ttstack_distortion.py) · [Study driver](experiments/tt_m7_comparison_20261114/ttstack_study.py) |
| [Figure 5.3](figures/ttstack_rank_sweep.pdf) · Block rank, steps and time | [Solver runs](output/experiments/tt_m7_comparison_20261114/ttstack_study/rank_runs.csv) · [Full records](output/experiments/tt_m7_comparison_20261114/ttstack_study/solver.json) | [Study driver](experiments/tt_m7_comparison_20261114/ttstack_study.py) · [L4 notebook for both sketch tests](output/experiments/tt_m7_comparison_20261114/ttstack_study/Neumann_TTStack_L4.ipynb) |

- **5.1.** Filter both CSVs to `kind=perf` and `arm=direct` or `w2` (recursive). Panels (a,b) use `repeat=0`. Panels (c,d) show all five pairs at step 300. For Table 5.3, take the median of each residual at that step and the medians of `time_columns` and `online` in the run file.
- **5.2.** Group by tensor order `d` (3, 5, 7, 9) and block rank `R`. The markers and bars show the median and interquartile range of 20 draws. The KRP control has `R=1`.
- **5.3.** Group by `variant` (KRP, R2, R4, R8, R16). Both medians include all five runs, including the R2 run that reached the iteration limit.

## Section 5.3. Computational cost and storage

| Result | Measurements | Experiment code |
| --- | --- | --- |
| [Figure 5.4](figures/neumann_sketches_12pow7.pdf) and [Table 5.4](output/experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/timing_breakdown.csv) · Seven-dimensional benchmark | [Four traces](output/experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/trace.csv) · [Timing and errors](output/experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/summary.csv) | [Full-vector comparison](experiments/tt_m7_comparison_20261114/neumann_pair.py) · [Sketch comparison](experiments/tt_m7_comparison_20261114/neumann_sketches.py) · [Solver sources](solver/sources/) |
| [Figure 5.5](figures/neumann_storage.pdf) and [Table 5.5](output/experiments/tt_m7_comparison_20261114/neumann_storage/storage.csv) · Basis storage and peak GPU memory | [Storage by order](output/experiments/tt_m7_comparison_20261114/neumann_storage/storage.csv) · [Run records](output/experiments/tt_m7_comparison_20261114/neumann_storage/records.json) | [Driver](experiments/tt_m7_comparison_20261114/neumann_storage.py) · [Report](experiments/tt_m7_comparison_20261114/report_neumann_storage.py) |
| [Table 5.6](output/experiments/tt_m7_comparison_20261114/paper_checks/tt_baseline/comparison.csv) · Full vs. short-window orthogonalization | [All 18 runs](output/experiments/tt_m7_comparison_20261114/paper_checks/tt_baseline/formal/summary.csv) · [Individual records](output/experiments/tt_m7_comparison_20261114/paper_checks/tt_baseline/formal/) | [Driver](experiments/tt_m7_comparison_20261114/paper_checks/tt_baseline.py) · [Report](experiments/tt_m7_comparison_20261114/paper_checks/tt_baseline_report.py) |
| [Figure 5.6](figures/history_width.pdf) and [Table 5.7](output/experiments/tt_m7_comparison_20261114/history_width/history_table.csv) · Initial sample size | [Expansion histories](output/experiments/tt_m7_comparison_20261114/history_width/records.json) · [All 50 runs](output/experiments/tt_m7_comparison_20261114/history_width/runs.csv) | [Driver](experiments/tt_m7_comparison_20261114/history_width.py) · [Table script](experiments/tt_m7_comparison_20261114/table_history_width.py) |

- **5.4.** The combined trace uses `dgmres` from the [matched baseline](output/experiments/tt_m7_comparison_20261114/neumann_matched_12pow7/) and three methods from the [sketched runs](output/experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/). Each folder contains `records.json` and the solver ZIP. Rows marked `offline` give residuals reconstructed outside the timed solve. The operation counts and percentages in Table 5.4 cover the three sketched methods.
- **5.5.** The order-seven data reuse Figure 5.4. Orders 3–7 include DGMRES and both TT variants. Order 8 includes only the TT variants. Each configuration has one L4 run.
- **Table 5.6.** Use the three-run medians by method and order from the paired T4 experiment. The L4 storage experiment has a different set of methods.
- **5.6.** Panel (a) takes the median over runs reaching each step. Panel (b) uses pairs where both strategies converged. Table 5.7 uses the step-50 medians and the terminal `successes` count. For the last column, count runs with `status=converged` and `rel_error <= 1e-8` for each strategy.

## Section 5.4. Residuals, solution error and projection

**Figures 5.7 and 5.8 and Table 5.8 share one [diagnostics CSV](output/experiments/tt_m7_comparison_20261114/direct_validation/measured/diagnostics.csv).** To redraw the pair, run `python reproduce.py --only 5.7 5.8`. The [run records](output/experiments/tt_m7_comparison_20261114/direct_validation/measured/records/) named `diag_*.json` contain the underlying diagnostics.

| Result | Measurements and selection | Experiment code |
| --- | --- | --- |
| [Figure 5.7](figures/direct_gap.pdf) · Where does the residual gap arise? | Fix `eps_b=1e-12` in (a,b) and `eps_x=1e-12` in (c,d). Take medians over five runs at each step and tolerance. | [Driver](experiments/tt_m7_comparison_20261114/direct_validation/run.py) · [Diagnostics](experiments/tt_m7_comparison_20261114/direct_validation/diagnostics.py) |
| [Figure 5.8](figures/joint_bound.pdf) and [Table 5.8](output/experiments/tt_m7_comparison_20261114/direct_validation/measured/diagnostics.csv) · How tight is the joint bound? | Panels (a,b) fix both tolerances at `1e-12`. Panels (c,d) use the median and 95th percentile of 45 ratios per step. [Independent check](output/experiments/tt_m7_comparison_20261114/paper_checks/bound_audit/points.csv). | [Ratio calculation](plotting/draw_paper_figures.py#L466) · [Bound audit](experiments/tt_m7_comparison_20261114/paper_checks/bound_audit.py) |
| [Table 5.9](output/experiments/tt_m7_comparison_20261114/paper_checks/final_projection/records.csv) · Final projection | Compare `raw` and `exact` with the [SSFP records](output/experiments/tt_m7_comparison_20261114/paper_checks/final_projection/m7.csv). Take five-run medians of `true_rel`, `solution_rel` and `null_rel` by problem, tolerance and method. The `iterative` rows are a separate control. | [Final projection](experiments/tt_m7_comparison_20261114/paper_checks/final_projection.py) |
| [Table 5.10](output/experiments/tt_m7_comparison_20261114/paper_checks/restart_check/records.csv) · Restarting on the mixed Jordan system | Select `rows=128` (16 blocks) in the [cycle summaries](output/experiments/tt_m7_comparison_20261114/paper_checks/restart_check/summary.csv) and [SSFP records](output/experiments/tt_m7_comparison_20261114/paper_checks/restart_check/m7.csv). For each tolerance use all 25 cycles for extrema and the five cycle-5 values for terminal medians. | [Restart test](experiments/tt_m7_comparison_20261114/paper_checks/restart_check.py) |

For **Table 5.8**, compute `bound_412 / true_residual` **before** aggregating. Nine tolerance pairs, five runs and steps 1–16 give 720 ratios per problem. Step zero is the exact initial condition and contributes no observation. Use the maximum of `delta` over the same rows.

## Section 5.5. High-dimensional problems and AMEn

| Result | Measurements | Experiment code |
| --- | --- | --- |
| [Figure 5.9](figures/highdim_all_cases.pdf) · Time to reduce the residual in 20 dimensions | [Neumann and machine repair](output/experiments/tt_m7_comparison_20261114/highdim/a100/curves.csv) · [Coupled chain and convection–diffusion](output/experiments/tt_m7_comparison_20261114/highdim/preconditioned/curves.csv) | [Unpreconditioned](experiments/tt_m7_comparison_20261114/highdim.py) · [Preconditioned](experiments/tt_m7_comparison_20261114/pc20.py) |
| [Figure 5.10](figures/highdim_preconditioned.pdf) · Residual and TT rank by step | [Preconditioned curves](output/experiments/tt_m7_comparison_20261114/highdim/preconditioned/curves.csv) from Figure 5.9 | [Shared data selection](plotting/draw_paper_figures.py#L554) · [Panel code](plotting/draw_paper_figures.py#L596) |
| [Table 5.11](output/experiments/tt_m7_comparison_20261114/highdim/) · Timings for the four problems | [Neumann and repair](output/experiments/tt_m7_comparison_20261114/highdim/a100/summary.csv) · [Chain and convection–diffusion](output/experiments/tt_m7_comparison_20261114/highdim/preconditioned/summary.csv) | [Timing report](experiments/tt_m7_comparison_20261114/report_highdim.py) |
| [Figure 5.11](figures/amen_scaling.pdf) · TT-sDGMRES vs. AMEn at equal solution accuracy | [Median times](output/experiments/tt_m7_comparison_20261114/highdim/amen_equal/medians.csv) · [Machine repair runs](output/experiments/tt_m7_comparison_20261114/highdim/amen_equal/matched/) · [PDE runs](output/experiments/tt_m7_comparison_20261114/highdim/amen_equal/gap/matched/) | [Machine repair](experiments/tt_m7_comparison_20261114/amen_scale.py) · [PDEs](experiments/tt_m7_comparison_20261114/amen_scale_pc.py) · [Comparison](experiments/tt_m7_comparison_20261114/amen_scale_plot.py) |

- **5.9–5.10.** Both figures use the first paired run for each problem and strategy. The plotting script loads both curve files for both figures. Table 5.11 uses all five `online_s` values in each problem–variant group, with the second and fourth smallest times bracketing the median.
- **5.11.** Use `repair_*.json` for machine repair and all matched JSON files in the PDE folder. The reported time is the median `seconds` over three CPU runs to reach relative solution error at most `1e-6`. The upper row fixes the mode size at 20 and the lower row fixes the order at 5.

## Section 5.6. Overflow queues

| Result | Measurements | Experiment code |
| --- | --- | --- |
| [Figure 5.12](figures/overflow_comparison.pdf) and [Table 5.12](output/experiments/tt_m7_comparison_20261114/overflow_comparison/summary.csv) · Strong coupling | [Traces](output/experiments/tt_m7_comparison_20261114/overflow_comparison/trace.csv) · [Run records](output/experiments/tt_m7_comparison_20261114/overflow_comparison/records.json) | [Solver comparison](experiments/tt_m7_comparison_20261114/overflow_comparison.py) |
| [Figure 5.13](figures/overflow_rank_diagnostic.pdf) · Rank growth with and without TT truncation | [Rank measurements](output/experiments/tt_m7_comparison_20261114/overflow_comparison/rank_diagnostic.csv) · [Full-vector Arnoldi control](output/experiments/tt_m7_comparison_20261114/overflow_comparison/arnoldi_unfolding.json) | [Control run](experiments/tt_m7_comparison_20261114/overflow_rank_l4.py) · [Rank analysis](experiments/tt_m7_comparison_20261114/overflow_rank_diagnostic.py) |
| [Figure 5.14](figures/overflow_sizes.pdf) · Routing probability and problem size | [Combined checkpoints](output/experiments/tt_m7_comparison_20261114/overflow_sizes/checkpoints.csv) · [Seven states per queue](output/experiments/tt_m7_comparison_20261114/overflow_weak/) · [Twelve states per queue](output/experiments/tt_m7_comparison_20261114/overflow_sizes/) | [Routing study](experiments/tt_m7_comparison_20261114/overflow_weak.py) · [Size comparison](experiments/tt_m7_comparison_20261114/overflow_sizes.py) |

- **5.12.** For `dgmres40`, `tt200` and `tt343`, use the step and elapsed time at the first residual check at or below `1e-3`, terminal values and peak basis storage. Blank threshold fields mean the run never reached that target.
- **5.13.** Panel (a) reuses the run with rank cap 343 in Figure 5.12 and reports the **current** basis-vector and solution ranks. Panel (b) uses `r3_svd_eps_1e-8` from the untruncated control.
- **5.14.** Filter the combined checkpoints to `construction=direct` and `rank_cap=343`. The seven-state series reuse the strong-coupling run from Figure 5.12 alongside the weaker routing cases. Here `basis_max_rank` is the **running maximum**. Each distinct configuration was run once.

## Reading the archived names

| Identifier | Meaning in the paper |
| --- | --- |
| `dgmres`, `sdgmres16` | Full-vector DGMRES and sDGMRES in the Neumann benchmark. |
| `krp16`, `two16` | TT-sDGMRES with KRP and BTTS, respectively. The [benchmark implementation](solver/sources/suite_solver.py#L183) uses `ttstack_r1` for Gaussian rank-one KRP and `otts_r8` for BTTS with block rank 8. Use `variant` in Figure 5.3 to distinguish the four BTTS ranks. |
| `m7.csv` | Shifted matrix sign function projection (SSFP) results. Tables 5.9 and 5.10 use distinct files in the final-projection and restart folders. |
| Earlier figure and table numbers | Several filenames and notebook labels predate the paper’s final numbering. For example, the storage records refer to Figure 5.4 as Figure 5.1. Groups 5.1–5.3 in the operation timing CSV now form Table 5.4. |

**BTTS** names the paper’s Block Tensor-Train Sketch. **TTStack** names the literature method and appears in some historical filenames and class names. For the Neumann benchmark, [make_bounded_sketch](solver/sources/experiments/sketch_scaling_20261018/bounded_sketches.py#L215) selects the orthogonal block implementation for `otts_r*`. [OrthogonalTTStackSketch](solver/sources/experiments/sketch_comparison_20261018/sketches.py#L148) generates and scales its cores.

[All paper plotting routines](plotting/draw_paper_figures.py) · [Experiment drivers](experiments/tt_m7_comparison_20261114/) · [Measurement folders](output/experiments/tt_m7_comparison_20261114/)
