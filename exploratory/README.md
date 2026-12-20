# Exploratory TT-sDGMRES experiments

[Repository home](../README.md) · [Paper figures and tables](../EXPERIMENTS.md) · [Solver guide](../solver/README.md) · [Earlier studies](EARLIER.md)

Use this page to compare solver choices or investigate a particular run. The linked tables and traces open directly on GitHub. Only readers inspecting saved vectors, TT cores or intermediate checkpoints need the [array downloads](ARRAYS.md).

[Accuracy and storage](#accuracy-and-storage) · [Sketches and rounding](#sketches-and-rounding) · [Markov and overflow problems](#markov-and-overflow-problems) · [Large systems](#large-systems) · [Files and downloads](#files-and-downloads)

## Start with one comparison

The [four-problem summary](../output/experiments/tt_m7_comparison_20261114/four_suite_12pow7/summary.csv) compares 17 variants on Neumann–Poisson, singular convection–diffusion, birth–death and Jordan systems of size 12⁷. For example, filter by `case = poisson` and `method = dgmres40` for restarted DGMRES on Neumann–Poisson.

- **Endpoint and cost.** Check `status`, `steps`, `residual` and `online_s` in the summary. For a run that reaches the iteration limit, `online_s` gives the elapsed solve time up to that limit.
- **Convergence curve.** Use the same case and method in the [step history](../output/experiments/tt_m7_comparison_20261114/four_suite_12pow7/trace.csv). The [matched comparison](../output/experiments/tt_m7_comparison_20261114/four_suite_12pow7/matched.csv) gives residuals, time and basis storage at step 40 for the Poisson case. For other problems, check `step` before comparing rows.
- **Implementation.** See the [variant definitions](../output/experiments/tt_m7_comparison_20261114/four_suite_12pow7/reproduce/sources/suite_solver.py), [full source snapshot](../output/experiments/tt_m7_comparison_20261114/four_suite_12pow7/reproduce/) and [run records](../output/experiments/tt_m7_comparison_20261114/four_suite_12pow7/records.json).

## Accuracy and storage

| Question | Open first | Details and code |
| --- | --- | --- |
| Does a small transformed residual imply a small solution error? | [Drazin indices 1–4](../experiments/drazin_correctness/results_t4/results.csv) · [N = 1,024](../experiments/drazin_correctness/results_t4_n1024/results.csv) | Compare `residual_success` and `solution_success` as `zero_amplitude` varies. [Drivers](../experiments/drazin_correctness/) |
| How does storage grow with tensor order? | [Storage at common steps](../output/experiments/tt_m7_comparison_20261114/neumann_storage/common_steps.csv) · [Run totals](../output/experiments/tt_m7_comparison_20261114/neumann_storage/storage.csv) | [Storage driver](../experiments/tt_m7_comparison_20261114/neumann_storage.py) · [Earlier partial run](../experiments/storage_scaling/results_L4/recorded_results.csv) |
| What changes under tensor-product projection? | Neumann–Poisson traces for [12⁵](../experiments/drazin_correctness/results_neumann_L4/trace.csv) and [12⁷](../experiments/drazin_correctness/results_neumann_12pow7/trace.csv) | [Window comparison](../experiments/drazin_correctness/results_neumann_L4/window_summary.csv) · [Projection code](../experiments/drazin_correctness/neumann_krylov_projection.py) |
| How does the full-vector baseline affect timings? | [A100 comparison](../output/experiments/tt_m7_comparison_20261114/four_A100/summary.csv) · [Unrestarted DGMRES](../output/experiments/tt_m7_comparison_20261114/unrestarted/summary.csv) | [Optimized L4 comparison](../output/experiments/tt_m7_comparison_20261114/fast_DGMRES_L4/summary.csv) · [Baseline code](../experiments/tt_m7_comparison_20261114/fast_dgmres.py) |
| What happens when acceleration steps are removed? | [Ablation summary](../experiments/ablation_gap/results_L4/ablation_summary.csv) · [Timings](../experiments/ablation_gap/results_L4/ablation_timing.csv) | [Gap histories](../experiments/ablation_gap/results_L4/gap_history.csv) · [Drivers](../experiments/ablation_gap/) |

**Partial storage data.** The [early L4 inventory](../experiments/storage_scaling/results_L4/missing_cases.json) lists 17 saved runs out of 30 planned. The [terminal observations](../experiments/storage_scaling/interrupted_run_observations.json) lack complete iteration histories and solution arrays. For the storage figure in the manuscript, follow the [figure instructions](../README.md#reproduce-the-figures) and [paper index](../EXPERIMENTS.md).

## Sketches and rounding

| Question | Open first | Details and code |
| --- | --- | --- |
| How accurately do the sketches preserve the residual subspace? | [Embedding summary](../output/experiments/tt_m7_comparison_20261114/direct_validation/measured/embedding_summary.csv) · [Individual trials](../output/experiments/tt_m7_comparison_20261114/direct_validation/measured/embedding_trials.csv) | [Order sweep](../experiments/sketch_parameters_applications/results_L4/experiment4_summary.csv) · [Supplementary driver](../experiments/supplement_45.py) |
| How does the sketch affect convergence? | [Neumann–Poisson](../output/experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/summary.csv) · [Convection–diffusion](../output/experiments/tt_m7_comparison_20261114/convection_sketches_12pow7/summary.csv) | [Block ranks](../output/experiments/tt_m7_comparison_20261114/ttstack_study/rank_summary.csv) · [Distortion](../output/experiments/tt_m7_comparison_20261114/ttstack_study/distortion_summary.csv) |
| How does the initial sample size affect TT rounding? | [History-based sampling](../output/experiments/tt_m7_comparison_20261114/history_width/) · [Rounding variants](../output/experiments/tt_m7_comparison_20261114/round_L4/summary.csv) | [Summary](../output/experiments/tt_m7_comparison_20261114/history_width/summary.csv) · [Runs](../output/experiments/tt_m7_comparison_20261114/history_width/runs.csv) · [Sampling code](../experiments/tt_m7_comparison_20261114/history_width.py) |
| How do block rank and restart window affect the solver? | [Parameter runs](../experiments/sketch_parameters_applications/results_L4/experiment6_runs.csv) | [Coupled-system residuals](../experiments/sketch_parameters_applications/results_L4/experiment7_true_residuals.csv) · [Driver](../experiments/sketch_parameters_applications/experiment67.py) |
| How large is the residual gap? | [Direct construction checks](../output/experiments/tt_m7_comparison_20261114/direct_validation/) · [Stepwise diagnostics](../output/experiments/tt_m7_comparison_20261114/direct_validation/measured/diagnostics.csv) | [CPU comparisons](../output/experiments/tt_m7_comparison_20261114/paper_checks/local_cpu/summary.csv) · [Detailed records](../output/experiments/tt_m7_comparison_20261114/paper_checks/local_cpu/runs.csv) |

## Markov and overflow problems

For the paired tests, filter `case` by `markov` or `overflow`. The 12⁷ rank-cap, sketch and projection sweeps below reached their iteration limits. Compare residuals at a common step and inspect the recorded ranks.

| Question | Open first | Details and code |
| --- | --- | --- |
| Which directions and truncation rule were used at 12⁵? | [Recent vs. selected directions](../output/experiments/tt_m7_comparison_20261114/chains_recent_12pow5/summary.csv) · [TT rounding](../output/experiments/tt_m7_comparison_20261114/chains_rounding_12pow5/summary.csv) | [Direction selection](../experiments/tt_m7_comparison_20261114/chain_recent_comparison.py) · [Rounding code](../experiments/tt_m7_comparison_20261114/chain_rounding_comparison.py) |
| How sensitive are the results to the rank cap? | [Rank caps](../output/experiments/tt_m7_comparison_20261114/chains_cap_12pow7/summary.csv) · [Tolerance and rank limits](../output/experiments/tt_m7_comparison_20261114/chain_limits/) | [Traces](../output/experiments/tt_m7_comparison_20261114/chain_limits/trace.csv) · [Driver](../experiments/tt_m7_comparison_20261114/chain_cap_comparison.py) |
| Does changing the sketch reduce work? | [One-sided vs. two-sided](../output/experiments/tt_m7_comparison_20261114/chains_twosided_12pow7/summary.csv) · [Sketch rows](../output/experiments/tt_m7_comparison_20261114/chains_rows_12pow7/summary.csv) | [Two-sided comparison](../experiments/tt_m7_comparison_20261114/chain_twosided.py) · [Row sweep](../experiments/tt_m7_comparison_20261114/chain_rows.py) |
| Does tensor-product projection reduce rank? | [Projection summary](../output/experiments/tt_m7_comparison_20261114/chains_projection_12pow7/summary.csv) · [Rank histories](../output/experiments/tt_m7_comparison_20261114/chains_projection_12pow7/ranks.csv) | [Residuals](../output/experiments/tt_m7_comparison_20261114/chains_projection_12pow7/trace.csv) · [Projection code](../experiments/tt_m7_comparison_20261114/chain_projection.py) |

### Overflow network controls

- **Coupling and problem size.** [Routing probabilities at 7⁷ and 12⁷](../output/experiments/tt_m7_comparison_20261114/overflow_sizes/summary.csv) · [Rank diagnostics](../output/experiments/tt_m7_comparison_20261114/overflow_comparison/rank_diagnostic.csv) · [Small rank tests](../output/experiments/tt_m7_comparison_20261114/overflow_rank_check/summary.csv).
- **Least squares.** [Sketch choice at 12⁵](../output/experiments/tt_m7_comparison_20261114/overflow_sketches_12pow5/summary.csv) · [With and without the primary sketch](../output/experiments/tt_m7_comparison_20261114/overflow_unsketched/summary.csv) · [Direct vs. recurrent construction](../output/experiments/tt_m7_comparison_20261114/overflow_recurrence/comparison.csv) · [Checkpoints](../output/experiments/tt_m7_comparison_20261114/overflow_recurrence/checkpoints.csv).
- **Preconditioners and corrections at 12⁷.** Each of these four trials reached 300 steps. Compare [KR baseline](../output/experiments/tt_m7_comparison_20261114/overflow_kr_12pow7/), [right preconditioning](../output/experiments/tt_m7_comparison_20261114/overflow_kr_preconditioned_12pow7/), [augmentation](../output/experiments/tt_m7_comparison_20261114/overflow_kr_augmented_12pow7/) and [Chan preconditioning](../output/experiments/tt_m7_comparison_20261114/overflow_chan_12pow7/). Each folder contains `record.json`, `trace.csv` and a notebook. See also [small checks](../output/experiments/tt_m7_comparison_20261114/overflow_preconditioner_check/), [refinement](../output/experiments/tt_m7_comparison_20261114/overflow_refine_12pow7/summary.csv) and [restart](../output/experiments/tt_m7_comparison_20261114/overflow_restart_12pow7/).

## Large systems

| Study | Open first | Details and code |
| --- | --- | --- |
| Staggered-grid Oseen system, viscosity 1 | [Direct vs. recurrent construction](../output/experiments/tt_m7_comparison_20261114/mac_oseen/summary.csv) · [Checkpoints](../output/experiments/tt_m7_comparison_20261114/mac_oseen/checkpoints.csv) | [Operator and drivers](../experiments/tt_m7_comparison_20261114/mac_oseen/) |
| 20²⁰ unknowns | [Neumann and repair](../output/experiments/tt_m7_comparison_20261114/highdim/a100/summary.csv) · [Preconditioned convection and Markov](../output/experiments/tt_m7_comparison_20261114/highdim/preconditioned/summary.csv) | [AMEn comparison on CPU](../output/experiments/tt_m7_comparison_20261114/highdim/amen_cpu/summary.csv) · [All records](../output/experiments/tt_m7_comparison_20261114/highdim/) |
| Early solver controls | [Small TT control](../output/experiments/tt_m7_comparison_20261114/small_tt_control/) · [Initial run](../output/experiments/tt_m7_comparison_20261114/formal/summary.csv) · [Extended run](../output/experiments/tt_m7_comparison_20261114/formal_extended/summary.csv) | The initial and extended batches include failed runs. Check each row's `status`. |

## Files and downloads

- [Earlier studies by topic](EARLIER.md) groups 49 directories. The [main drivers](../experiments/tt_m7_comparison_20261114/) and [inventory](inventory.csv) retain historical method names, including OTTS, TTStack and M7. Match the method, parameters, device and timing convention before comparing runs across folders.
- [Array guide](ARRAYS.md) · [Path map](arrays.csv) · [Archive checksums](archives.csv) · [ZIP downloads](https://github.com/zhan820/TT-sDGMRES/releases/tag/exploratory-data). The inventory counts files. A run can produce several files.
- Notebook outputs and account metadata were removed. Saved measurements are separate. Some drivers require a specific GPU or Colab environment and write to result directories. Use a separate checkout when rerunning them.
- [MIT code license](../LICENSE) · [CC BY 4.0 data license](../DATA_LICENSE.md). Third-party notices apply. The [PyTorch comparison implementation](../reproduce_tt_sgmres/tt_sgmres_pytorch.py) identifies the [tt-sgmres reference](https://github.com/numpi/tt-sgmres/tree/5a895b75682b375479012e719c159b649fa242e5).
