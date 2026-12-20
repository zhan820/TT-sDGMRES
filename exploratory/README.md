# Exploratory TT-sDGMRES experiments

This archive collects the comparisons, parameter sweeps, pilot runs and small numerical checks behind *TT-DGMRES with Randomized Sketching for Singular Linear Systems with Tensor Product Structure*. For the exact inputs to a figure or table in the paper, use the [paper index](../EXPERIMENTS.md). Some experiments here use earlier solver choices, different stopping rules or different hardware.

[Browse the full inventory](inventory.csv) · [Download large numerical arrays](https://github.com/zhan820/TT-sDGMRES/releases/tag/exploratory-data) · [Search array paths](arrays.csv)

## Where to start

The original directory layout keeps the relative paths used by the drivers. The links below point to measurements whenever a summary is available. The [main driver directory](../experiments/tt_m7_comparison_20261114/) contains the associated implementations. A solver name, a directory name or a run status describes the run as recorded.

| Question | Measurements and implementation |
| --- | --- |
| How do the three solvers behave when the Drazin index or the generalized-nullspace component changes? | [Correctness runs](../experiments/drazin_correctness/results_t4/results.csv), [larger test](../experiments/drazin_correctness/results_t4_n1024/results.csv), [drivers](../experiments/drazin_correctness/) |
| How do time, memory and convergence change with problem size? | [Storage measurements](../experiments/storage_scaling/results_L4/recorded_results.csv), [missing cases](../experiments/storage_scaling/results_L4/missing_cases.json), [partial records](../experiments/storage_scaling/interrupted_run_observations.json) |
| What changes when acceleration steps are removed? | [Ablation summary](../experiments/ablation_gap/results_L4/ablation_summary.csv), [timing](../experiments/ablation_gap/results_L4/ablation_timing.csv), [gap histories](../experiments/ablation_gap/results_L4/gap_history.csv), [drivers](../experiments/ablation_gap/) |
| How do sketch size, parameters and problem family affect the result? | [Sketch tests](../experiments/sketch_parameters_applications/results_L4/experiment4_summary.csv), [parameter runs](../experiments/sketch_parameters_applications/results_L4/experiment6_runs.csv), [applications](../experiments/sketch_parameters_applications/results_L4/experiment7_true_residuals.csv), [supplementary driver](../experiments/supplement_45.py) |
| How do restart, truncation and projection affect the Neumann–Poisson problem? | [Order five](../experiments/drazin_correctness/results_neumann_L4/trace.csv), [order seven](../experiments/drazin_correctness/results_neumann_12pow7/trace.csv), [unrestarted](../output/experiments/tt_m7_comparison_20261114/unrestarted/summary.csv), [optimized full-vector baseline](../output/experiments/tt_m7_comparison_20261114/fast_DGMRES_L4/summary.csv), [rounding](../output/experiments/tt_m7_comparison_20261114/round_L4/summary.csv) |
| How do the variants compare across four problems of size 12⁷? | [Poisson, convection–diffusion, birth–death and Jordan runs](../output/experiments/tt_m7_comparison_20261114/four_suite_12pow7/summary.csv), [matched runs](../output/experiments/tt_m7_comparison_20261114/four_suite_12pow7/matched.csv), [traces](../output/experiments/tt_m7_comparison_20261114/four_suite_12pow7/trace.csv), [source snapshot](../output/experiments/tt_m7_comparison_20261114/four_suite_12pow7/reproduce/) |
| What happens on the Markov chain and overflow network as the window and rank cap vary? | [Rounding](../output/experiments/tt_m7_comparison_20261114/chains_rounding_12pow5/summary.csv), [recent directions](../output/experiments/tt_m7_comparison_20261114/chains_recent_12pow5/summary.csv), [rank cap](../output/experiments/tt_m7_comparison_20261114/chains_cap_12pow7/summary.csv), [limits](../output/experiments/tt_m7_comparison_20261114/chain_limits/) |
| What is the effect of the sketch or projection? | [Single-sided and two-sided sketching](../output/experiments/tt_m7_comparison_20261114/chains_twosided_12pow7/summary.csv), [row counts](../output/experiments/tt_m7_comparison_20261114/chains_rows_12pow7/summary.csv), [tensor-product projection](../output/experiments/tt_m7_comparison_20261114/chains_projection_12pow7/summary.csv), [singular convection–diffusion](../output/experiments/tt_m7_comparison_20261114/convection_sketches_12pow7/summary.csv) |
| Can the overflow network be solved more accurately? | [Sketches](../output/experiments/tt_m7_comparison_20261114/overflow_sketches_12pow5/summary.csv), [least-squares controls](../output/experiments/tt_m7_comparison_20261114/overflow_unsketched/summary.csv), [direct and recurrent construction](../output/experiments/tt_m7_comparison_20261114/overflow_recurrence/comparison.csv), [small checks](../output/experiments/tt_m7_comparison_20261114/overflow_preconditioner_check/), [rank diagnostics](../output/experiments/tt_m7_comparison_20261114/overflow_rank_check/summary.csv) |
| Which additional strategies were tried on the overflow network? | [KR baseline](../output/experiments/tt_m7_comparison_20261114/overflow_kr_12pow7/), [preconditioning](../output/experiments/tt_m7_comparison_20261114/overflow_kr_preconditioned_12pow7/), [augmentation](../output/experiments/tt_m7_comparison_20261114/overflow_kr_augmented_12pow7/), [Chan approximation](../output/experiments/tt_m7_comparison_20261114/overflow_chan_12pow7/), [refinement](../output/experiments/tt_m7_comparison_20261114/overflow_refine_12pow7/summary.csv), [restart](../output/experiments/tt_m7_comparison_20261114/overflow_restart_12pow7/), [routing and size](../output/experiments/tt_m7_comparison_20261114/overflow_sizes/summary.csv) |
| How do direct and recurrent construction compare on a staggered grid? | [MAC Oseen system, viscosity 1](../output/experiments/tt_m7_comparison_20261114/mac_oseen/summary.csv), [checkpoints](../output/experiments/tt_m7_comparison_20261114/mac_oseen/checkpoints.csv), [operator and drivers](../experiments/tt_m7_comparison_20261114/mac_oseen/) |
| Where are the high-dimensional pilots and diagnostics? | [High-dimensional records](../output/experiments/tt_m7_comparison_20261114/highdim/), [smaller TT control](../output/experiments/tt_m7_comparison_20261114/small_tt_control/), [direct construction checks](../output/experiments/tt_m7_comparison_20261114/direct_validation/), [history-based sampling](../output/experiments/tt_m7_comparison_20261114/history_width/) |

## How to read the results

- Start with the summary, then look up the matching method, case, seed, device and parameters in the run record. Several tables contain multiple rows per run. The inventory counts files.
- Check the recorded stopping status before comparing endpoint errors. The archive includes runs that reached an iteration limit, failed a check or stopped early. Some interrupted runs have only terminal observations. Missing histories have not been interpolated.
- Timings, sketch residuals, explicitly recomputed transformed residuals and solution errors have separate meanings. Compare timings within a matched experiment using its recorded timing rules.
- Historical identifiers, including TTStack, OTTS and M7, remain in the records. Inspect the corresponding implementation before equating two variants. [Reading the paper archive](../EXPERIMENTS.md) gives the manuscript mapping.
- The notebooks are source copies with cell output and account metadata removed. Numeric outputs are stored separately where available. Some GPU drivers check for a particular device or expect a Colab environment. Work in a separate checkout when rerunning a driver that writes results. Solver runs are independent of the integrity checks.
- The portable plotting helper supports older exploratory drivers. Historical plot audits and machine-specific utilities are outside this archive. The measured series and archived figures are the reference. The [paper plotting instructions](../README.md#reproduce-the-figures) use a separate pipeline.

## Optional numerical arrays

Small arrays are kept next to their records. The [supplementary downloads](https://github.com/zhan820/TT-sDGMRES/releases/tag/exploratory-data) store larger TT cores, PyTorch inputs and solutions, dense NumPy vectors and intermediate checkpoints. Each ZIP can be used independently. [arrays.csv](arrays.csv) maps each original path to a ZIP member, including duplicate files that share one stored copy. [archives.csv](archives.csv) lists the archive sizes and SHA-256 hashes.

Download the ZIPs of interest to a separate directory. From the repository root, run the following commands with Python 3.9 or later.

```sh
python exploratory/restore.py /path/to/downloads --check-only
python exploratory/restore.py /path/to/downloads
```

Add `--all` to require every archive or `--dest /path/to/empty-directory` to extract into another directory. The utility checks hashes, skips matching files and stops at a conflicting file. It does not load serialized tensors. When reading PyTorch data, use a supported PyTorch version with `weights_only=True` and `map_location="cpu"`.

The project's code uses the [MIT License](../LICENSE) and original data and figures use [CC BY 4.0](../DATA_LICENSE.md). Existing third-party notices apply. The [PyTorch comparison implementation](../reproduce_tt_sgmres/tt_sgmres_pytorch.py) identifies the [tt-sgmres source](https://github.com/numpi/tt-sgmres/tree/5a895b75682b375479012e719c159b649fa242e5) used as its numerical reference.

## Earlier studies by directory

The following links cover earlier numerical studies and shared solver components. Dates identify the original source directories. Some studies share drivers, and some retain only measurements or an implementation. The [inventory](inventory.csv) lists each path separately.

| Study directory | Source and records |
| --- | --- |
| `adaptive_ttstack_20261027` | [drivers](../experiments/adaptive_ttstack_20261027/) · [data](../output/experiments/adaptive_ttstack_20261027/) |
| `anchored_rounding_20261114` | [drivers](../experiments/anchored_rounding_20261114/) · [data](../output/experiments/anchored_rounding_20261114/) |
| `correlation_orthogonalization_20261018` | [drivers](../experiments/correlation_orthogonalization_20261018/) |
| `five_case_comparison_20261023` | [drivers](../experiments/five_case_comparison_20261023/) · [data](../output/experiments/five_case_comparison_20261023/) |
| `general_power_cache_20261022` | [drivers](../experiments/general_power_cache_20261022/) · [data](../output/experiments/general_power_cache_20261022/) |
| `guarded_orth_20261019` | [drivers](../experiments/guarded_orth_20261019/) · [data](../output/experiments/guarded_orth_20261019/) |
| `incomplete_vs_sketch` | [drivers](../experiments/incomplete_vs_sketch/) · [data](../output/experiments/incomplete_vs_sketch/) |
| `jordan_index2_comparison_20261027` | [drivers](../experiments/jordan_index2_comparison_20261027/) |
| `jordan_index_overlay_20261027` | [drivers](../experiments/jordan_index_overlay_20261027/) · [other outputs](../output/jordan_index_overlay_20261027/) |
| `kr_order_residual` | [data](../output/experiments/kr_order_residual/) |
| `kr_stress` | [data](../output/experiments/kr_stress/) |
| `kronsum_projection_20261022` | [drivers](../experiments/kronsum_projection_20261022/) · [data](../output/experiments/kronsum_projection_20261022/) |
| `neumann_amen_verification_20261025` | [data](../output/experiments/neumann_amen_verification_20261025/) |
| `neumann_backward_pair_20261026` | [drivers](../experiments/neumann_backward_pair_20261026/) · [data](../output/experiments/neumann_backward_pair_20261026/) |
| `neumann_backward_three_20261026` | [drivers](../experiments/neumann_backward_three_20261026/) · [data](../output/experiments/neumann_backward_three_20261026/) |
| `neumann_dca_audit_20261026` | [drivers](../experiments/neumann_dca_audit_20261026/) · [data](../output/experiments/neumann_dca_audit_20261026/) |
| `neumann_dca_comparison_20261025` | [drivers](../experiments/neumann_dca_comparison_20261025/) · [data](../output/experiments/neumann_dca_comparison_20261025/) |
| `neumann_dense_pair_20261026` | [drivers](../experiments/neumann_dense_pair_20261026/) · [data](../output/experiments/neumann_dense_pair_20261026/) |
| `neumann_expsum_20261025` | [drivers](../experiments/neumann_expsum_20261025/) · [data](../output/experiments/neumann_expsum_20261025/) |
| `neumann_external_comparison_20261024` | [drivers](../experiments/neumann_external_comparison_20261024/) · [data](../output/experiments/neumann_external_comparison_20261024/) |
| `neumann_large_pc_20261029` | [drivers](../experiments/neumann_large_pc_20261029/) |
| `neumann_pair_accuracy_20261026` | [drivers](../experiments/neumann_pair_accuracy_20261026/) · [data](../output/experiments/neumann_pair_accuracy_20261026/) |
| `neumann_papertruncation_20261024` | [drivers](../experiments/neumann_papertruncation_20261024/) · [data](../output/experiments/neumann_papertruncation_20261024/) |
| `neumann_three_method_comparison_20261026` | [drivers](../experiments/neumann_three_method_comparison_20261026/) · [data](../output/experiments/neumann_three_method_comparison_20261026/) |
| `neumann_three_pc_20261029` | [drivers](../experiments/neumann_three_pc_20261029/) |
| `neumann_two_local_20261103` | [drivers](../experiments/neumann_two_local_20261103/) |
| `null_balance_rounding_20261114` | [drivers](../experiments/null_balance_rounding_20261114/) · [data](../output/experiments/null_balance_rounding_20261114/) |
| `overflow_queue_distortion_20261028` | [drivers](../experiments/overflow_queue_distortion_20261028/) · [data](../output/experiments/overflow_queue_distortion_20261028/) |
| `overflow_queue_sketch_20261028` | [drivers](../experiments/overflow_queue_sketch_20261028/) · [data](../output/experiments/overflow_queue_sketch_20261028/) |
| `preventive_stability_20261021` | [drivers](../experiments/preventive_stability_20261021/) · [data](../output/experiments/preventive_stability_20261021/) |
| `pure_rr_convergence_20261019` | [drivers](../experiments/pure_rr_convergence_20261019/) · [data](../output/experiments/pure_rr_convergence_20261019/) |
| `residual_reliability_20261105` | [drivers](../experiments/residual_reliability_20261105/) |
| `residual_reliability_n34_20261105` | [drivers](../experiments/residual_reliability_n34_20261105/) |
| `restart_reuse_comparison_20261029` | [drivers](../experiments/restart_reuse_comparison_20261029/) · [data](../output/experiments/restart_reuse_comparison_20261029/) |
| `rounding_comparison_20261016` | [drivers](../experiments/rounding_comparison_20261016/) · [other outputs](../output/rounding_comparison_20261016/) · [results](../results/rounding_comparison_20261016/) |
| `selective_orth_comparison_20261018` | [drivers](../experiments/selective_orth_comparison_20261018/) · [data](../output/experiments/selective_orth_comparison_20261018/) |
| `sio_anchor_comparison_20261115` | [drivers](../experiments/sio_anchor_comparison_20261115/) · [data](../output/experiments/sio_anchor_comparison_20261115/) |
| `sio_pollution_stress_20261115` | [drivers](../experiments/sio_pollution_stress_20261115/) · [data](../output/experiments/sio_pollution_stress_20261115/) |
| `sketch_comparison_20261018` | [drivers](../experiments/sketch_comparison_20261018/) · [data](../output/experiments/sketch_comparison_20261018/) |
| `sketch_scaling_20261018` | [drivers](../experiments/sketch_scaling_20261018/) · [data](../output/experiments/sketch_scaling_20261018/) |
| `sketch_select_orth_20261019` | [drivers](../experiments/sketch_select_orth_20261019/) · [data](../output/experiments/sketch_select_orth_20261019/) |
| `sketched_dgmres_20261016` | [drivers](../experiments/sketched_dgmres_20261016/) · [other outputs](../output/sketched_dgmres_20261016/) · [results](../results/sketched_dgmres_20261016/) |
| `sketched_dgmres_local` | [results](../results/sketched_dgmres_local/) |
| `src_high_mpo_20261118` | [drivers](../experiments/src_high_mpo_20261118/) · [data](../output/experiments/src_high_mpo_20261118/) |
| `src_neumann_20261117` | [drivers](../experiments/src_neumann_20261117/) · [data](../output/experiments/src_neumann_20261117/) |
| `triggered_stability_20261019` | [drivers](../experiments/triggered_stability_20261019/) · [data](../output/experiments/triggered_stability_20261019/) |
| `tt_dgmres_polynomial_preconditioner_20261025` | [drivers](../experiments/tt_dgmres_polynomial_preconditioner_20261025/) |
| `ttstack_paper_sync_20261018` | [drivers](../experiments/ttstack_paper_sync_20261018/) · [data](../output/experiments/ttstack_paper_sync_20261018/) |
| `ttstack_round_ablation_20261018` | [drivers](../experiments/ttstack_round_ablation_20261018/) · [data](../output/experiments/ttstack_round_ablation_20261018/) |
