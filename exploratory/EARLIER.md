# Earlier TT-sDGMRES studies

[Exploratory experiments](README.md) · [Paper results](../EXPERIMENTS.md) · [Solver guide](../solver/README.md)

Choose a topic, then open the suggested file. The final column links the original folders for configurations, traces and related implementations. The [inventory](inventory.csv) lists files under their original study names.

[Sketches](#sketches) · [Orthogonalization and restarts](#orthogonalization-and-restarts) · [Compression and operator products](#compression-and-operator-products) · [Residuals and solution accuracy](#residuals-and-solution-accuracy) · [Neumann solvers](#neumann-solvers) · [Preconditioning](#preconditioning)

These 49 directories include methods, controls and small checks that informed later experiments. Labels such as `pilot` and `smoke` identify preliminary tests. A directory called `formal` identifies a batch within that study. Use the paper index to identify the runs cited in the manuscript.

## Sketches

| Study | Open first | Study folders |
| --- | --- | --- |
| Original and sketched Neumann solvers | [Summary](../output/sketched_dgmres_20261016/report/summary.csv) | [Code](../experiments/sketched_dgmres_20261016/) · [Outputs](../output/sketched_dgmres_20261016/) · [Results](../results/sketched_dgmres_20261016/) |
| Small local checks of the sketched solver | [Smoke test](../results/sketched_dgmres_local/smoke_wpt2mx1r/summary.json) | [Results](../results/sketched_dgmres_local/) |
| Sketch geometry, kernel costs and solver behavior | [Geometry](../output/experiments/sketch_comparison_20261018/geometry_summary.csv) · [Solver](../output/experiments/sketch_comparison_20261018/solver_summary.csv) | [Code](../experiments/sketch_comparison_20261018/) · [Records](../output/experiments/sketch_comparison_20261018/) |
| Scaling the sketch as the problem grows | [Run status](../output/experiments/sketch_scaling_20261018/figure_run_status.csv) · [Summary](../output/experiments/sketch_scaling_20261018/summary.csv) | [Code](../experiments/sketch_scaling_20261018/) · [Records](../output/experiments/sketch_scaling_20261018/) |
| Khatri–Rao sketch residuals at different tensor orders | [Held-out measurements](../output/experiments/kr_order_residual/heldout_kr.csv) | [Records](../output/experiments/kr_order_residual/) |
| Khatri–Rao stress tests | [Traces](../output/experiments/kr_stress/kr_stress_traces.csv) · [Rank-one control](../output/experiments/kr_stress/rank_one_control/summary.csv) | [Records](../output/experiments/kr_stress/) |
| Orthogonal TT sketches and fused contractions | [Summary](../output/experiments/ttstack_paper_sync_20261018/summary.csv) | [Code](../experiments/ttstack_paper_sync_20261018/) · [Records](../output/experiments/ttstack_paper_sync_20261018/) |
| Changing the outer sketch and the inner TT rounding separately | [Paired ratios](../output/experiments/ttstack_round_ablation_20261018/paired_ratios.json) | [Code](../experiments/ttstack_round_ablation_20261018/) · [Records](../output/experiments/ttstack_round_ablation_20261018/) |
| Choosing the TT block rank and adding sketch rows | [Selection rule](../experiments/adaptive_ttstack_20261027/controller.py) · [Runs](../output/experiments/adaptive_ttstack_20261027/formal_n12d6_01/summary.csv) | [Code](../experiments/adaptive_ttstack_20261027/) · [Records](../output/experiments/adaptive_ttstack_20261027/) |
| Distortion on a fixed overflow-queue subspace | [Distortion measurements](../output/experiments/overflow_queue_distortion_20261028/queue_n12d6_k16_s400_r8_seeds20_stream_01/distortion.csv) | [Code](../experiments/overflow_queue_distortion_20261028/) · [Records](../output/experiments/overflow_queue_distortion_20261028/) |
| Fixed and adaptive sketches on the overflow queue | [Pilot summary](../output/experiments/overflow_queue_sketch_20261028/pilot_n12d6_seed0_01/summary.csv) | [Code](../experiments/overflow_queue_sketch_20261028/) · [Records](../output/experiments/overflow_queue_sketch_20261028/) |

## Orthogonalization and restarts

| Study | Open first | Study folders |
| --- | --- | --- |
| Incomplete orthogonalization with coordinate or sketched residuals | [Summary](../output/experiments/incomplete_vs_sketch/summary.json) · [History](../output/experiments/incomplete_vs_sketch/history.csv) | [Code](../experiments/incomplete_vs_sketch/) · [Records](../output/experiments/incomplete_vs_sketch/) |
| Selecting vectors by correlation | [Implementation](../experiments/correlation_orthogonalization_20261018/orthogonalization.py) | [Code](../experiments/correlation_orthogonalization_20261018/) |
| Selective modified Gram–Schmidt using TT inner products | [All runs](../output/experiments/selective_orth_comparison_20261018/all_runs.csv) | [Code](../experiments/selective_orth_comparison_20261018/) · [Records](../output/experiments/selective_orth_comparison_20261018/) |
| Selecting four directions from a sketched least-squares problem | [Selection rule](../experiments/sketch_select_orth_20261019/orthogonalization.py) · [Runs](../output/experiments/sketch_select_orth_20261019/q4_confirmation.csv) | [Code](../experiments/sketch_select_orth_20261019/) · [Records](../output/experiments/sketch_select_orth_20261019/) |
| Conditioning checks after TT rounding | [All runs](../output/experiments/guarded_orth_20261019/all_runs.csv) | [Code](../experiments/guarded_orth_20261019/) · [Records](../output/experiments/guarded_orth_20261019/) |
| Stabilization triggered during iteration | [Held-out runs](../output/experiments/triggered_stability_20261019/heldout.csv) | [Code](../experiments/triggered_stability_20261019/) · [Records](../output/experiments/triggered_stability_20261019/) |
| Stabilization through oversampling and operator powers | [Confirmation runs](../output/experiments/preventive_stability_20261021/fresh_confirmation.csv) | [Code](../experiments/preventive_stability_20261021/) · [Records](../output/experiments/preventive_stability_20261021/) |
| Reusing information across restarts | [Held-out comparison](../output/experiments/restart_reuse_comparison_20261029/heldout_j2_20261029_125100/figures/run_table.csv) | [Code](../experiments/restart_reuse_comparison_20261029/) · [Records](../output/experiments/restart_reuse_comparison_20261029/) |

## Compression and operator products

| Study | Open first | Study folders |
| --- | --- | --- |
| Comparing three TT compression policies | [Summary](../output/rounding_comparison_20261016/report/summary.csv) | [Code](../experiments/rounding_comparison_20261016/) · [Outputs](../output/rounding_comparison_20261016/) · [Results](../results/rounding_comparison_20261016/) |
| Rounding and solution reconstruction across problem families | [All runs](../output/experiments/pure_rr_convergence_20261019/all_runs.csv) | [Code](../experiments/pure_rr_convergence_20261019/) · [Records](../output/experiments/pure_rr_convergence_20261019/) |
| Successive randomized compression on Neumann–Poisson | [Paired runs](../output/experiments/src_neumann_20261117/paired_formal/summary.json) | [Code](../experiments/src_neumann_20261117/) · [Records](../output/experiments/src_neumann_20261117/) |
| Successive randomized compression at higher operator rank | [Paired runs](../output/experiments/src_high_mpo_20261118/paired_D16/summary.json) | [Code](../experiments/src_high_mpo_20261118/) · [Records](../output/experiments/src_high_mpo_20261118/) |
| Caching exact or compressed powers of a matrix product operator | [Benchmark](../output/experiments/general_power_cache_20261022/results.json) | [Code](../experiments/general_power_cache_20261022/) · [Records](../output/experiments/general_power_cache_20261022/) |
| Approximating an operator by a Kronecker sum | [Summary](../output/experiments/kronsum_projection_20261022/summary.csv) | [Code](../experiments/kronsum_projection_20261022/) · [Records](../output/experiments/kronsum_projection_20261022/) |

## Residuals and solution accuracy

| Study | Open first | Study folders |
| --- | --- | --- |
| Backward errors of three solvers across five problems | [Error checks](../output/experiments/five_case_comparison_20261023/formal_run_20261023_03_paper_aligned/audit_summary.csv) | [Code](../experiments/five_case_comparison_20261023/) · [Records](../output/experiments/five_case_comparison_20261023/) |
| Jordan–Neumann test construction and solver setup | [Test problem](../experiments/jordan_index2_comparison_20261027/problem.py) · [Driver](../experiments/jordan_index2_comparison_20261027/run.py) | [Code](../experiments/jordan_index2_comparison_20261027/) |
| Jordan–Neumann trajectories for Drazin indices 1, 2 and 3 | [Trajectories](../output/jordan_index_overlay_20261027/jordan_indices_overlay.trajectory.csv) | [Code](../experiments/jordan_index_overlay_20261027/) · [Outputs](../output/jordan_index_overlay_20261027/) |
| How closely do sketched residuals track true residuals? | [Measurements](../experiments/residual_reliability_20261105/server_snapshot/results/all_measurements.csv) · [Threshold crossings](../experiments/residual_reliability_20261105/server_snapshot/results/first_crossing.csv) | [Code](../experiments/residual_reliability_20261105/) |
| Comparing residuals at the same iteration across dimensions | [Ratios](../experiments/residual_reliability_n34_20261105/server_snapshot/results/matched_iteration_ratios.csv) | [Code](../experiments/residual_reliability_n34_20261105/) |
| Controlling the nullspace component during recompression with a known dual vector | [Prototype](../experiments/null_balance_rounding_20261114/prototype.py) · [Summary](../output/experiments/null_balance_rounding_20261114/summary.csv) | [Code](../experiments/null_balance_rounding_20261114/) · [Records](../output/experiments/null_balance_rounding_20261114/) |
| Reconstructing the solution from a latent representation | [Prototype](../experiments/anchored_rounding_20261114/prototype.py) · [Runs](../output/experiments/anchored_rounding_20261114/runs.csv) | [Code](../experiments/anchored_rounding_20261114/) · [Records](../output/experiments/anchored_rounding_20261114/) |
| Comparing physical and latent representations with sketch-based direction selection | [Paired analysis](../output/experiments/sio_anchor_comparison_20261115/formal_12p6/analysis/summary.csv) | [Code](../experiments/sio_anchor_comparison_20261115/) · [Records](../output/experiments/sio_anchor_comparison_20261115/) |
| Sensitivity to nullspace contamination | [Stress tests](../output/experiments/sio_pollution_stress_20261115/formal_few_mixed_12p6/analysis/summary.csv) · [Accuracy check](../experiments/sio_pollution_stress_20261115/run_high_precision_audit.py) | [Code](../experiments/sio_pollution_stress_20261115/) · [Records](../output/experiments/sio_pollution_stress_20261115/) |

## Neumann solvers

| Study | Open first | Study folders |
| --- | --- | --- |
| Full-vector and TT solvers with backward and solution error targets | [Endpoints](../output/experiments/neumann_dense_pair_20261026/neumann_n12d6_01/figures/measured_endpoints.csv) | [Code](../experiments/neumann_dense_pair_20261026/) · [Records](../output/experiments/neumann_dense_pair_20261026/) |
| Full-vector and TT solvers with a backward error target | [Run summary](../output/experiments/neumann_backward_pair_20261026/neumann_n12d6_02/summary.json) | [Code](../experiments/neumann_backward_pair_20261026/) · [Records](../output/experiments/neumann_backward_pair_20261026/) |
| Adding ordinary TT-DGMRES to the backward error comparison | [Endpoints](../output/experiments/neumann_backward_three_20261026/neumann_n12d6_01/figures/measured_endpoints.csv) | [Code](../experiments/neumann_backward_three_20261026/) · [Records](../output/experiments/neumann_backward_three_20261026/) |
| Solution accuracy at saved checkpoints | [Summary](../output/experiments/neumann_pair_accuracy_20261026/neumann_n128d5_rank64_01/summary.json) | [Code](../experiments/neumann_pair_accuracy_20261026/) · [Records](../output/experiments/neumann_pair_accuracy_20261026/) |
| External solvers including AMEn and MALS | [Order six](../output/experiments/neumann_external_comparison_20261024/fair_main_12pow6_01/summary_table.csv) · [Order ten](../output/experiments/neumann_external_comparison_20261024/fair_main_12pow10_01/scaling_final_results.csv) | [Code](../experiments/neumann_external_comparison_20261024/) · [Records](../output/experiments/neumann_external_comparison_20261024/) |
| AMEn and TT-sDGMRES under a specified truncation rule | [Measurements](../output/experiments/neumann_papertruncation_20261024/formal_01/figures/measured_results.csv) | [Code](../experiments/neumann_papertruncation_20261024/) · [Records](../output/experiments/neumann_papertruncation_20261024/) |
| Independent checks of the AMEn comparison | [Verification](../output/experiments/neumann_amen_verification_20261025/verification.json) | [Records](../output/experiments/neumann_amen_verification_20261025/) |
| Drazin–Chebyshev iteration in TT format | [Small comparison](../output/experiments/neumann_dca_comparison_20261025/pipeline_n16d3_01/summary.json) | [Code](../experiments/neumann_dca_comparison_20261025/) · [Records](../output/experiments/neumann_dca_comparison_20261025/) |
| Truncation sensitivity of the Drazin–Chebyshev iteration | [Truncation checks](../output/experiments/neumann_dca_audit_20261026/truncation_01/summary.json) | [Code](../experiments/neumann_dca_audit_20261026/) · [Records](../output/experiments/neumann_dca_audit_20261026/) |
| Drazin–Chebyshev, TT-DGMRES and TT-sDGMRES | [Small comparison](../output/experiments/neumann_three_method_comparison_20261026/pipeline_n16d3_02/summary.json) | [Code](../experiments/neumann_three_method_comparison_20261026/) · [Records](../output/experiments/neumann_three_method_comparison_20261026/) |

## Preconditioning

| Study | Open first | Study folders |
| --- | --- | --- |
| Exponential-sum approximation to the inverse on the Neumann range | [Measurements](../output/experiments/neumann_expsum_20261025/formal_q8_source_01/figures/measured_results.csv) | [Code](../experiments/neumann_expsum_20261025/) · [Records](../output/experiments/neumann_expsum_20261025/) |
| Polynomial right preconditioning | [Chebyshev implementation](../experiments/tt_dgmres_polynomial_preconditioner_20261025/preconditioner.py) | [Code](../experiments/tt_dgmres_polynomial_preconditioner_20261025/) |
| Preconditioned Neumann solver with separate processes | [Small check](../experiments/neumann_large_pc_20261029/smoke_local_1/summary.json) | [Code](../experiments/neumann_large_pc_20261029/) |
| Three Neumann methods with preconditioning | [Small check](../experiments/neumann_three_pc_20261029/smoke_local/figures/source_data.csv) | [Code](../experiments/neumann_three_pc_20261029/) |
| Local Neumann comparisons and Arnoldi costs | [Profile](../experiments/neumann_two_local_20261103/arnoldi_profile.json) · [Accuracy driver](../experiments/neumann_two_local_20261103/run_accuracy.py) | [Code](../experiments/neumann_two_local_20261103/) |
