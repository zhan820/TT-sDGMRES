# Solver guide

**For your own system**, [download just TT-sDGMRES](https://github.com/zhan820/TT-sDGMRES/raw/main/solver/tt_sdgmres.zip) or [read the public API](../tt_sdgmres/README.md). Its [main iteration](../tt_sdgmres/_solver.py) accepts TT cores directly. The files below are the archived experiment implementations.

**Start with Figure 5.4.** The [four-method summary](../output/experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/summary.csv) compares the solvers on the same seven-dimensional Neumann–Poisson problem. The [trace](../output/experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/trace.csv) gives the residual by step and time. Rows marked `offline` come from extra diagnostic reconstructions outside the solve timer.

## Which implementation should I read?

| Paper method | Run identifier | Entry point |
| --- | --- | --- |
| DGMRES, full vectors | `dgmres` | [`suite_dense.dense`](sources/suite_dense.py#L10) |
| sDGMRES, full vectors | `sdgmres16` | [`pair_full.full`](sources/pair_full.py#L55) |
| TT-sDGMRES, KRP or BTTS | `krp16` or `two16` | [`suite_solver.tensor` and `_solve`](sources/suite_solver.py#L119) |
| TT-DGMRES, full orthogonalization | `TT-DGMRES` in Table 5.6 | [`tt_baseline.paired`](../experiments/tt_m7_comparison_20261114/paper_checks/tt_baseline.py#L54) compares it with short-window TT-sDGMRES. |

The methods have experiment-specific interfaces. In the Neumann benchmark, [`suite_models.build`](sources/suite_models.py) creates the problem dictionary `p`. [`suite_worker.run`](sources/suite_worker.py#L87) reads the configuration, dispatches each method with `p` and its settings, checks the solution and emits a run record. Look for `status`, `steps`, `online` (seconds), `residual` and `peak_basis_bytes`.

## Where are the algorithmic choices?

- **Fixed sketch.** [The TT solver](sources/suite_solver.py#L183) builds the main sketch `S` and the auxiliary sketch `theta` before iteration. [`make_bounded_sketch`](sources/experiments/sketch_scaling_20261018/bounded_sketches.py#L215) selects `ttstack_r1` for KRP and `otts_r8` for BTTS. Both sketches have 480 rows. The suffix `16` denotes the candidate count. [Sketch-and-select](sources/experiments/sketch_select_orth_20261019/orthogonalization.py) retains up to four directions.
- **Direct construction.** [The iteration](sources/suite_solver.py#L263) calls [`apply_operator_chain`](sources/experiments/ttstack_paper_sync_20261018/fused_sketch.py) to form each sketched operator image. For the direct and recursive branches side by side, see [`worker.solve` for Figure 5.1](../experiments/tt_m7_comparison_20261114/paper_checks/worker.py#L113).
- **History-based sampling.** [`KRPRounder._sum_round`](sources/experiments/rounding_comparison_20261016/random_round.py#L158) uses previous accepted TT ranks to choose initial sample widths. [`history_width.make_payload`](../experiments/tt_m7_comparison_20261114/history_width.py#L22) sets up the fixed-width controls for Figure 5.6.

## How do I rerun a comparison?

[`sources/`](sources/) contains the unpacked snapshot for the three sketched runs. [`run_sketches.py`](run_sketches.py) **starts GPU computation when imported or executed**. It embeds its own source and configuration. Editing [`config.json`](sources/config.json) leaves that embedded job unchanged.

From the repository root, inspect the configuration and export the [Colab notebooks](../prepare_notebooks.py) without starting a solver.

```sh
python -m json.tool solver/sources/config.json
python prepare_notebooks.py
```

Open the relevant file in `generated/notebooks/` with a CUDA-enabled PyTorch runtime. The [solver requirements](../requirements.txt) list supporting packages.

- **Figure 5.4.** Run both code cells of `neumann_benchmark.ipynb` on one L4. Take `dgmres` from `pair_records.json` and the three sketched methods from `sketch_records.json`.
- **Table 5.6.** Use `tt_baseline.ipynb`. The published comparison used a Tesla T4.

For other problems, follow the [experiment index](../EXPERIMENTS.md). To redraw figures directly from the saved data, use [the reproduction instructions](../README.md#reproduce-the-figures).
