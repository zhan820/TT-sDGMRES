# TT-sDGMRES

Source code, experimental data and figures for *TT-DGMRES with Randomized Sketching for Singular Linear Systems with Tensor Product Structure*.

Start with the [experiment index](EXPERIMENTS.md) to find the inputs and scripts for each of the paper’s 16 figures and 13 tables. The numbering follows the English manuscript. [Browse the figures](figures/) or [open the measurements](output/experiments/tt_m7_comparison_20261114/).

## Exploratory experiments

The [exploratory archive](exploratory/README.md) links the earlier comparisons, parameter sweeps, control experiments and incomplete runs to their code and measurements. The [file inventory](exploratory/inventory.csv) and [optional numerical arrays](https://github.com/zhan820/TT-sDGMRES/releases/tag/exploratory-data) include the larger solution tensors and checkpoints. Reproducing the paper figures requires only this repository.

## Formal verification

The [Lean 4 project](formal/TTsDGMRES/) contains the proof of Theorem 3.1 for both BTTS embedding conditions (3.7a) and (3.7b). See the [verification instructions](formal/TTsDGMRES/README.md#reproduce-the-verification) and [axiom audit](formal/TTsDGMRES/Audit.lean).

## Reproduce the figures

Run these commands from the repository root. The integrity check uses only the Python standard library. Figure generation reads the saved measurements and runs on a CPU.

```sh
python verify.py
python -m pip install -r requirements-figures.txt
python reproduce.py
```

The reference environment used Python 3.9.13, NumPy 1.21.5, pandas 1.4.4 and Matplotlib 3.5.2. Use a separate Python 3.9 environment for these pinned versions. Run `python reproduce.py --list` to list the figures or `python reproduce.py --only 5.1 5.11` to select individual panels of the study. Rebuilt PDFs go into `generated/figures/` and source and layout checks go into `generated/checks/`.

## Run the numerical experiments

The [solver sources](solver/sources/) include the fixed benchmark implementation and configuration. The [experiment drivers](experiments/tt_m7_comparison_20261114/) implement the individual studies. The [data directory](output/experiments/tt_m7_comparison_20261114/) preserves the original directory layout because the drivers use relative paths and some read a specific archived solver ZIP. The date in a directory name identifies the source tree.

For new measurements, use a separate checkout and an environment with a PyTorch build for the intended CPU or GPU. Install the remaining packages with `python -m pip install -r requirements.txt`. Some drivers check the device, reuse completed runs or write to the archived result directories. The timing records are specific to their hardware. Use the index to identify the matched runs.

- **CPU**. The original local comparison uses Windows PowerShell to record the processor. The projection and restart checks use NumPy and SciPy. The AMEn comparison uses the bundled TorchTT backend. The index identifies the entry points.
- **GPU**. The paper experiments include eight input notebooks with embedded solver code. The saved measurements are in JSON and CSV files alongside them. The notebooks retain the original cell sources and have their execution outputs and account metadata removed.
- **Additional Colab cells**. Run `python prepare_notebooks.py` to export the seven-dimensional Neumann comparison, the paired TT baseline, the full-vector rank control and the seven-state overflow experiment at routing probability 0.05 to `generated/notebooks/`. This step only creates notebooks. Running their cells launches numerical experiments.

## Provenance

Some drivers and raw fields use historical figure numbers and method names. See [Reading the archived names](EXPERIMENTS.md#reading-the-archived-names). The data include runs that reached a time or iteration limit. Use the status field and the paper’s stopping criterion when computing success rates.

The release uses relative paths in place of local directories and a standalone script in place of a private Colab link. The three frozen benchmark ZIP files are preserved byte for byte. Historical run hashes identify the original execution inputs. [SHA256SUMS](SHA256SUMS) identifies the files distributed in this release.

## Attribution and reuse

When citing the experiments, include the paper title, [repository URL](https://github.com/zhan820/TT-sDGMRES), Git commit ID and figure or table number.

- Original software and its documentation are distributed under the [MIT License](LICENSE).
- Original data and figures are shared under [CC BY 4.0](DATA_LICENSE.md).
- The AMEn comparison includes [TorchTT](https://github.com/ion-g-ion/torchTT) and opt_einsum under their respective MIT licenses. See the [source manifest and instrumentation](experiments/neumann_external_comparison_20261024/vendor/amen/), [TorchTT license](experiments/neumann_external_comparison_20261024/vendor/amen/upstream/LICENSE) and [opt_einsum license](experiments/neumann_external_comparison_20261024/vendor/amen/dependencies/opt_einsum-3.4.0.dist-info/licenses/LICENSE).
- The [arithmetic reference implementation](experiments/paper_figure5_python_sourceport_20261024/source_tt.py) identifies the TT-Toolbox and tt-sgmres routines used as numerical references.
