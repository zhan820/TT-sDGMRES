# TT-sDGMRES

Code, measurements and Lean proofs for *TT-DGMRES with Randomized Sketching for Singular Linear Systems with Tensor Product Structure*.

**Only need TT-sDGMRES?** [Download the standalone solver](https://github.com/zhan820/TT-sDGMRES/raw/main/solver/tt_sdgmres.zip) · [Inputs and example](tt_sdgmres/README.md) · [Main iteration](tt_sdgmres/_solver.py). The small ZIP includes the solver, an example, tests and the MIT license. It requires NumPy and PyTorch. Install it with

```sh
python -m pip install https://github.com/zhan820/TT-sDGMRES/raw/main/solver/tt_sdgmres.zip
```

```python
from tt_sdgmres import tt_sdgmres
from tt_sdgmres.example import neumann

A, b = neumann()  # Three TT modes, index 1
x, info = tt_sdgmres(A, b, tol=1e-8)
print(info["status"], info["residual"])
```

**Reproducing the paper?** [Download the paper files (ZIP, 8.8 MiB)](https://github.com/zhan820/TT-sDGMRES/archive/1f6e02b2ef40381dbafd22214f94b09234b55048.zip). This snapshot includes the 16 figures, data for the 13 tables, experiment drivers and proofs. You can redraw every figure on a CPU without the supplementary downloads.

## Choose a starting point

| I want to… | Open this first | What I need |
| --- | --- | --- |
| Find a figure by appearance | [Figure gallery](figures/README.md) | Preview or open a PDF in the browser |
| Check a number in the paper | [Figure and table index](EXPERIMENTS.md) | Choose the paper number to find its data and selection rule |
| Redraw one or all figures | [Reproduction steps](#reproduce-the-figures) | The paper ZIP and Python 3.9 |
| Solve my own system | [Standalone TT-sDGMRES](tt_sdgmres/README.md) | Supply the operator, right-hand side and matrix index |
| Inspect the original comparisons | [Solver guide](solver/README.md) | Method, source function, settings and hardware |
| Check the BTTS theorem | [Lean verification](formal/TTsDGMRES/README.md) | The proof files and pinned Lean environment |
| Explore additional tests | [Experiments by question](exploratory/README.md) | Browse the summaries, including runs that stopped early |
| Recover a saved tensor or iterate | [Array downloads by study](exploratory/ARRAYS.md) | Only the ZIPs listed for the files you need |

### Worked example for Figure 5.4

The seven-dimensional Neumann–Poisson test compares four methods. [View the figure](figures/neumann_sketches_12pow7.pdf) or go directly to the [four-row summary](output/experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/summary.csv), [convergence curves](output/experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/trace.csv), [time breakdown](output/experiments/tt_m7_comparison_20261114/neumann_sketches_12pow7/timing_breakdown.csv) or [solver functions](solver/README.md). The archived identifier `two16` labels the BTTS run in this comparison.

## Reproduce the figures

Extract the paper ZIP. In a Python 3.9 environment, open the folder containing `reproduce.py` and run

```sh
python -m pip install -r requirements-figures.txt
python reproduce.py --only 5.4
```

The result is `generated/figures/neumann_sketches_12pow7.pdf`. The corresponding `.sources.json` in `generated/checks/` lists the input data and hashes. These commands read the recorded measurements. They launch no numerical solver.

| Command | Purpose |
| --- | --- |
| `python reproduce.py --list` | List figure numbers and output names |
| `python reproduce.py` | Rebuild all 16 figures |
| `python verify.py` | Check file hashes, data counts and archive integrity using the Python standard library |

The [figure dependencies](requirements-figures.txt) match the reference environment of Python 3.9.13, NumPy 1.21.5, pandas 1.4.4 and Matplotlib 3.5.2.

## Run a new experiment

Use the [experiment guide](experiments/README.md) to select a driver. Work in a separate checkout because some drivers reuse or write results in the archived directories. Install a suitable PyTorch build for your CPU or GPU, then run `python -m pip install -r requirements.txt`. To create the four additional Colab notebooks in `generated/notebooks/` without starting a job, run `python prepare_notebooks.py`.

## How the files are organized

- **Paper snapshot.** The [compact download](https://github.com/zhan820/TT-sDGMRES/archive/1f6e02b2ef40381dbafd22214f94b09234b55048.zip) is pinned to [`1f6e02b`](https://github.com/zhan820/TT-sDGMRES/tree/1f6e02b2ef40381dbafd22214f94b09234b55048). It predates the addition of the exploratory runs. The main branch keeps those same paper inputs and adds navigation and further experiments.
- **Measurements.** The [data guide](output/README.md) explains how summaries, traces and individual records fit together. Historical folder dates and run names are retained for the scripts that read them. Use the [paper index](EXPERIMENTS.md) for the current numbering and method names.
- **Optional archives.** The [supplementary arrays](exploratory/ARRAYS.md) contain saved tensors and checkpoints. For a single study, start with its summary and download arrays only if you need the numerical vectors themselves.

## Attribution and reuse

When citing a result, include the paper title, [repository URL](https://github.com/zhan820/TT-sDGMRES), the commit you used and the figure or table number. [SHA256SUMS](SHA256SUMS) covers the files in this checkout. The [archive checksums](exploratory/archives.csv) cover the optional ZIPs.

- Original software and its documentation are distributed under the [MIT License](LICENSE).
- Original data and figures are shared under [CC BY 4.0](DATA_LICENSE.md).
- The AMEn comparison includes [TorchTT](https://github.com/ion-g-ion/torchTT) and opt_einsum under their respective MIT licenses. See the [source manifest and instrumentation](experiments/neumann_external_comparison_20261024/vendor/amen/), [TorchTT license](experiments/neumann_external_comparison_20261024/vendor/amen/upstream/LICENSE) and [opt_einsum license](experiments/neumann_external_comparison_20261024/vendor/amen/dependencies/opt_einsum-3.4.0.dist-info/licenses/LICENSE).
- The [arithmetic reference implementation](experiments/paper_figure5_python_sourceport_20261024/source_tt.py) identifies the TT-Toolbox and tt-sgmres routines used as numerical references.
