# Choose an array download

[Home](../README.md) · [Exploratory studies](README.md) · [Individual files](arrays.csv) · [All ZIPs](https://github.com/zhan820/TT-sDGMRES/releases/tag/exploratory-data) · [Checksums and sizes](archives.csv)

**For plots, timings and reported residuals, skip these downloads.** Use the [paper index](../EXPERIMENTS.md) to open a PDF or CSV. These ZIPs are for readers who need the numerical contents of a vector, TT core or checkpoint.

## Find one file

Search [arrays.csv](arrays.csv) by experiment directory, case or filename. Read the `archive` column for the single ZIP to download. The `path` column gives the original file location. Identical files may share a stored `member` under a different name. The [restoration tool](restore.py) recreates the original paths.

For example, the **overflow queue sketch** inputs and final `solution.pt` files are in [endpoints-07.zip](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-07.zip). Download that one file for the endpoints. If you also need the intermediate iterates, use the checkpoint links in the same study row below.

## Find a study

[TT cores and projection](#tt-cores-and-projection-studies) · [Sketching and orthogonalization](#sketching-and-orthogonalization) · [Neumann comparisons](#neumann-comparisons) · [Restore files](#restore-files)

Select a **study name** to browse its measurements. Each **number** downloads an independent ZIP, such as `tt-cores-02.zip` in the TT cores column. All links in a row together cover the complete collection of large arrays for that study. A dash means the study has no files in that ZIP family. Smaller arrays can already be present in the repository.

### TT cores and projection studies

| Study | TT cores (.npz) | Inputs and endpoints (.pt) | Dense vectors (.npy) | Intermediate tensors (.pt) |
| --- | --- | --- | --- | --- |
| [High-dimensional AMEn and TT comparison](../output/experiments/tt_m7_comparison_20261114/highdim/amen_cpu/) | [04](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/tt-cores-04.zip) [05](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/tt-cores-05.zip) | — | — | — |
| [Periodic projection pilot](../output/experiments/tt_m7_comparison_20261114/pilot_20/) | [05](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/tt-cores-05.zip) | — | — | — |
| [Periodic projection, early runs](../output/experiments/tt_m7_comparison_20261114/formal/) | [02](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/tt-cores-02.zip) [03](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/tt-cores-03.zip) | — | — | — |
| [Periodic projection, extended runs](../output/experiments/tt_m7_comparison_20261114/formal_extended/) | [03](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/tt-cores-03.zip) [04](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/tt-cores-04.zip) | — | — | — |
| [Anchoring and nullspace components](../output/experiments/sio_anchor_comparison_20261115/) | [01](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/tt-cores-01.zip) | — | — | — |
| [Nullspace stress tests](../output/experiments/sio_pollution_stress_20261115/) | [01](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/tt-cores-01.zip) [02](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/tt-cores-02.zip) | — | — | — |
| [Successive randomized compression](../output/experiments/src_neumann_20261117/) | [02](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/tt-cores-02.zip) | — | — | — |

### Sketching and orthogonalization

| Study | TT cores (.npz) | Inputs and endpoints (.pt) | Dense vectors (.npy) | Intermediate tensors (.pt) |
| --- | --- | --- | --- | --- |
| [Fixed and adaptive sketches](../output/experiments/adaptive_ttstack_20261027/) | — | [01](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-01.zip) | — | [01](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-01.zip) [02](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-02.zip) [03](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-03.zip) [04](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-04.zip) [05](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-05.zip) |
| [Sketch selection on overflow queues](../output/experiments/overflow_queue_sketch_20261028/) | — | [07](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-07.zip) | — | [18](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-18.zip) [19](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-19.zip) [20](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-20.zip) |
| [Five-problem comparison](../output/experiments/five_case_comparison_20261023/) | — | [01](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-01.zip) [02](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-02.zip) [03](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-03.zip) [04](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-04.zip) [05](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-05.zip) [06](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-06.zip) | — | — |
| [Stability diagnostic](../output/experiments/preventive_stability_20261021/) | — | [07](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-07.zip) | — | — |
| [Restart and reuse](../output/experiments/restart_reuse_comparison_20261029/) | — | [07](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-07.zip) | — | — |
| [TT rounding](../results/rounding_comparison_20261016/) | — | [07](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-07.zip) | — | — |
| [Early sketched DGMRES](../results/sketched_dgmres_20261016/) | — | [07](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-07.zip) | — | — |
| [Small local checks](../results/sketched_dgmres_local/) | — | [07](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-07.zip) | — | — |

### Neumann comparisons

| Study | TT cores (.npz) | Inputs and endpoints (.pt) | Dense vectors (.npy) | Intermediate tensors (.pt) |
| --- | --- | --- | --- | --- |
| [Backward error, two methods](../output/experiments/neumann_backward_pair_20261026/) | — | [06](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-06.zip) | [01](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/dense-vectors-01.zip) [02](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/dense-vectors-02.zip) [03](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/dense-vectors-03.zip) [04](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/dense-vectors-04.zip) | [05](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-05.zip) |
| [Backward error, three methods](../output/experiments/neumann_backward_three_20261026/) | — | — | [01](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/dense-vectors-01.zip) [02](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/dense-vectors-02.zip) [03](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/dense-vectors-03.zip) [04](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/dense-vectors-04.zip) | [05](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-05.zip) |
| [Full-vector and TT comparison](../output/experiments/neumann_dense_pair_20261026/) | — | [06](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-06.zip) | [01](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/dense-vectors-01.zip) [02](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/dense-vectors-02.zip) [03](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/dense-vectors-03.zip) [04](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/dense-vectors-04.zip) [05](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/dense-vectors-05.zip) | [05](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-05.zip) |
| [Accuracy by grid size](../output/experiments/neumann_pair_accuracy_20261026/) | — | [07](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-07.zip) | — | [05](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-05.zip) [06](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-06.zip) [07](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-07.zip) [08](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-08.zip) [09](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-09.zip) [10](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-10.zip) [11](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-11.zip) [12](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-12.zip) [13](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-13.zip) [14](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-14.zip) [15](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-15.zip) [16](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-16.zip) [17](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-17.zip) |
| [Exponential-sum preconditioning](../output/experiments/neumann_expsum_20261025/) | — | [06](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-06.zip) | — | [06](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-06.zip) |
| [Truncation rules](../output/experiments/neumann_papertruncation_20261024/) | — | [06](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-06.zip) [07](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-07.zip) | — | [17](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-17.zip) [18](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-18.zip) |
| [DCA and two TT Krylov solvers](../output/experiments/neumann_three_method_comparison_20261026/) | — | [06](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-06.zip) [07](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-07.zip) | — | [18](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/intermediate-tensors-18.zip) |
| [Alternative Neumann solvers](../output/experiments/neumann_external_comparison_20261024/) | — | [01](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-01.zip) [06](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-06.zip) [07](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-07.zip) | — | — |
| [DCA truncation checks](../output/experiments/neumann_dca_audit_20261026/) | — | [06](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-06.zip) | — | — |
| [DCA comparison](../output/experiments/neumann_dca_comparison_20261025/) | — | [06](https://github.com/zhan820/TT-sDGMRES/releases/download/exploratory-data/endpoints-06.zip) | — | — |

## Restore files

Place the downloaded ZIPs in one directory. From the root of the **main branch** checkout, run the commands below with Python 3.9 or later. The [compact paper snapshot](../README.md#how-the-files-are-organized) predates this optional archive. If you only need the arrays, save [restore.py](restore.py), [archives.csv](archives.csv) and [arrays.csv](arrays.csv) together in an `exploratory/` subdirectory and run the commands from its parent.

```sh
python exploratory/restore.py /path/to/downloads --check-only
python exploratory/restore.py /path/to/downloads --dest /path/to/restored
```

The first command verifies the downloaded ZIPs. The second also checks the extracted files and restores duplicate paths. It skips identical local files and stops on a conflict. Omit `--dest` to restore the original layout in the main checkout. Use `--all` only to check or restore the complete set of 37 ZIPs.

The full download is about 2.79 GiB and the restored files occupy about 3.83 GiB. The tool uses the Python standard library and does not deserialize tensors. To inspect PyTorch tensors, use a supported version of PyTorch with `weights_only=True` and `map_location="cpu"`.
